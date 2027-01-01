"""Reviewed v2.2 episodes for the optional live gate."""

import hashlib
import json
from pathlib import Path

REVISION = "cd4569672a435f7a286c42525a430d88efd9f6f95d1fb463f793fb718f1be942"
TASK_REVISION = "207782ef6dfea93a21e2c78d451bb62110ade1214b9616d07e786af872f916b4"
MATRIX = Path(__file__).with_name("validation36.json")
# Minimum distinct task types in the published taxonomy.
COVERAGE = {"robotwin": 5, "libero": 6, "robocasa": 6, "metaworld": 5, "steward": 4, "simplerenv": 2}


def load_matrix(raw):
    """Read the server-owned selection. Only SimplerEnv uses public test rows."""
    data = json.loads(raw)
    groups = {g: {} for g in COVERAGE}
    if data["version"] != 1:
        raise ValueError("Unknown CI matrix version")
    for row in data["cases"]:
        group, index, params = row["group"], row["index"], row["params"]
        split = "test" if group == "simplerenv" else "validation"
        if (group not in groups or row["split"] != split or row["split_version"] != "v2.2"
                or type(index) is not int or index < 0 or index in groups[group]
                or not isinstance(params, dict) or not all(isinstance(v, str) for v in params.values())):
            raise ValueError(f"Invalid v2.2 CI episode: {group}/{index}")
        groups[group][index] = row
    if any(len(entries) != 6 or len({r["task"] for r in entries.values()}) != 6 for entries in groups.values()):
        raise ValueError("Expected six distinct episodes per benchmark")
    return groups


CASES = load_matrix(MATRIX.read_bytes())


def validate(raw):
    """Check fixed selectors against the published split, before applying replica parameters."""
    if hashlib.sha256(raw).hexdigest() != REVISION:
        raise ValueError("Review validation cases for the new benchmark revision")
    manifest = json.loads(raw)
    if (manifest["version"] != "2.2"
            or manifest["observation_protocol"]["task_manifest_sha256"] != TASK_REVISION):
        raise ValueError("Expected v2.2 benchmark split")
    for group, entries in CASES.items():
        for index, case in entries.items():
            rows = manifest["benchmarks"][group][case["split"]]
            if group == "steward":
                fixed = {"scenario": case["task"]}
            else:
                fixed = {k: v for k, v in case["params"].items() if k not in {"seed", "variant", "init"}}
                if group == "robotwin":
                    fixed.pop("key")
            if index >= len(rows) or rows[index] != fixed:
                raise ValueError(f"Changed selector: {group}/{index}")


def label(taxonomy, case):
    entry = taxonomy["groups"][case["group"]][case["split"]][case["index"]]
    return taxonomy["labels"][entry[0]]


def validate_coverage(taxonomy):
    if taxonomy["revision"] != TASK_REVISION:
        raise ValueError("Expected the reviewed v2.1 task labels")
    covered = set()
    for group, entries in CASES.items():
        selected = []
        for case in entries.values():
            row = label(taxonomy, case)
            task = case["params"]["key"] if group == "simplerenv" else case["task"]
            if row["template"] != f"{group}/{task}":
                raise ValueError(f"Unexpected labels for {group}")
            selected.append(row)
        kinds = {row["task"] for row in selected}
        if len(kinds) < COVERAGE[group]:
            raise ValueError(f"Repeated task types in {group}")
        if group in {"robotwin", "libero", "robocasa"}:
            covered.update(kinds)
        if group in {"robocasa", "metaworld", "steward"} and len({row["zone"] for row in selected}) != 6:
            raise ValueError(f"Expected six different areas in {group}")
    if len(covered) < 11 or len({r["params"]["suite"] for r in CASES["libero"].values()}) != 5:
        raise ValueError("Expected 11 task types and all five LIBERO suites")
    if len({r["params"]["seed"] for r in CASES["robocasa"].values()}) != 6:
        raise ValueError("Expected distinct RoboCasa seeds")
    keys = {r["params"]["key"] for r in CASES["simplerenv"].values()}
    if keys != {"coke_h", "coke_s", "coke_v", "move_near"}:
        raise ValueError("Missing SimplerEnv task")


def check_selection(group, index, result):
    case = CASES[group][index]
    scenario = case["task"] if group == "steward" else group
    if (result.get("mode") != "agent" or result.get("scenario") != "bench:" + scenario
            or result.get("split") != case["split"] or result.get("splitVersion") != case["split_version"]
            or result.get("manifestSha256") != REVISION or result.get("index") != index
            or result.get("params") != case["params"]):
        raise ValueError(f"Wrong episode or split: {group}/{index}")


SIMPLER_FLAGS = ("final", "port_snapshot", "end_at_80", "success_at_80", "success_within_80")


def valid_simpler_metrics(metrics, code):
    """Match the final Google Robot control and simulation counters to the driver's exit code."""
    steps, limit = metrics.get("steps"), metrics.get("limit")
    sim_steps, snapshot = metrics.get("sim_steps"), metrics.get("port_snapshot")
    passed = code == 0
    return (type(steps) is int and type(limit) is int and 0 <= steps <= limit == 80
            and type(sim_steps) is int and sim_steps == steps and metrics.get("final") is True
            and type(snapshot) is bool and metrics.get("end_at_80") is (steps == limit)
            and code in (0, 10, 11, 12) and (code != 11 or steps == limit)
            and (code == 12 or passed == (steps > 0 and snapshot))
            and metrics.get("success_within_80") is passed
            and metrics.get("success_at_80") is (passed and steps == limit))


def verdict(result):
    """Only a completed, officially scored episode may have a policy outcome."""
    if result.get("infra_error") or type(result.get("success")) is not bool:
        return 1
    reason = result.get("endReason")
    if result["success"]:
        return 0 if reason == "success" else 1
    return {"agent_done": 10, "horizon_done": 11, "timeout": 12}.get(reason, 1)


if __name__ == "__main__":
    import sys

    group, index = sys.argv[1], int(sys.argv[2])
    if sys.argv[3] == "validate":
        if Path("ci/validation36.json").read_bytes() != MATRIX.read_bytes():
            raise SystemExit(78)
        validate(Path("/home/steward-benchmarks/config/benchmark-splits.v2.2.json").read_bytes())
        if json.loads(Path("src/steward/benchmark_downloads.json").read_bytes())["splitV22"] != REVISION:
            raise SystemExit(78)
        validate_coverage(json.loads(Path("src/steward/world/scene_taxonomy.json").read_bytes()))
        CASES[group][index]
