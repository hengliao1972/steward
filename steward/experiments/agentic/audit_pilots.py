"""Read archived pilot pairs and reclassify their stage without running any trials.

Usage: python -B audit_pilots.py /path/to/run96/reports
The output covers pilot evidence only. No decisions, policies or approvals are written.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from promotion96 import RULESET, pilot_stage, reassess


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _pairs(folder):
    rounds = defaultdict(dict)
    flags = {"True": True, "False": False}
    with (folder / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pairs = rounds[int(row["round"])]
            key = (row["benchmark"], int(row["index"]))
            if key in pairs:
                raise ValueError(f"Duplicate pair in round {row['round']}: {key}")
            pairs[key] = (flags[row["baseline_pass"]], flags[row["candidate_pass"]])
    return rounds


def _audit_round(folder, n, pairs):
    prefix = f"r{n:02d}"
    decision = _load(folder / f"{prefix}-decision.json")
    verdicts = _load(folder / f"{prefix}-verdict.json")["verdicts"]
    checks = Counter(v["outcome"] for v in verdicts)
    if set(checks) - {"pass", "fail", "unknown"} or len(verdicts) != len(decision["checks"]):
        raise ValueError(f"{prefix}: invalid or incomplete counterexample results")
    if decision["round"] != n or verdicts != decision["verdict"]["verdicts"]:
        raise ValueError(f"{prefix}: inconsistent round or archived verdicts")

    # Missing pairs with two failures cannot be detected by success totals alone.
    expected = set(map(tuple, decision["targets"]))
    expected.update((check["benchmark"], check["index"]) for check in decision["checks"])
    if pairs.keys() != expected:
        raise ValueError(f"{prefix}: paired tasks differ from the archived pilot plan")
    change = decision["comparison"]
    gains = {k for k, (before, after) in pairs.items() if after and not before}
    losses = {k for k, (before, after) in pairs.items() if before and not after}
    if (
        gains != set(map(tuple, change["gains"]))
        or losses != set(map(tuple, change["losses"]))
        or sum(before for before, _ in pairs.values()) != change["parent"]
        or sum(after for _, after in pairs.values()) != change["candidate"]
    ):
        raise ValueError(f"{prefix}: pairs.csv disagrees with the recorded comparison")

    replicated = decision["replicated"]
    stable = set(map(tuple, replicated))
    if len(stable) != len(replicated) or not stable <= gains:
        raise ValueError(f"{prefix}: duplicate or unrelated repeat successes")
    # The decision lists only successes. Never infer the number of attempts from gains.
    repeat_count = None
    skipped = set()
    pilot = folder / f"{prefix}-pilot-results.json"
    if pilot.exists():
        data = _load(pilot)
        repeats = {}
        for row in data["repeat"].values():
            key = (row["g"], row["index"])
            if (
                key not in gains | losses
                or key in repeats
                or row["state"] != "finished"
                or row["infra_error"]
                or type(row["success"]) is not bool
                or (row["success"] and not (row["protocol_ok"] and row["official_success"]))
            ):
                raise ValueError(f"{prefix}: invalid repeat for {key}")
            repeats[key] = row["success"]
        skipped = set(map(tuple, data.get("recheck", {}).get("unexposed", [])))
        if "recheck" in data:
            review = reassess(change, repeats, unexposed=skipped)
            if json.loads(json.dumps(review)) != data["recheck"]:
                raise ValueError(f"{prefix}: inconsistent repeat assessment")
        if data["comparison"] != change or stable != {
            k for k, ok in repeats.items() if ok and k in gains - skipped
        }:
            raise ValueError(f"{prefix}: pilot and decision records disagree")
        repeat_count = len(repeats)

    stage = pilot_stage(change, replicated, unexposed=skipped)
    return {
        "round": n,
        "pairs": len(pairs),
        "comparison": change,
        "repeat_count": repeat_count,
        "replicated": replicated,
        "counterexamples": {k: checks[k] for k in ("pass", "fail", "unknown")},
        "stage": stage,
        "has_replicated_gain": bool(stable),
        "eligible_for_expansion": stage == "candidate" and bool(stable),
    }


def audit(folder):
    """Validate all rounds before exposing any result to the caller."""
    folder = Path(folder)
    pairs = _pairs(folder)
    for suffix in ("decision", "verdict"):
        recorded = {int(p.name[1:3]) for p in folder.glob(f"r[0-9][0-9]-{suffix}.json")}
        if not recorded or pairs.keys() != recorded:
            raise ValueError(f"Round mismatch between pairs.csv and {suffix} records")
    return {
        "scope": "archived_pilots_only",
        "ruleset": RULESET,
        "rounds": [_audit_round(folder, n, pairs[n]) for n in sorted(pairs)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Archived reports directory containing pairs.csv")
    args = parser.parse_args()
    try:
        result = audit(args.folder)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
