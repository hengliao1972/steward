"""Rehearse one research cycle on recorded public training data. Cannot enqueue or promote."""

import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("public_evidence", type=Path, help="previous public rNN-evidence.json")
    p.add_argument("output", type=Path, help="new, separate rehearsal directory")
    args = p.parse_args()
    root = args.output.resolve()
    if not root.is_dir():
        root.mkdir(parents=True)
    marker = root / "offline"
    if not marker.exists() and any(root.iterdir()):
        raise ValueError("Use a new offline-only directory")
    marker.touch()
    os.environ.update(
        RSI_RESEARCH="1",
        RSI_RESEARCH_PROBES="0",
        RSI_NATIVE_CORE="1",
        STEWARD_EGO_ENGINE="universal_lite",
        RSI_LITE_BIDIRECTIONAL="1",
        RSI_STATE_DIR=str(root),
        RSI_MODEL_AUDIT=str(root / "calls.jsonl"),
    )
    from link96 import load, save
    from research_session import _host
    from roles96 import base, path, propose, public, note
    from research_policy import compact

    data = load(args.public_evidence)
    allowed = {(c["benchmark"], c["index"]) for c in public}
    targets = []
    for tag, row in data.items():
        _host(tag)
        k = row["g"], row["index"]
        if k not in allowed or row.get("state") != "finished" or type(row.get("success")) != bool:
            raise ValueError("Expected finished public evidence")
        targets.append(k)
    f = path(1, "evidence")
    if f.exists() and load(f) != data:
        raise ValueError("Cannot replace the original rehearsal input")
    save(f, data)
    feedback = [
        dict(
            constraint="仅限公开历史帧的离线研究。自主查源码，至少选一帧实际编写并运行诊断，检查可迁移性和反例。无实时试跑、无晋升。"
        )
    ]
    cand, audit = propose(
        1, base, feedback, targets, {k: r["success"] for k, r in zip(targets, data.values())}
    )
    save(
        root / "offline-result.json", compact(dict(scored=False, promoted=False, proposal=cand, review=audit))
    )
    note(1, "离线复查结束，未启动新一轮、未计分或晋升", True)
    print("Offline only:", cand["operation"], audit["decision"])


if __name__ == "__main__":
    main()
