"""Reuse completed public controls. Keep archived scores and evidence distinct from new runs."""

import hashlib
import json
from pathlib import Path

import evidence96
import telemetry
from port96 import SRC
from baseline96 import load_baseline, policysha
from rsi_worker import groups

FILES = (
    "trial.py",
    "port96.py",
    "hooks/bridge.py",
    "hooks/prompt.txt",
    "hooks/port_motion.py",
    "hooks/smoke.py",
    "train_v2.json",
)
EXTRA = (
    "render/port.sh",
    "render/worker.sh",
    "render/audit_worker.py",
    "sam/serve.sh",
    "profile/tools.yml",
    "profile/cordis.yml",
    "profile/cordis.patch.yml",
    "revision",
)
INDEX = Path("baseline-reuse/index.json")


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def camera(root, row):
    if row["benchmark"] != "libero":
        return None
    d = root / "calibration96" / f"libero-{row['index']}-init-{int(row['params']['init'])}"
    if not (d / "profile.json").exists():
        return None
    return dict(
        profileSha256=sha(d / "profile.json"),
        calibrationSha256=sha(d / "calibration.json"),
        adapterSha256=sha(root / "camera96.py"),
        entrySha256=sha(root / "camera_trial.py"),
    )


def identity(root, panel):
    return dict(
        policy=policysha(load_baseline()),
        groups=list(groups()),
        sources={k: sha(root / k) for k in FILES} | {
            k: sha(SRC / k) for k in ("src/steward/ego/lite_port_motion.py", "src/steward/ego/plus_bench_hooks.py")
        },
        auxiliary={k: sha(root / k) for k in EXTRA if (root / k).is_file()},
        cameras={tag: camera(root, row) for tag, row in panel.items()},
    )


def controls(root):
    train = read(root / "train_v2.json")
    if evidence96.digest(train) != evidence96.PANEL_SHA:
        raise ValueError("Expected the approved public training panel")
    return {
        f"b-{row['benchmark']}-{row['index']}": row for row in train["cases"] if row["benchmark"] in groups()
    }


def matches(entry, tag, row, expected):
    snap = entry["snapshot"]
    ev = entry["evidence"]
    return (
        snap["tag"] == tag
        and snap["state"] == ev["state"] == "finished"
        and snap["policy_revision"] == "base"
        and snap["policySha256"] == expected["policy"]
        and snap["sources"] == evidence96.digest(expected["sources"])
        and snap["caseSha256"] == ev["caseSha256"] == evidence96.digest(row)
        and snap.get("cameraCalibration") == expected["cameras"][tag]
        and snap["npu_frames"] > 0
        and type(snap["success"]) is bool
        and snap["success"] is snap["official_success"] is ev["success"] is ev["official_success"]
        and (ev["g"], ev["index"]) == (snap["g"], snap["index"]) == (row["benchmark"], row["index"])
        and snap["actual_seed"] == ev["actual_seed"]
        and snap["limit"] == ev["limit"]
    )


def lookup(root):
    p = root / INDEX
    if not p.exists():
        return {}
    obj = read(p)
    panel = controls(root)
    if obj["identity"] != identity(root, panel) or not obj["entries"].keys() <= panel.keys():
        raise ValueError("Frozen baseline inputs changed. Use a fresh batch.")
    if not all(matches(entry, tag, panel[tag], obj["identity"]) for tag, entry in obj["entries"].items()):
        raise ValueError("Mismatched control snapshot or evidence")
    return obj["entries"]


def archived(old, tag, row, expected, suffix):
    """A retry can supply a control, but both successes and failures follow the same priority."""
    original = tag + suffix
    d = old / "runs" / original
    if d.is_symlink() or not d.is_dir():
        return None
    snap, policy, start, sel, result = [
        read(d / f"{key}.json") for key in ("snapshot.closed", "policy", "start", "selector", "result")
    ]
    if (
        snap["state"] != "finished"
        or snap.get("alive") is not False
        or snap["tag"] != original
        or snap.get("invalid")
        or snap["npu_frames"] <= 0
        or not snap["limit"]
        or (snap["g"], snap["index"]) != (row["benchmark"], row["index"])
        or policy["sources"] != expected["sources"]
        or snap["sources"] != evidence96.digest(policy["sources"])
        or start.get("model") != "deepseek-flash"
        or start.get("effort") != "low"
        or start.get("fresh_session") is not True
        or start.get("revision") != "base"
        or policy.get("revision") != "base"
        or snap["policy_revision"] != "base"
        or any(x.get("policySha256") != expected["policy"] for x in (policy, start, result, snap))
        or any(x.get("caseSha256") != evidence96.digest(row) for x in (result, snap, sel))
        or any(result.get(k) != snap.get(k) for k in ("limit", "actual_seed", "reason"))
        or sel.get("cameraCalibration") != expected["cameras"][tag]
    ):
        return None
    summary = evidence96.evidence(original, root=old)
    success = snap["success"]
    if (
        type(success) is not bool
        or summary.get("state") != "finished"
        or any(
            x.get("official_success") is not success or x.get("success") is not success
            for x in (result, snap, summary)
        )
        or read(d / "port/eval.json").get("success") is not success
    ):
        return None
    origin = dict(batch=old.name, tag=original, resultSha256=sha(d / "result.json"))
    return dict(
        snapshot=dict(
            snap,
            tag=tag,
            cameraCalibration=sel.get("cameraCalibration"),
            baseline_origin=origin,
            injected_references=telemetry.injected_references(d),
        ),
        evidence=summary,
    )


def freeze(root, old):
    """Called under the worker RPC lock before dispatch. Never replace a local attempt."""
    from port96 import save

    root, old = root.resolve(), old.resolve(strict=True)
    if (root / INDEX).exists():
        return lookup(root)
    if root == old or not (old / "runs").is_dir() or not (old / "DRAIN").exists():
        raise ValueError("Expected a separate, closed baseline archive")
    panel = controls(root)
    expected = identity(root, panel)
    entries = {}
    taken = {
        p.stem.split("-", 2)[-1] for name in ("active", "queue", "done") for p in (root / name).glob("*.json")
    }
    observed = {p.name for p in (root / "runs").iterdir()} | taken
    same = {k: sha(old / k) for k in EXTRA if (old / k).is_file()} == expected["auxiliary"]
    prior = read(old / INDEX) if (old / INDEX).is_file() else {}
    inherited = prior.get("entries", {}) if prior.get("identity") == expected else {}
    for tag, row in panel.items():
        if not same or any(k == tag or k.startswith(tag + "-try") for k in observed):
            continue
        if tag in inherited and matches(inherited[tag], tag, row, expected):
            entries[tag] = inherited[tag]
            continue
        for suffix in ("", "-try2", "-try3"):
            try:
                record = archived(old, tag, row, expected, suffix)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if record and matches(record, tag, row, expected):
                entries[tag] = record
                break
    (root / INDEX).parent.mkdir(exist_ok=True)
    save(root / INDEX, dict(identity=expected, entries=entries))
    return entries
