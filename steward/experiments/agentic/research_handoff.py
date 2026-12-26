"""Carry bounded, same-round research observations without granting a new draft test credit."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

from baseline96 import policysha
from link96 import load, save
from research_evidence import ASSET, MAX_PAYLOAD, MAX_WIRE, TABLES, _read, _tag, materialize
from research_workspace import _META, patch_sha256


def draft_name(n, attempt):
    label = "draft" if not attempt else ("rewrite" if attempt == 1 else f"rewrite-{attempt:02d}")
    return f"r{n:02d}-{label}"


def _carry_bundle(old, work, tag):
    """Only carry the latest attested selection, never the whole prior frame directory."""
    _tag(tag)
    folder = old / "work" / "evidence" / tag
    raw = _read(folder / "index.json", MAX_WIRE)
    if raw is None:
        return None
    index = json.loads(raw)
    hashes = index["sha256"]
    if not isinstance(hashes, dict) or len(hashes) > MAX_PAYLOAD:
        raise ValueError("Invalid previous public evidence manifest")
    data = {"index.json": base64.b64encode(raw).decode("ascii")}
    left = MAX_WIRE - len(raw)
    for name in hashes:
        if name not in TABLES and not ASSET.fullmatch(name):
            raise ValueError("Unexpected previous evidence path")
        item = _read(folder / name, left)
        if item is None:
            raise ValueError("Incomplete previous public evidence")
        left -= len(item)
        data[name] = base64.b64encode(item).decode("ascii")
    materialize(work, tag, data)
    return {"tag": tag, "selected": index.get("selected", []), "files": sorted(hashes)}


def _fetch_tag(old, row):
    if row.get("tag"):
        return row["tag"]
    # Early R42 journals saved the public tag only in the controller's batch file.
    match = re.fullmatch(r"(investigate|develop)-([0-9]+)-([0-9]+)", row["key"])
    if not match:
        raise ValueError("Invalid archived fetch key")
    path = old / f"{match[1]}-{int(match[2]):02d}.json"
    batch = _read(path, MAX_WIRE)
    if not batch:
        raise ValueError("Missing archived fetch request")
    action = json.loads(batch)["actions"][int(match[3])]
    if action["op"] != "fetch":
        raise ValueError("Archived fetch request changed")
    return action["tag"]


def _summary(rows, previous, old):
    changes = json.loads(previous["robot"])["changes"]
    digest = patch_sha256(changes)
    policy = policysha(previous)
    notes, tests, tags, observed = [], [], [], {}
    for row in rows:
        if row.get("error"):
            continue
        op = row["op"]
        if op == "fetch":
            tags.append(_fetch_tag(old, row))
        if op in ("submit", "ready", "explore"):
            continue
        if row.get("finding"):
            notes.append(dict(phase=row["phase"], finding=row["finding"][:400]))
        if op in ("read", "search", "list") and not row["path"].startswith("scratch/"):
            observed["previous/" + row["key"]] = dict(
                op=op, path=row["path"][:200], result=row["result"][:12000]
            )
        item = row.get("measurement")
        if not item or row.get("policy") != policy or item.get("robot_sha256") != digest:
            continue
        if item.get("kind") not in ("diagnostic", "replay") or item.get("ok") is not True:
            continue
        if item.get("tag"):
            _tag(item["tag"])
        if item["kind"] == "diagnostic":
            if hashlib.sha256(item["program"].encode()).hexdigest() != item["program_sha256"]:
                raise ValueError("Previous diagnostic program digest mismatch")
        summary = {k: item[k] for k in ("kind", "tag", "frames", "selected", "program_sha256",
                                           "index_sha256", "exit_code") if k in item}
        summary["output"] = item.get("stdout", "")[:900]
        tests.append(summary)
    return notes, tests, list(dict.fromkeys(reversed(tags))), dict(list(observed.items())[-72:])


def recall_previous(lab, key):
    """Return a historical observation by exact key without opening model-named files."""
    if key not in lab.inherited.get("observations", {}):
        raise ValueError("Unknown previous observation")
    saved = load(lab.root / "previous-observations.json")
    if patch_sha256(saved) != lab.inherited["observation_digest"]:
        raise ValueError("Previous observation digest mismatch")
    return "Historical observation from the previous draft only.\n" + saved[key]["result"]


def inherit(lab):
    """Restore public observations into a new draft once. Old actions never enter its journal."""
    binding = dict(round=lab.n, parent=policysha(lab.parent), frozen=policysha(lab.frozen),
                   input=policysha(lab.previous), evidence=patch_sha256(lab.evidence))
    record = lab.root / "handoff.json"
    if record.exists():
        saved = load(record)
        if saved["binding"] != binding:
            raise ValueError("Saved research inputs changed. Use a fresh draft directory.")
        return saved["context"]
    # A controller upgrade must not graft new evidence onto a partially executed draft.
    if lab.journal.exists() or any(lab.root.glob("investigate-*.json")):
        return {}
    context = {}
    if lab.attempt:
        old = lab.root.parent / draft_name(lab.n, lab.attempt - 1)
        if (old / "submission.json").is_file():
            context = _previous(lab, old, binding)
    save(record, dict(binding=binding, context=context))
    return context


def _previous(lab, old: Path, binding):
    prior_workspace = old / "work" / _META
    if (not prior_workspace.is_file()
            or load(prior_workspace)["source"] != load(lab.ws.root / _META)["source"]):
        return {}
    proposal = load(old / "submission.json")
    review = next((x for x in reversed(lab.history)
                   if isinstance(x, dict) and isinstance(x.get("verifier"), dict)), {})
    # A keep/rollback followed by an explicit decision to continue retains the
    # older critique. It applies to the rejected patch, not to this restored draft.
    restored = (proposal.get("operation") in ("keep", "rollback")
                and review.get("direction", {}).get("decision") == "revise")
    if review.get("verifier", {}).get("decision") == "reject" and not restored:
        return {}
    meta = proposal["research"]
    if (meta["notebook"] != old.name or meta["sha256"] != policysha(proposal)
            or policysha(proposal) != binding["input"]):
        return {}
    earlier = []
    if (old / "handoff.json").is_file():
        handoff = load(old / "handoff.json")
        prior = handoff["binding"]
        if any(prior[k] != binding[k] for k in ("round", "parent", "frozen", "evidence")):
            return {}
        earlier = [v["tag"] for v in handoff["context"].get("public_archives", [])]
    else:
        # Legacy completed notebooks have the original public round input alongside them.
        saved = old.parent.parent / f"r{lab.n:02d}-evidence.json"
        if not saved.is_file() or load(saved) != lab.evidence:
            return {}
    rows = load(old / "log.json")
    if not rows or rows[-1]["op"] != "submit" or rows[-1].get("error"):
        return {}
    notes, tests, tags, observed = _summary(rows, lab.previous, old)
    archives = []
    for tag in list(dict.fromkeys(tags + earlier))[:4]:
        bundle = _carry_bundle(old, lab.ws.root, tag)
        if bundle:
            archives.append(bundle)
    inspected = list(dict.fromkeys(row["path"] for row in rows if row["op"] == "read"
                     and not row.get("error") and not row["path"].startswith(("evidence/", "scratch/"))))
    save(lab.root / "previous-observations.json", observed)
    return dict(notebook=old.name, policy=binding["input"], inspected=inspected[:24],
                observations={k: v["op"] + " " + v["path"] for k, v in observed.items()},
                observation_digest=patch_sha256(observed),
                findings=notes[-12:], previous_checks=tests[-4:], public_archives=archives,
                usage="Prior observations only. Use recall(path=previous/KEY) with an exact key from "
                      "observations. Read relevant current source, use the restored public "
                      "files instead of fetching them again, address the review, and rerun diagnostics "
                      "on the edited version. A successful replay may contain a failing cell.")
