"""Pair trials by the verified v2 case, initial state, Bridge revision and named policy."""

import hashlib, json, time
from roles96 import base, note, public
from baseline96 import policysha
from link96 import ROOT, STATE, call, load, snapshots
from collections import defaultdict
from catalog96 import panel as checked_panel

DESIGN = ROOT


def key(c):
    return (c["benchmark"], c["index"])


def host(k):
    return "robotwin" if k[0] == "robotwin" else "kitchen"


def onlycase(c):
    return {k: c[k] for k in ("benchmark", "index", "params", "fixed", "body")}


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def files(p):
    return {k: p[k] for k in base}


catalog = {key(c): c for c in public}
panel = {
    key(c): c
    for c in checked_panel(
        DESIGN, "train", 48, "34bf436a7a4630c73cc7f010c76b5e48d5ae5483e5e1f53aa9c355586d73c422"
    )
}
assert len(panel) == 48 and all(onlycase(catalog[k]) == c for k, c in panel.items())


def controls_private():
    cases = checked_panel(
        DESIGN, "verifier_only", 12, "f58ce9b4c8dc23f8f10cad30bb1b1f1877a7c5d21e8d87752250675c131475ca"
    )
    rows = {key(r): r for r in cases}
    assert len(rows) == 12 and not rows.keys() & catalog.keys()
    return rows


def latest():
    snap = STATE / "snapshots.json"
    if not snap.exists() or time.time() - snap.stat().st_mtime > 60:
        return snapshots()
    return load(snap)


def index(s):
    return {r["tag"]: r for h in s.values() for r in h["runs"]}


def basename(rev, k, private=False, repeat=False):
    return (
        ("h-" if private else "")
        + ("b" if rev == "base" else rev)
        + f"-{k[0]}-{k[1]}"
        + ("-repeat" if repeat else "")
    )


def compare(a, b):
    assert a["caseSha256"] and a["caseSha256"] == b["caseSha256"] and a["actual_seed"] == b["actual_seed"]
    assert a["sources"] == b["sources"] and a["sources"] and a["limit"] == b["limit"]
    assert a.get("cameraCalibration") == b.get("cameraCalibration")


def collect(n, versions, targets, label, private=False, repeat=False, early=False):
    if early and (set(versions) != {'base'} or private or repeat):
        raise ValueError('Only public baseline discovery can stream')
    source = controls_private() if private else catalog
    required = list(dict.fromkeys(targets))
    assert all(k in source for k in required)
    previous = None
    stalled = {}
    while True:
        snap = latest()
        done = index(snap)
        pending = {t for s in snap.values() for t in s["pending"]}
        waiting = set()
        batch = defaultdict(list)
        results = {rev: {} for rev in versions}
        for rev, p in versions.items():
            for k in required:
                start = basename(rev, k, private, repeat)
                for suffix in ("", "-try2", "-try3"):
                    t = start + suffix
                    r = done.get(t)
                    if r and r["state"] == "finished":
                        assert r["policy_revision"] == rev and r["policySha256"] == policysha(p)
                        if "core" in p:
                            from core96 import counters
                            counts = counters(r.get("native_core"))
                            if not counts or (rev == "base" and any(v["changed"] for v in counts.values())):
                                raise ValueError("Missing or inconsistent native decision counters")
                        assert r["caseSha256"] == sha(onlycase(source[k])) and r["npu_frames"] > 0
                        if (
                            type(r.get("success")) is not bool
                            or r.get("official_success") is not r["success"]
                        ):
                            raise ValueError("A measured pair requires a matching independent port score")
                        results[rev][k] = r
                        break
                    if t in pending or (r and r["alive"]):
                        waiting.add(host(k))
                        break
                    if r and r["invalid"]:
                        continue
                    if r:
                        raise RuntimeError("unsettled episode " + t)
                    job = dict(tag=t, g=k[0], i=k[1], revision=rev)
                    if k not in panel:
                        job["case"] = onlycase(source[k])
                    batch[host(k), rev].append(job)
                    break
                else:
                    raise RuntimeError("infrastructure retry limit for " + start)
        count = sum(map(len, results.values()))
        total = len(versions) * len(required)
        if count != previous:
            note(n, f"第 {n} 轮 · {label} {count}/{total}")
        previous = count
        for (h, rev), jobs in batch.items():
            call(
                h,
                "submit",
                jobs=jobs,
                revision=rev,
                policy=files(versions[rev]),
                baseSha256=policysha(base),
            )
        if early and {r['success'] for r in results['base'].values()} == {True,False}:
            return results
        if count == total:
            for k in required:
                for v in results.values():
                    compare(v[k], next(iter(results.values()))[k])
            return results
        for role, status in snap.items():
            # Workers are often started in stages. Require evidence that a previously
            # registered supervisor is gone, with no other live lane in this role.
            lost = status.get("lost_lanes", [])
            if (role in waiting and lost and set(lost) == set(status["lanes"])
                    and not any(row.get("alive") for row in status["runs"])):
                now = time.monotonic()
                if now - stalled.setdefault(role, now) >= 180:
                    raise RuntimeError(f"{role} has queued work but no live supervisor on cards {lost}. "
                                       "Check lane logs and resume the allocated lanes.")
            else:
                stalled.pop(role, None)
        time.sleep(21)


def summarize(rows):
    tags = defaultdict(list)
    for k, r in rows.items():
        assert k in catalog and not r["tag"].startswith("h-")
        tags[host(k)].append(r["tag"])
    data = {}
    for h, items in tags.items():
        data.update(call(h, "evidence", tags=items))
    for k, r in rows.items():
        x = data[r["tag"]]
        assert x["state"] == "finished" and x["success"] == r["success"]
        x["instruction"] = catalog[k]["instruction"]
        if "source_hits" in r:
            x["source_hits"] = r["source_hits"]
    return data


def paired(pair, keys):
    a, b = pair.values()
    return dict(parent=summarize({k: a[k] for k in keys}), candidate=summarize({k: b[k] for k in keys}))


def delta(pair, keys):
    a, b = pair.values()
    return dict(
        gains=[k for k in keys if not a[k]["success"] and b[k]["success"]],
        losses=[k for k in keys if a[k]["success"] and not b[k]["success"]],
        parent=sum(a[k]["success"] for k in keys),
        candidate=sum(b[k]["success"] for k in keys),
    )
