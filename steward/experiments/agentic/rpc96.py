"""JSON stdin only. All paths and action names are controlled by this runner."""

import os, json, sys, time, re
from pathlib import Path
import telemetry, evidence96
from port96 import ROOT, save, read, fingerprint
from rsi_worker import initialize, validate, pending
from actors96 import _component
from baseline96 import worker_base, policy_files
from baseline_reuse import lookup


def snapshot():
    now = time.time()
    data = []
    for d in Path("runs").iterdir():
        if not d.is_dir() or d.is_symlink() or not re.fullmatch("[a-zA-Z0-9_-]+", d.name):
            continue
        cached = d / "snapshot.closed.json"
        if cached.is_file():
            r = read(cached)
        else:
            r = telemetry.episode(d, now)
            if (d / "result.json").exists():
                result = read(d / "result.json")
                r.update(
                    {
                        k: result.get(k)
                        for k in (
                            "actual_seed",
                            "policy_revision",
                            "policySha256",
                            "caseSha256",
                            "category",
                        )
                    }
                )
                r["sources"] = (
                    fingerprint(read(d / "policy.json")["sources"])
                    if (d / "policy.json").exists()
                    else None
                )
                if "source_hits" in result:
                    r["source_hits"] = result["source_hits"]
                    if result.get("policy_revision") == "base":
                        r["source_lines"] = result.get("source_lines",{})
                if "native_core" in result:
                    from core96 import counters
                    r["native_core"] = counters(result["native_core"])
                if not r["alive"] and r["state"] in ("finished", "invalid"):
                    save(cached, r)
        if r.get("g") == "libero" and (d / "selector.json").exists():
            r["cameraCalibration"] = read(d / "selector.json").get("cameraCalibration")
        data.append(r)
    cached_controls = lookup(Path.cwd())
    if any(r["tag"] in cached_controls for r in data):
        raise ValueError("Conflicting cached and local control")
    data.extend(v["snapshot"] for v in cached_controls.values())
    lanes = {}
    for p in Path().glob("lane-*.log"):
        if not re.fullmatch(r"lane-[0-9]+", p.stem) or p.is_symlink():
            continue
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - 500))
            tail = f.read().decode(errors="replace").splitlines()
        if tail:
            # Never propagate arbitrary diagnostics or subprocess payloads.
            lanes[p.stem.split("-")[1]] = next(
                (
                    word
                    for word in ("paused", "drained", "waiting", "running", "ready")
                    if word in tail[-1].split()
                ),
                "idle",
            )
    # A stale log line saying "running" must not hide an exited supervisor.
    lost = []
    for lock in Path().glob("lane-*.lock"):
        if not re.fullmatch(r"lane-[0-9]+", lock.stem) or lock.is_symlink():
            continue
        card = lock.stem.split("-")[1]
        marker = lock.with_suffix(".pid")
        if not marker.exists() or telemetry.child_alive(marker) is False:
            if not Path("DRAIN").exists():
                lanes[card] = "paused"
                lost.append(card)
        else:
            lanes.setdefault(card, "waiting")
    return dict(
        ts=now,
        counts=dict(telemetry.Counter(r["state"] for r in data)),
        runs=data,
        lanes=lanes,
        lost_lanes=sorted(lost),
        queued=len(list(Path("queue").glob("*.json"))),
        pending=sorted(pending()),
    )


def dispatch(q):
    action = q["action"]
    if action in ("research_evidence", "diagnose", "replay_cell"):
        if "robot" not in policy_files():
            raise ValueError("Research disabled")
        if action == "research_evidence":
            from research_evidence import collect_public
            return collect_public(ROOT, q["tag"], q.get("frames"))
        from research_policy import source
        if action == "replay_cell":
            from research_replay import replay
            return replay(ROOT,source(),q)
        from research_diagnostic import diagnose
        return diagnose(ROOT, source(), q)
    if action == "snapshot":
        return snapshot()
    if action == "evidence":
        cache = lookup(Path.cwd())
        return {
            t: cache[t]["evidence"] if t in cache else evidence96.evidence(t)
            for t in q["tags"]
            if not t.startswith("h-")
        }
    if action == "drain":
        Path("DRAIN").touch()
        return True
    assert action == "submit" and not Path("DRAIN").exists()
    rev = q["revision"]
    assert rev == "base" or re.fullmatch(r"r[0-9]{2}", rev) or (
        "robot" in policy_files() and re.fullmatch(r"x[0-9]{4,}", rev))
    policy = q["policy"]
    if set(policy) != set(policy_files()) or any(type(s) is not str for s in policy.values()):
        raise ValueError("Invalid RSI policy")
    if "robot" in policy:
        from research_policy import decode
        decode(policy["robot"])
    if sum(len(v) for k,v in policy.items() if k != "robot") > 4000:
        raise ValueError("Keep policy size bounded")
    if os.getenv("RSI_LITE_BIDIRECTIONAL") == "1":
        from actors96 import validate_lite
        validate_lite(policy)
    else:
        for library in ("guards", "helpers"):
            _component(policy[library], policy["guidance"])
    for job in q["jobs"]:
        validate(job, rev)
    worker_base(Path.cwd(), q)
    if rev != "base":
        d = Path("revisions") / rev
        d.mkdir(exist_ok=True)
        for key, name in policy_files().items():
            content = policy[key]
            if key != "guidance" and not content:
                assert not (d / name).exists()
                continue
            f = d / name
            if f.exists():
                assert f.read_bytes() == content.encode("utf8")
            else:
                f.write_bytes(content.encode("utf8"))
    prior = pending() | {p.stem.split("-", 2)[2] for p in Path("done").glob("*.json")}
    prior.update(lookup(Path.cwd()))
    added = []
    for n, job in enumerate(q["jobs"]):
        tag = job["tag"]
        if tag in prior or (Path("runs") / tag).exists():
            continue
        save(Path("queue") / f"10-{n:03d}-{tag}.json", job)
        prior.add(tag)
        added.append(tag)
    return added


if __name__ == "__main__":
    import fcntl

    os.chdir(ROOT)
    os.umask(0o077)
    initialize()
    q = json.load(sys.stdin)
    with open("rpc.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(json.dumps(dispatch(q), allow_nan=False))
