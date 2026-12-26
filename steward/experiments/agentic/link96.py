"""Local pair coordinator. No model text goes into a shell command."""

import concurrent.futures, json, os, re, shlex, subprocess, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = Path(os.environ.get("RSI_STATE_DIR", ROOT / "state")).resolve()
HOSTS = ("robotwin", "kitchen")


def endpoint(role):
    """The SSH command contains only operator configuration, never model input."""
    if role not in HOSTS:
        raise ValueError("Unknown RSI worker role")
    prefix = "RSI_" + role.upper() + "_"
    host = os.getenv(prefix + "HOST", "")
    remote = os.getenv(prefix + "DIR", "")
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", host):
        raise ValueError(f"Set {prefix}HOST to an SSH configuration alias")
    if not remote.startswith("/") or any(c in remote for c in "\0\r\n"):
        raise ValueError(f"Set {prefix}DIR to an absolute POSIX path")
    return host, "cd " + shlex.quote(remote) + " && bash boot.sh rpc96.py"


def load(f):
    return json.loads(Path(f).read_bytes())


def save(f, x):
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(f)
    return x


def call(h, action, **kw):
    host, remote = endpoint(h)
    # All four RPCs are read-only or idempotent by tag. Tolerate disconnections
    # while leaving malformed replies and actual worker failures on the short retry path.
    resumable = (STATE / "continuation.json").exists() and action in ("submit", "snapshot", "evidence", "drain")
    deadline = time.monotonic() + 12 * 3600
    for attempt in range(8):
        try:
            while True:
                try:
                    p = subprocess.run(
                        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=18", host, remote],
                        input=json.dumps(dict(action=action, **kw)).encode(),
                        timeout=150 if action in ("research_evidence", "diagnose","replay_cell") else 75,
                        capture_output=True,
                    )
                    if p.returncode != 255 or not resumable or time.monotonic() >= deadline:
                        break
                except subprocess.TimeoutExpired:
                    if not resumable or time.monotonic() >= deadline:
                        raise
                print(time.strftime("%H:%M:%S"), h, action, "SSH disconnected, retrying", flush=True)
                time.sleep(40)
            if p.returncode:
                raise RuntimeError(f"{h} {action} failed with exit code {p.returncode}")
            return json.loads(p.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired, RuntimeError):
            if attempt == 7 or action in ("research_evidence", "diagnose","replay_cell"):
                raise
            time.sleep(4 + attempt * 5)


def snapshots():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        return dict(zip(HOSTS, pool.map(lambda h: call(h, "snapshot"), HOSTS)))


def monitor():
    for role in HOSTS:
        endpoint(role)
    import traceback
    from live96 import render

    while True:
        try:
            snaps = save(STATE / "snapshots.json", snapshots())
            for role, snap in snaps.items():
                if snap["pending"] and snap.get("lost_lanes"):
                    print(time.strftime("%H:%M:%S"), role, "missing supervisors",
                          snap["lost_lanes"], "pending", len(snap["pending"]), flush=True)
            state = STATE / "progress.json"
            p = load(state) if state.exists() else dict(round=0, stage="基线采集", events=[])
            render(STATE.parent / "live.html", snaps, p)
            print(time.strftime("%H:%M:%S"), [s["counts"] for s in snaps.values()], p["stage"], flush=True)
            if p.get("complete") and all(not s["pending"] for s in snaps.values()):
                break
        except Exception:
            traceback.print_exc()
        time.sleep(20)


if __name__ == "__main__":
    monitor()
