"""One local worker per allocated physical NPU. Run from the episode root."""

import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from port96 import ROOT, read, save

from rsi_worker import groups, cards, initialize, validate, first_port, port_pair, PORT_BLOCK
from baseline96 import worker_base
from baseline_reuse import freeze, lookup


def say(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def stage():
    if Path("DRAIN").exists():
        raise RuntimeError("Use a fresh worker directory after the queue drains")
    worker_base(ROOT)
    source = os.getenv("RSI_CONTROL_ARCHIVE")
    cache = freeze(ROOT, Path(source)) if source else lookup(ROOT)
    for n, c in enumerate(read("train_v2.json")["cases"]):
        g, i = c["benchmark"], c["index"]
        if g not in groups():
            continue
        tag = f"b-{g}-{i}"
        if tag in cache:
            continue
        name = f"50-{n:03d}-{tag}.json"
        if (
            not any(
                list(Path(folder).glob("*-*-" + tag + ".json")) for folder in ("queue", "active", "done")
            )
            and not (ROOT / "runs" / tag).exists()
        ):
            save(Path("queue") / name, dict(g=g, i=i, tag=tag, revision="base"))


def claim(card, owner, guardian):
    import fcntl

    # Persist the owner before promotion to active, including if a worker dies mid-claim.
    with open("rpc.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if Path("DRAIN").exists() or os.getppid() != guardian:
            return
        for f in sorted(Path("queue").glob("*.json")):
            job = read(f)
            validate(job, job["revision"])
            if f.stem.split("-", 2)[-1] != job["tag"]:
                raise ValueError("Mismatched queue entry")
            target = Path("active") / f.name
            if target.exists() or (Path("done") / f.name).exists():
                raise RuntimeError("Duplicate queue entry")
            save(f, dict(job, card=card, owner=owner))
            f.rename(target)
            return target


def ready(card):
    port = int(os.getenv("SAM_PORT_BASE", "36800")) + card
    d = Path("sam") / str(card)
    try:
        if read(d / "probe.json")["pid"] != int((d / "pid").read_text()):
            return False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=6) as resp:
            return json.load(resp)["status"] == "ready"
    except (KeyError, TypeError, ValueError, OSError):
        return False


def finish(f, job, rc):
    """Publish a durable invalid result for the controller's normal -try2/-try3 recovery."""
    folder = ROOT / "runs" / job["tag"]
    folder.mkdir(exist_ok=True)
    result = folder / "result.json"
    if not result.exists():
        save(result, dict(group=job["g"], index=job["i"], device=job["card"],
                          reason="worker_error", infra_error=True, success=False,
                          error=f"Trial exited without a report (status {rc})"))
    report = read(result)
    if (folder / "run.json").is_file():
        job["port"] = read(folder / "run.json")["port"]
    job.update(ended=time.time(), rc=rc)
    save(f, job)
    f.rename(Path("done") / f.name)
    say("finished", job["tag"], rc)
    return report


def recover_claims(card, owner, rc):
    """Reconcile only this supervisor's jobs, after its trial has exited."""
    for f in Path("active").glob("*.json"):
        try:
            job = read(f)
        except FileNotFoundError:
            continue
        if job.get("owner") == owner and job.get("card") == card:
            validate(job, job["revision"])
            finish(f, job, rc)


def worker(card, baseline, owner, life, guardian):
    port = first_port(card)
    idle = time.monotonic()
    while os.getppid() == guardian and not Path("DRAIN").exists() and time.monotonic() - idle < 28800:
        if not any(Path("queue").glob("*.json")):
            time.sleep(4)
            continue
        selected = port_pair(port, card)
        if selected != port:
            say("port pair changed", card, port, selected)
        port = selected
        f = claim(card, owner, guardian)
        if not f:
            continue
        job = read(f)
        rev, tag = job["revision"], job["tag"]
        revision = baseline if rev == "base" else ROOT / "revisions" / rev
        assert (revision / "guidance.txt").exists()
        env = dict(os.environ, RSI_REV=str(revision), STEWARD_AGENT_SPLIT="train", RSI_MANAGED_LANE="1")
        env.pop("RSI_CASE", None)
        if "case" in job:
            path = ROOT / "active" / (tag + ".case")
            save(path, job["case"])
            env["RSI_CASE"] = str(path)
        job.update(began=time.time(), port=port)
        save(f, job)
        say("running", tag, card, port)
        with open(tag + ".log", "xb") as log:
            rc = subprocess.call(
                ["bash", "boot.sh", "trial.py", job["g"], str(job["i"]), str(card), str(port), tag],
                env=env, pass_fds=(life,),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
        if not (ROOT / "runs" / tag / "result.json").exists():
            say("trial interrupted", tag, rc)
            return 1
        report = finish(f, job, rc)
        if rc or report["infra_error"]:
            return 1
        os.write(life, b"+")
        port = first_port(card) + (job["port"] - first_port(card) + 2) % PORT_BLOCK
        idle = time.monotonic()
    return 0


def adopt_children():
    # Linux reparents detached port/actor children to this dedicated guardian if the
    # trial dies. SAM is started before this point and has its own ownership checks.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "Cannot supervise detached trial processes")


def reap_children():
    """Only signal unreaped direct children. Their PIDs cannot be recycled before waitpid."""
    import signal

    deadline = time.monotonic() + 15
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Orphaned trial subprocess did not exit")
        for pid in children.read_text().split():
            try:
                os.kill(int(pid), signal.SIGTERM if remaining > 4 else signal.SIGKILL)
            except ProcessLookupError:
                continue
        time.sleep(0.1)


def supervise(card, baseline):
    import traceback
    import uuid

    retries = int(os.getenv("RSI_LANE_RESTARTS", "3"))
    if not 0 <= retries <= 20:
        raise ValueError("RSI_LANE_RESTARTS must be between 0 and 20")
    owner = uuid.uuid4().hex
    guardian = os.getpid()
    failures = 0
    adopt_children()
    while not Path("DRAIN").exists():
        rd, wr = os.pipe()
        pid = os.fork()
        if not pid:
            os.close(rd)
            try:
                code = worker(card, baseline, owner, wr, guardian)
            except BaseException:
                traceback.print_exc()
                code = 1
            os._exit(code)
        os.close(wr)
        marker = Path(f"lane-{card}.worker.pid")
        marker.write_text(str(pid))
        with os.fdopen(rd, "rb", buffering=0) as progress:
            # A live trial also owns the write end. Wait for it to finish before
            # restarting a killed worker, including the interval before run.json.
            while progress.read(1024):
                failures = 0
        rc = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        marker.unlink(missing_ok=True)
        reap_children()
        recover_claims(card, owner, rc)
        if not rc or Path("DRAIN").exists():
            return
        failures += 1
        if failures > retries:
            say(card, "paused", "worker restart budget exhausted", rc)
            raise RuntimeError("Worker restart budget exhausted")
        say(card, "waiting", "restarting worker", failures, rc)
        time.sleep(min(2 ** failures, 30))


def run(card):
    import fcntl

    if card not in cards():
        raise ValueError("NPU is not listed in SAM_CARDS")
    first_port(card)
    baseline = worker_base(ROOT)
    spawned = False
    with open(f"lane-{card}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = Path(f"lane-{card}.pid")
        marker.write_text(str(os.getpid()))
        try:
            start = time.monotonic()
            while not ready(card):
                if Path("DRAIN").exists():
                    return
                if time.monotonic() - start > 10800:
                    raise RuntimeError("Timed out waiting for SAM")
                r = subprocess.run(["bash", "sam/serve.sh", "start", str(card)],
                                   capture_output=True, text=True)
                if r.returncode:
                    say(card, "waiting", "SAM start returned", r.returncode)
                    time.sleep(30)
                    continue
                spawned = spawned or "started " in r.stdout
                subprocess.run(["bash", "sam/serve.sh", "probe", str(card)], check=True)
            say(card, "ready")
            supervise(card, baseline)
            say(card, "drained")
        finally:
            marker.unlink(missing_ok=True)
            if spawned:
                subprocess.run(["bash", "sam/serve.sh", "stop", str(card)], check=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    initialize()
    if sys.argv[1] == "stage":
        stage()
    else:
        run(int(sys.argv[1]))
