"""One isolated ARM test container at a time. Only the execution services may invoke Docker."""

from http.client import HTTPException
import logging
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import jobs
import sam

IMAGE = "steward-ci:gate"
NAME = "steward-ci-arm-worker"
LABEL = "com.linxlab.steward-ci=arm"
WORK = Path("/var/cache/steward-ci")


def docker(*args, timeout=30):
    result = subprocess.run(["/usr/bin/docker", "--config", "/opt/steward-ci/docker", *args],
                            timeout=timeout, capture_output=True)
    if result.returncode:
        logging.error("Docker %s failed: %r", args[0], result.stderr[-1500:])
        result.check_returncode()
    if args[0] == "logs":
        return result.stdout + result.stderr
    return result.stdout.strip()


def cleanup(name=NAME, label=LABEL):
    """Remove only the CI-owned container, including after a worker crash."""
    ids = docker("ps", "-aq", "--filter", f"name=^/{name}$", "--filter", f"label={label}")
    if ids:
        docker("rm", "-f", ids.decode("ascii"))
        if docker("ps", "-aq", "--filter", f"name=^/{name}$", "--filter", f"label={label}"):
            raise RuntimeError("The CI container was not removed")


def start_container(name, label, image, mounts, *args):
    volumes = [arg for src, dst in mounts.items() for arg in
               ("--mount", f"type=bind,src={src},dst={dst},readonly")]
    docker("run", "-d", "--name", name, "--label", label, "--pull", "never",
           "--runtime", "runc", "--network", "none", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--user", "65534:65534",
           "--pids-limit", "512", "--cpus", "8", "--memory", "16g",
           "--memory-swap", "16g", "--read-only", "--tmpfs",
           "/tmp:rw,nosuid,nodev,exec,size=8g,mode=1777", "--shm-size", "256m",
           "--log-driver", "local", "--log-opt", "max-size=4m", "--log-opt", "max-file=1",
           "--log-opt", "compress=false",
           *volumes, image, *args)


def download(sha, folder):
    if not jobs.SHA.fullmatch(sha):
        raise ValueError("Invalid commit")
    archive = Path(folder) / "source.tar.gz"
    url = f"https://codeload.github.com/{jobs.REPO}/tar.gz/{sha}"
    subprocess.run(["/usr/bin/curl", "-fsS", "--http1.1", "--max-filesize", "419430400",
                    "--connect-timeout", "15", "--max-time", "300", "--retry", "1",
                    "--output", str(archive), url], check=True, timeout=620)
    archive.chmod(0o444)
    return archive


def execute(row):
    sha, job_id = row["sha"], row["id"]
    if not jobs.SHA.fullmatch(sha) or not jobs.JOB.fullmatch(job_id):
        raise ValueError("invalid queue entry")
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        archive = download(sha, folder)
        response = Path(folder) / "sam.json"
        try:
            sam.fetch(response)
        except (OSError, ValueError, HTTPException) as exc:
            logging.error("Live SAM request failed: %s", type(exc).__name__)
            return "error", "Live SAM unavailable. Check the segmentation service"
        response.chmod(0o444)
        try:
            start_container(NAME, LABEL, IMAGE, {archive: "/source.tar.gz", response: "/sam.json"})
            remaining = row["created"] + jobs.MAX_AGE - time.time()
            code = int(docker("wait", NAME, timeout=max(1, min(7200, remaining))))
            (WORK / (job_id + ".log")).write_bytes(docker("logs", NAME) + b"\n")
            if code == 0:
                return "success", "Steward core, USD, toy, live SAM and texture checks passed"
            if code == 78:
                return "error", "Dependency files changed. Rebuild the ARM image"
            return "failure", f"ARM64 tests failed (exit {code}). Inspect the server job log"
        finally:
            cleanup()


def heartbeat(stop):
    while not stop.is_set():
        (jobs.ROOT / "heartbeat").touch()
        stop.wait(10)


def main():
    logging.basicConfig(level=logging.INFO)
    cleanup()
    docker("image", "inspect", IMAGE, "--format", "{{.Id}}")
    jobs.init()
    (jobs.ROOT / "jobs.sqlite3").chmod(0o660)
    with jobs.transaction() as db:
        db.execute("""UPDATE jobs SET state='error',summary='Worker restarted. Rerun the check'
                      WHERE state='running'""")
    stop = threading.Event()
    monitor = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    monitor.start()
    try:
        while True:
            row = jobs.claim()
            if row is None:
                time.sleep(2)
                continue
            logging.info("PR %s commit %s job %s", row["pr"] or "merge group", row["sha"], row["id"])
            for path in WORK.glob("*.log"):
                if path.stat().st_mtime < time.time() - 7 * 86400:
                    path.unlink()
            try:
                state, summary = execute(row)
            except subprocess.TimeoutExpired:
                state, summary = "error", "ARM64 job timed out"
            except Exception:
                logging.exception("ARM64 job failed")
                state, summary = "error", "ARM64 infrastructure error. Inspect the worker journal"
            jobs.finish(row["id"], state, summary)
            logging.info("%s %s", state, summary)
            cleanup()
    finally:
        stop.set()
        monitor.join()


if __name__ == "__main__":
    main()
