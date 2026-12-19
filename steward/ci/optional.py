"""Serial live v2 validation. Its container, queue and verdict are independent of the required gate."""

import logging
import os
from pathlib import Path
import subprocess
import tempfile
import time

import cases
import jobs
import relay
import worker

IMAGE = "steward-ci:extensions"
NAME = "steward-ci-extensions"
LABEL = "com.linxlab.steward-ci=extensions"
DATA = Path("/opt/steward-ci/extensions")
LOGS = worker.WORK / "extensions"
TOTAL = sum(map(len, cases.CASES.values()))


def cleanup():
    worker.cleanup(NAME, LABEL)


def episode(archive, key, job, group, index):
    with tempfile.TemporaryDirectory(dir=archive.parent) as folder:
        bridge = Path(folder)
        bridge.chmod(0o755)
        mounts = {archive: "/source.tar.gz", DATA / "inside": "/opt/ci", bridge: "/relay",
                  DATA / "bench": "/home/steward-benchmarks", DATA / "packages": "/packages"}
        with relay.serve(bridge / "api.sock", key) as usage:
            try:
                args = ["--bench-set", f"seed={cases.KITCHENS[index]}"] if group == "robocasa" else []
                worker.start_container(NAME, LABEL, IMAGE, mounts, group, str(index), *args)
                try:
                    code = int(worker.docker("wait", NAME, timeout=540))
                except subprocess.TimeoutExpired:
                    code = 124
                log = LOGS / f"{job}-{group}-{index}.log"
                log.write_bytes(worker.docker("logs", NAME) + b"\n")
            finally:
                cleanup()
        return code, usage.counts()


def classify(code, counts):
    if code == 78:
        return "dependency_mismatch"
    if code == 124:
        return "timeout"
    if not counts["deepseek"] or not counts["sam"]:
        return "missing_live_response"
    return {0: "passed", 10: "incomplete"}.get(code, "error")


def run_matrix(row, key, archive, results):
    for group, entries in cases.CASES.items():
        for index, task in entries.items():
            result = {"benchmark": group, "index": index, "task": task}
            if group == "robocasa":
                result["seed"] = cases.KITCHENS[index]
            try:
                code, counts = episode(archive, key, row["id"], group, index)
                result.update(counts, status=classify(code, counts))
            except (OSError, ValueError, subprocess.SubprocessError):
                logging.exception("Episode failed: %s %s", group, index)
                result.update(status="error")
            results.append(result)
            jobs.update_extension(row["id"], "running", f"Completed {len(results)}/{TOTAL}", results)
    passed = sum(x["status"] == "passed" for x in results)
    incomplete = sum(x["status"] == "incomplete" for x in results)
    errors = TOTAL - passed - incomplete
    state = "error" if errors else "failure" if incomplete else "success"
    return state, f"v2 validation: {passed}/{TOTAL} passed, {incomplete} incomplete, {errors} errors"


def execute(row, key):
    results = []
    try:
        if not key:
            state, summary = "error", "DeepSeek key missing. Configure on server and rerun PR"
        else:
            with tempfile.TemporaryDirectory(dir=worker.WORK) as folder:
                archive = worker.download(row["sha"], folder)
                state, summary = run_matrix(row, key, archive, results)
    except Exception:
        logging.exception("Extension infrastructure failure")
        state, summary = "error", "Extension infrastructure error. Inspect the server journal"
    jobs.update_extension(row["id"], state, summary, results)
    logging.info("PR %s %s %s", row["pr"], row["id"], summary)


def main():
    logging.basicConfig(level=logging.INFO)
    key = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "deepseek-key").read_text().strip()
    LOGS.mkdir(mode=0o700, exist_ok=True)
    cleanup()
    jobs.init()
    with jobs.transaction() as db:
        db.execute("""UPDATE extensions SET state='error',summary='Extension worker restarted'
                      WHERE state='running'""")
    if not key:
        logging.warning("DeepSeek key not configured. Live validation disabled")
    while True:
        row = jobs.claim_extension()
        if row is None:
            time.sleep(3)
            continue
        for path in LOGS.glob("*.log"):
            if path.stat().st_mtime < time.time() - 7 * 86400:
                path.unlink()
        execute(row, key)


if __name__ == "__main__":
    main()
