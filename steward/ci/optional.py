"""Serial live v2.1 checks. Its container, queue and verdict are independent of the required gate."""

import json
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
# The RSI driver owns scoring. Allow setup, two startup waits and teardown outside its 1800 s.
CONTAINER_WATCHDOG = 2700


def metrics(output):
    """Publish only bounded counters and Boolean SimplerEnv evidence from the isolated container."""
    for line in reversed(output.splitlines()):
        if line.startswith(b"STEWARD_METRICS ") and len(line) < 200:
            try:
                values = json.loads(line.split(b" ", 1)[1])
            except (ValueError, RecursionError):
                return {}
            if isinstance(values, dict):
                return {k: v for k, v in values.items()
                        if (k in {"steps", "sim_steps", "limit"} and type(v) is int and 0 <= v < 2**31)
                        or (k in cases.SIMPLER_FLAGS and type(v) is bool)}
    return {}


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
                worker.start_container(NAME, LABEL, IMAGE, mounts, group, str(index))
                try:
                    code = int(worker.docker("wait", NAME, timeout=CONTAINER_WATCHDOG))
                except subprocess.TimeoutExpired:
                    code = 124
                log = LOGS / f"{job}-{group}-{index}.log"
                output = worker.docker("logs", NAME)
                log.write_bytes(output + b"\n")
            finally:
                cleanup()
        return code, {**usage.counts(), **metrics(output)}


def classify(code, counts):
    if code == 78:
        return "dependency_mismatch"
    if code == 124:
        return "infrastructure_timeout"
    if not counts["deepseek"] or not counts["sam"]:
        return "missing_live_response"
    return {0: "passed", 10: "agent_done", 11: "horizon_done", 12: "timeout"}.get(code, "error")


def run_matrix(row, key, archive, results):
    for group, entries in cases.CASES.items():
        for index, case in entries.items():
            result = {"benchmark": group, "index": index, "task": case["task"], "params": case["params"],
                      "split": case["split"], "splitVersion": case["split_version"]}
            if "seed" in case["params"]:
                result["seed"] = int(case["params"]["seed"])
            jobs.update_extension(row["id"], "running", f"Running {group}/{index} ({len(results)+1}/{TOTAL})", results)
            try:
                code, counts = episode(archive, key, row["id"], group, index)
                status = classify(code, counts)
                if group == "simplerenv":
                    if (status in {"passed", "agent_done", "horizon_done", "timeout"}
                            and not cases.valid_simpler_metrics(counts, code)):
                        status = "error"
                    if status != "passed":
                        counts = dict(counts, success_at_80=False, success_within_80=False)
                result.update(counts, status=status)
            except (OSError, ValueError, subprocess.SubprocessError):
                logging.exception("Episode failed: %s %s", group, index)
                result.update(status="error")
            results.append(result)
            jobs.update_extension(row["id"], "running", f"Completed {len(results)}/{TOTAL}", results)
    passed = sum(x["status"] == "passed" for x in results)
    incomplete = sum(x["status"] in {"agent_done", "horizon_done", "timeout"} for x in results)
    errors = TOTAL - passed - incomplete
    state = "error" if errors else "failure" if incomplete else "success"
    return state, f"v2.1 extensions: {passed}/{TOTAL} passed, {incomplete} incomplete, {errors} errors"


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
        db.execute("""UPDATE extensions SET state='error',summary='Extension worker restarted',updated=?
                      WHERE state='running'""", (int(time.time()),))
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
