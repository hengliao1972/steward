"""Dispatch each selected LIBERO task once, retaining attempt logs for offline publication."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from environment import MANIFEST, ST
from steward.trajectory.dataset import save_minute


def dispatch(root, split, index):
    out = root / ("v10-" + split) / f"libero-{index}"
    if out.exists():
        return "existing" if (out / "saved.json").exists() else "unfinished"
    log = root / f"{split}-{index}.log"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", NO_PROXY="localhost,127.0.0.1,::1", no_proxy="localhost,127.0.0.1,::1")
    with log.open("x") as stream:
        args = [sys.executable, "-u", str(Path(__file__).with_name("episode.py")), str(out), split, str(index), "v10"]
        code = subprocess.call(args, cwd=ST, env=env, stdout=stream, stderr=stream)
    if code:
        return f"error {code}"
    return "saved" if (out / "saved.json").exists() else "missing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()
    os.environ.setdefault("RSI_COLLECTION_DATE", save_minute()[:10])
    root = args.root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks = json.loads(MANIFEST.read_text())["benchmarks"]["libero"][args.split]
    indices = args.indices or list(range(len(tasks)))
    if len(set(indices)) != len(indices) or not all(0 <= i < len(tasks) for i in indices):
        parser.error("Indices must select distinct tasks from the chosen split.")
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {}
        for i in indices:
            jobs[pool.submit(dispatch, root, args.split, i)] = i
            time.sleep(.35)
        for job in as_completed(jobs):
            status = job.result()
            print(time.strftime("%H:%M:%S"), args.split, jobs[job], status, flush=True)
            if status not in ("existing", "saved"):
                failed.append(jobs[job])
    if failed:
        sys.exit(f"Review the logs for {sorted(failed)}")


if __name__ == "__main__":
    main()
