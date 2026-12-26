"""Publish pending and terminal commit statuses without exposing credentials to jobs."""

from contextlib import closing
from http.client import HTTPSConnection
import json
import logging
import os
from pathlib import Path
import time

import jobs

CONTEXT = "steward checks passed"
EXTENSIONS = "Steward extensions"
BASE = "https://linxlab-research.com/steward_data/ci/jobs/"


def post(token, job):
    """Send only server-owned text to GitHub. HTTP redirects never receive the token."""
    if not jobs.SHA.fullmatch(job["sha"]) or not jobs.JOB.fullmatch(job["id"]):
        raise ValueError("Invalid status destination")
    optional = job.get("extensions", False)
    payload = {
        "state": job["state"], "context": EXTENSIONS if optional else CONTEXT,
        "target_url": BASE + job["id"] + ("/extensions" if optional else ""),
        "description": job["summary"][:140],
    }
    with closing(HTTPSConnection("api.github.com", timeout=15)) as connection:
        connection.request("POST", f"/repos/{jobs.REPO}/statuses/{job['sha']}",
                           json.dumps(payload).encode(), {
                               "User-Agent": "steward-ci",
                               "Authorization": "Bearer " + token,
                               "Accept": "application/vnd.github+json",
                               "Content-Type": "application/json",
                           })
        with connection.getresponse() as response:
            if response.status != 201:
                raise RuntimeError(f"GitHub returned HTTP {response.status}")


def publish_next(token, *, extensions=False):
    """One publisher retries the latest state per SHA, including after restarts."""
    now = int(time.time())
    table = "extensions" if extensions else "reports"
    check = "r" if extensions else "j"
    timestamp = 'MAX(j.created, r.updated)' if extensions else 'j.created'
    cutoff = now - (3 if extensions else 1) * 86400
    with jobs.transaction() as db:
        job = db.execute(f"""
            SELECT j.id, j.sha, {check}.summary, r.attempts,
                   CASE WHEN {check}.state IN ('queued','running') THEN 'pending' ELSE {check}.state END AS verdict
            FROM {table} r JOIN jobs j ON r.job=j.id JOIN reports current ON current.job=j.id
            WHERE r.next_at<=? AND {timestamp}>=? AND r.sent IS NOT verdict
            ORDER BY r.next_at, j.rowid LIMIT 1
        """, (now, cutoff)).fetchone()
    if job is None:
        return False
    try:
        post(token, {**job, "extensions": extensions, "state": job["verdict"]})
    except Exception as exc:
        # Never print an exception from header construction with the token in it.
        reason = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        logging.error("Cannot publish status for %s (%s). Check repository access", job["sha"], reason)
        delay = min(600, 10 * 2 ** min(6, job["attempts"]))
        with jobs.transaction() as db:
            db.execute(f"UPDATE {table} SET attempts=attempts+1,next_at=? WHERE job=?",
                       (now + delay, job["id"]))
    else:
        with jobs.transaction() as db:
            db.execute(f"UPDATE {table} SET sent=?,attempts=0,next_at=0 WHERE job=?",
                       (job["verdict"], job["id"]))
        logging.info("Published %s on %s", job["verdict"], job["sha"])
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    token = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "status-token").read_text().strip()
    heartbeat = jobs.ROOT / "reporter"
    if not token:
        heartbeat.unlink(missing_ok=True)
        logging.warning("GitHub reporting inactive. Configure status-token and restart steward-ci-report")
        return
    while True:
        heartbeat.touch()
        if not publish_next(token) and not publish_next(token, extensions=True):
            time.sleep(3)


if __name__ == "__main__":
    main()
