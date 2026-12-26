"""Accept signed GitHub deliveries without access to Docker or the status token."""

import hashlib
import hmac
import os
from pathlib import Path
import re
import time

from flask import Flask, abort, request

import jobs

REPOSITORY_ID = 1433784089
DELIVERY = re.compile("[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


def available(name):
    try:
        return time.time() - (jobs.ROOT / name).stat().st_mtime < 60
    except FileNotFoundError:
        return False


def target(event, data):
    """Select an immutable PR head or the synthetic commit GitHub queued for master."""
    repo = data.get("repository")
    if not isinstance(repo, dict) or (repo.get("id"), repo.get("full_name")) != (REPOSITORY_ID, jobs.REPO):
        abort(403)
    if event == "pull_request":
        if data.get("action") not in ("opened", "reopened", "synchronize", "ready_for_review"):
            return None
        pr = data["pull_request"]
        if pr["base"]["ref"] != "master":
            return None
        number = data["number"]
        if type(number) is not int or not 0 < number < 2**31 or pr["number"] != number:
            abort(400)
        sha = pr["head"]["sha"]
    elif event == "merge_group":
        if data.get("action") != "checks_requested" or data["merge_group"]["base_ref"] != "refs/heads/master":
            return None
        number, sha = None, data["merge_group"]["head_sha"]
    else:
        return None
    if not isinstance(sha, str) or not jobs.SHA.fullmatch(sha):
        abort(400)
    return number, sha


def create_app(secret=None):
    if secret is None:
        secret = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "webhook").read_bytes().strip()
    if len(secret) < 32:
        raise ValueError("Configure a webhook secret of at least 32 bytes")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get("/health")
    def health():
        online = available("heartbeat")
        return {"worker": "ok" if online else "unavailable",
                "reporter": "ready" if available("reporter") else "unavailable"}, 200 if online else 503

    @app.post("/webhook")
    def webhook():
        raw = request.get_data()
        expected = "sha256=" + hmac.new(secret, raw, hashlib.sha256).hexdigest()
        supplied = request.headers.get("X-Hub-Signature-256", "")
        if not supplied.isascii() or not hmac.compare_digest(expected, supplied):
            abort(401)
        delivery = request.headers.get("X-GitHub-Delivery", "")
        if not DELIVERY.fullmatch(delivery):
            abort(400)
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400)
        event = request.headers.get("X-GitHub-Event")
        try:
            ref = target(event, data)
        except (KeyError, TypeError):
            abort(400)
        if ref is None:
            return {"status": "pong" if event == "ping" else "ignored"}
        if not available("heartbeat"):
            abort(503)
        try:
            job_id = jobs.submit("github/" + delivery, *ref, report=True)
        except jobs.Busy:
            abort(429)
        except ValueError:
            abort(409)
        return jobs.get(job_id), 202

    @app.get("/jobs/<job_id>")
    def result(job_id):
        if not jobs.JOB.fullmatch(job_id):
            abort(404)
        return jobs.get(job_id) or abort(404)

    @app.get("/jobs/<job_id>/extensions")
    def extensions(job_id):
        if not jobs.JOB.fullmatch(job_id):
            abort(404)
        return jobs.extension_result(job_id) or abort(404)

    return app
