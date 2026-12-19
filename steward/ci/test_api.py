"""Exercise signed deliveries and concurrent admission against an isolated job database."""

from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch
import uuid

import api
import jobs

REPO = {"full_name": "hengliao1972/steward", "id": 1433784089}
HEAD = "a" * 40


def pull(action="opened", base="master", sha=HEAD):
    return {"repository": REPO, "action": action, "number": 42,
            "pull_request": {"number": 42, "base": {"ref": base}, "head": {"sha": sha}}}


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = patch.object(jobs, "ROOT", Path(directory.name))
        root.start()
        self.addCleanup(root.stop)
        jobs.init()
        self.heartbeat = jobs.ROOT / "heartbeat"
        self.heartbeat.touch()
        self.secret = secrets.token_bytes(32)
        self.app = api.create_app(self.secret)
        self.app.testing = True

    def post(self, payload, event="pull_request", delivery=None, tamper=False):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        signature = hmac.digest(self.secret, raw, "sha256").hex()
        return self.app.test_client().post("/webhook", data=raw + (b" " if tamper else b""),
                                           content_type="application/json", headers={
                                               "X-Hub-Signature-256": "sha256=" + signature,
                                               "X-GitHub-Event": event,
                                               "X-GitHub-Delivery": delivery or str(uuid.uuid4()),
                                           })

    def test_signature_covers_wire_bytes_and_repository_is_fixed(self):
        with self.assertRaises(ValueError):
            api.create_app(secrets.token_bytes(31))
        self.assertEqual(self.app.test_client().post("/webhook", json=pull()).status_code, 401)
        self.assertEqual(self.post(pull(), tamper=True).status_code, 401)
        for repo in ({**REPO, "id": 1}, {**REPO, "full_name": "another/steward"}, None):
            self.assertEqual(self.post({**pull(), "repository": repo}).status_code, 403)
        self.assertIsNone(jobs.claim())

    def test_rejects_malformed_deliveries(self):
        for payload in (b"{", [], {**pull(), "pull_request": None}, {**pull(), "number": 43},
                        {**pull(), "number": True}, pull(sha="../main"), pull(sha=None)):
            self.assertEqual(self.post(payload).status_code, 400)
        self.assertEqual(self.post(pull(), delivery="not-a-uuid").status_code, 400)
        self.assertEqual(self.post({"repository": REPO, "action": "checks_requested"},
                                   "merge_group").status_code, 400)
        self.assertIsNone(jobs.claim())

    def test_ping_and_unrelated_events_never_enqueue(self):
        self.assertEqual(self.post({"repository": REPO}, "ping").json, {"status": "pong"})
        for payload, event in ((pull(), "push"), (pull("closed"), "pull_request"),
                               (pull(base="feature"), "pull_request")):
            self.assertEqual(self.post(payload, event).json, {"status": "ignored"})
        self.assertIsNone(jobs.claim())

    def test_master_pr_actions_queue_the_head_and_publish_job_state(self):
        client = self.app.test_client()
        for action in ("opened", "synchronize", "reopened", "ready_for_review"):
            result = self.post(pull(action))
            self.assertEqual(result.status_code, 202)
            self.assertEqual(set(result.json), {"id", "sha", "state", "summary"})
            self.assertEqual(result.json["state"], "queued")
            job_id = result.json["id"]
            row = jobs.claim()
            self.assertEqual((row["id"], row["pr"], row["sha"]), (job_id, 42, HEAD))
            path = "/jobs/" + job_id
            self.assertEqual(client.get(path).json["state"], "running")
            jobs.finish(job_id, "failure", "Tests failed")
            self.assertEqual(client.get(path).json["state"], "failure")
        self.assertEqual(client.get("/jobs/not-a-job").status_code, 404)
        self.assertEqual(client.get("/jobs/" + "f" * 64).status_code, 404)

    def test_merge_queue_checks_the_synthetic_commit(self):
        group = {"base_ref": "refs/heads/master", "head_sha": "b" * 40}
        event = {"repository": REPO, "action": "checks_requested", "merge_group": group}
        for ignored in ({**event, "action": "destroyed"},
                        {**event, "merge_group": {**group, "base_ref": "refs/heads/other"}}):
            self.assertEqual(self.post(ignored, "merge_group").json, {"status": "ignored"})
        self.assertEqual(self.post(event, "merge_group").status_code, 202)
        job = jobs.claim()
        self.assertIsNone(job["pr"])
        self.assertEqual(job["sha"], group["head_sha"])
        self.assertIsNone(jobs.claim())

    def test_concurrent_redelivery_has_one_job_and_conflicting_sha_is_rejected(self):
        delivery = str(uuid.uuid4())
        barrier = Barrier(4, timeout=10)

        def send(_):
            barrier.wait()
            return self.post(pull(), delivery=delivery)

        with ThreadPoolExecutor(max_workers=4) as pool:
            deliveries = list(pool.map(send, range(4)))
        self.assertEqual({r.status_code for r in deliveries}, {202})
        self.assertEqual({r.json["id"] for r in deliveries}, {jobs.claim()["id"]})
        self.assertEqual(self.post(pull(sha="c" * 40), delivery=delivery).status_code, 409)
        self.assertIsNone(jobs.claim())

    def test_queue_capacity_allows_redelivery_and_releases_claimed_slots(self):
        delivery = str(uuid.uuid4())
        first = self.post(pull(), delivery=delivery)
        for n in range(11):
            self.assertEqual(self.post(pull(sha=f"{n:040x}")).status_code, 202)
        self.assertEqual(self.post(pull()).status_code, 429)
        self.assertEqual(self.post(pull(), delivery=delivery).json["id"], first.json["id"])
        self.assertEqual(jobs.claim()["id"], first.json["id"])
        self.assertEqual(self.post(pull()).status_code, 202)

    def test_missing_or_stale_worker_rejects_jobs_and_health_distinguishes_reporter(self):
        client = self.app.test_client()
        self.assertEqual(client.get("/health").json, {"worker": "ok", "reporter": "unavailable"})
        (jobs.ROOT / "reporter").touch()
        self.assertEqual(client.get("/health").json["reporter"], "ready")
        os.utime(self.heartbeat, (1, 1))
        self.assertEqual(client.get("/health").status_code, 503)
        self.assertEqual(self.post(pull()).status_code, 503)
        self.heartbeat.unlink()
        self.assertEqual(self.post(pull()).status_code, 503)
        self.assertIsNone(jobs.claim())
