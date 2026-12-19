"""Check GitHub status destinations, recovery and stale completion without outbound traffic."""

import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import jobs
import report

SHA = "a" * 40


class StatusTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = patch.object(jobs, "ROOT", Path(directory.name))
        root.start()
        self.addCleanup(root.stop)
        jobs.init()
        clock = patch.object(report, "time")
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.clock.time.return_value = int(time.time())
        https = patch.object(report, "HTTPSConnection")
        self.client = https.start()
        self.addCleanup(https.stop)
        self.connection = self.client.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 201
        self.token = secrets.token_hex(24)

    def payloads(self):
        return [json.loads(call.args[2]) for call in self.connection.request.call_args_list]

    def test_pending_then_terminal_only_once_on_the_exact_commit(self):
        job = jobs.submit("delivery", 42, SHA, report=True)
        self.assertTrue(report.publish_next(self.token))
        self.client.assert_called_once_with("api.github.com", timeout=15)
        method, endpoint, _, headers = self.connection.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/repos/hengliao1972/steward/statuses/" + SHA))
        self.assertEqual(headers["Authorization"], "Bearer " + self.token)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(self.payloads(), [{
            "context": "steward checks passed", "state": "pending",
            "target_url": "https://linxlab-research.com/steward_data/ci/jobs/" + job,
            "description": jobs.get(job)["summary"],
        }])
        self.assertEqual(jobs.claim()["id"], job)
        self.assertFalse(report.publish_next(self.token))
        jobs.finish(job, "success", "x" * 200)
        self.assertTrue(report.publish_next(self.token))
        self.assertEqual(self.payloads()[-1]["state"], "success")
        self.assertEqual(self.payloads()[-1]["description"], "x" * 140)
        self.assertFalse(report.publish_next(self.token))
        self.assertEqual(self.connection.close.call_count, 2)

    def test_retries_latest_verdict_after_non_201_without_leaking_credentials(self):
        job = jobs.submit("delivery", 42, SHA, report=True)
        jobs.claim()
        self.response.status = 403
        with self.assertLogs(level="ERROR") as logs:
            self.assertTrue(report.publish_next(self.token))
        self.assertNotIn(self.token, str(logs.output))
        self.assertFalse(report.publish_next(self.token))
        jobs.finish(job, "failure", "Tests failed")
        self.clock.time.return_value += 10
        self.response.status = 201
        self.assertTrue(report.publish_next(self.token))
        self.assertFalse(report.publish_next(self.token))
        self.assertEqual([p["state"] for p in self.payloads()], ["pending", "failure"])

    def test_delayed_publication_and_stale_completion_cannot_suppress_new_attempt(self):
        old = jobs.submit("first", 42, SHA, report=True)
        jobs.claim()
        jobs.finish(old, "success", "Old verdict")

        def replace_during_post(*args):
            jobs.submit("newer", 42, SHA, report=True)

        self.connection.request.side_effect = replace_during_post
        self.assertTrue(report.publish_next(self.token))
        self.connection.request.side_effect = None
        newer = jobs.claim()["id"]
        self.assertTrue(report.publish_next(self.token))
        newest = jobs.submit("newest", 42, SHA, report=True)
        jobs.finish(newer, "failure", "Stale verdict")
        self.assertTrue(report.publish_next(self.token))
        self.assertTrue(self.payloads()[-1]["target_url"].endswith(newest))
        self.assertEqual(jobs.claim()["id"], newest)
        jobs.finish(newest, "success", "New verdict")
        self.assertTrue(report.publish_next(self.token))
        self.assertFalse(report.publish_next(self.token))
        self.assertEqual([p["state"] for p in self.payloads()], ["success", "pending", "pending", "success"])

    def test_queue_deadline_reports_error_and_local_jobs_do_not_publish(self):
        jobs.submit("local", 42, "b" * 40)
        job = jobs.submit("group", None, SHA, report=True)
        with jobs.transaction() as db:
            db.execute("UPDATE jobs SET created=created-? WHERE id=?", (jobs.MAX_AGE + 1, job))
        self.assertEqual(jobs.claim()["source"], "local")
        self.assertTrue(report.publish_next(self.token))
        self.assertEqual(self.payloads()[-1]["state"], "error")
        self.assertFalse(report.publish_next(self.token))

    def test_rejects_redirects_and_invalid_destinations(self):
        job = {"sha": SHA, "id": "b" * 64, "state": "pending", "summary": "Waiting"}
        for invalid in ({**job, "sha": "../master"}, {**job, "id": ".."}):
            with self.assertRaises(ValueError):
                report.post(self.token, invalid)
        self.client.assert_not_called()
        for status in (200, 302, 500):
            self.response.status = status
            with self.assertRaises(RuntimeError):
                report.post(self.token, job)
        self.assertEqual(self.connection.request.call_count, 3)
