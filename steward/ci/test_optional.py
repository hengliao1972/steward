"""Optional live episodes cannot change required status or claim success without both providers."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import api
import cases
import jobs
import optional
import report


class ExtensionsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for owner, field in ((jobs, "ROOT"), (optional.worker, "WORK")):
            override = patch.object(owner, field, self.root)
            override.start()
            self.addCleanup(override.stop)
        jobs.init()
        self.sha = "c" * 40
        self.id = jobs.submit("delivery", 96, self.sha, report=True)

    def test_fixed_validation_selectors_reject_renumbering_and_drift(self):
        self.assertEqual(set(cases.CASES), {"robotwin", "libero", "robocasa"})
        groups = {}
        for name, entries in cases.CASES.items():
            self.assertEqual(len(set(entries.values())), 6)
            rows = [None] * (max(entries) + 1)
            for i in entries:
                rows[i] = cases.selector(name, i)
            groups[name] = {"validation": rows}
        raw = json.dumps(dict(version=2, benchmarks=groups)).encode()
        with self.assertRaises(ValueError):
            cases.validate(raw)
        with patch.object(cases, "REVISION", hashlib.sha256(raw).hexdigest()):
            cases.validate(raw)
            with patch.dict(cases.CASES["robotwin"], {0: "different"}), self.assertRaises(ValueError):
                cases.validate(raw)

    def test_coverage_rejects_repeated_skills_areas_or_seeds(self):
        labels, groups = [], {}
        for group, entries in cases.CASES.items():
            rows = [None] * (max(entries) + 1)
            for index, task in entries.items():
                rows[index] = [len(labels), 0]
                labels.append(dict(template=f"{group}/{task}", task=len(labels), zone=index))
            groups[group] = {"validation": rows}
        taxonomy = dict(revision=cases.REVISION, groups=groups, labels=labels)
        cases.validate_coverage(taxonomy)
        with patch.dict(labels[-1], task=labels[-2]["task"]), self.assertRaises(ValueError):
            cases.validate_coverage(taxonomy)
        with patch.dict(labels[-1], zone=labels[-2]["zone"]), self.assertRaises(ValueError):
            cases.validate_coverage(taxonomy)
        with patch.dict(cases.KITCHENS, {9: cases.KITCHENS[6]}), self.assertRaises(ValueError):
            cases.validate_coverage(taxonomy)
        with patch.dict(labels[0], template="different"), self.assertRaises(ValueError):
            cases.validate_coverage(taxonomy)

    def test_kitchen_seed_must_match_the_reviewed_episode(self):
        params = dict(task="PressChicken", split="pretrain", seed="2")
        result = dict(mode="agent", scenario="bench:robocasa", split="validation", splitVersion="v2",
                      index=41, params=params, manifestSha256=cases.REVISION,
                      status="incomplete", eval={"success": False})
        self.assertEqual(cases.outcome("robocasa", 41, result), 10)
        params["seed"] = "0"
        with self.assertRaises(ValueError):
            cases.outcome("robocasa", 41, result)

    def test_score_requires_exact_episode_and_official_result(self):
        result = dict(mode="agent", scenario="bench:libero", split="validation", splitVersion="v2",
                      index=24, params={"suite": "libero_spatial", "task-id": "0", "init": "0"},
                      manifestSha256=cases.REVISION, status="passed", eval={"success": True})
        self.assertEqual(cases.outcome("libero", 24, result), 0)
        for key, value in (("mode", "smoke"), ("index", 1), ("split", "test"), ("splitVersion", "v1"),
                           ("params", {}), ("manifestSha256", "old")):
            with self.assertRaises(ValueError):
                cases.outcome("libero", 24, {**result, key: value})
        result["eval"]["success"] = False
        self.assertEqual(cases.outcome("libero", 24, result), 1)
        result["status"] = "incomplete"
        self.assertEqual(cases.outcome("libero", 24, result), 10)

    def test_new_pr_only_once_and_missing_key_leaves_gate_alone(self):
        self.assertEqual(jobs.submit("delivery", 96, self.sha, report=True), self.id)
        jobs.submit("merge", None, "d" * 40, report=True)
        jobs.submit("local", 42, "b" * 40)
        with patch.object(optional.worker, "download") as download:
            optional.execute(jobs.claim_extension(), "")
            download.assert_not_called()
        self.assertIsNone(jobs.claim_extension())
        self.assertEqual(jobs.get(self.id)["state"], "queued")
        client = api.create_app(b"x" * 32).test_client()
        url = f"/jobs/{self.id}/extensions"
        self.assertEqual(client.get(url).json["state"], "error")
        self.assertEqual(client.get("/jobs/not-an-id/extensions").status_code, 404)
        self.assertEqual(client.get("/jobs/" + "0" * 64 + "/extensions").status_code, 404)

    def test_all_cases_run_after_errors_and_report_only_the_latest_sha(self):
        ok = {"deepseek": 1, "sam": 2}
        calls = [OSError("fixture"), (124, ok), (0, dict(ok, sam=0)), (10, ok)] + [(0, ok)] * 14
        with patch.object(optional.worker, "download"), patch.object(optional, "episode", side_effect=calls), \
                self.assertLogs(level="ERROR"):
            optional.execute(jobs.claim_extension(), "placeholder")
        check = jobs.extension_result(self.id)
        self.assertEqual(check["state"], "error")
        self.assertEqual([r["status"] for r in check["cases"]],
                         ["error", "timeout", "missing_live_response", "incomplete"] + ["passed"] * 14)
        self.assertEqual(jobs.claim()["id"], self.id)
        jobs.finish(self.id, "success", "Core passed")
        with patch.object(report, "HTTPSConnection") as https:
            conn = https.return_value
            conn.getresponse.return_value.__enter__.return_value.status = 201
            self.assertTrue(report.publish_next("placeholder"))
            self.assertTrue(report.publish_next("placeholder", extensions=True))
            self.assertFalse(report.publish_next("placeholder", extensions=True))
            required, optional_status = [json.loads(call.args[2]) for call in conn.request.call_args_list]
        self.assertEqual((required["context"], required["state"]), ("steward checks passed", "success"))
        self.assertEqual((optional_status["context"], optional_status["state"]), ("Steward extensions", "error"))
        self.assertEqual(optional_status["target_url"], required["target_url"] + "/extensions")

    def test_expired_optional_queue_can_still_publish_terminal_error(self):
        with jobs.transaction() as db:
            db.execute("UPDATE jobs SET created=created-86401 WHERE id=?", (self.id,))
        self.assertIsNone(jobs.claim_extension())
        with patch.object(report, "post") as post:
            self.assertTrue(report.publish_next("placeholder", extensions=True))
            self.assertEqual(post.call_args.args[1]["state"], "error")

    def test_replaced_delivery_cannot_publish_a_late_failure(self):
        old = jobs.claim_extension()
        new = jobs.submit("new", 96, self.sha, report=True)
        jobs.update_extension(old["id"], "failure", "Old", [])
        with patch.object(report, "post") as post:
            self.assertTrue(report.publish_next("placeholder", extensions=True))
            self.assertEqual(post.call_args.args[1]["id"], new)
            self.assertEqual(post.call_args.args[1]["state"], "pending")
            self.assertFalse(report.publish_next("placeholder", extensions=True))
