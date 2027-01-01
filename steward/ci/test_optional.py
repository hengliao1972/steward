"""Optional live episodes cannot change required status or claim success without both providers."""

import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import api
import cases
import driver
import jobs
import optional
import report


def google_result(steps, *, reason="success", snapshot=True):
    passed = reason == "success"
    return dict(steps=steps, sim_steps=steps, horizon_steps=80, max_steps=80, final=True,
                stop_on_success=True, official_comparable=False,
                endReason=reason, success=passed, port_snapshot=snapshot, end_at_80=steps == 80,
                success_within_80=passed, success_at_80=passed and steps == 80)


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

    def test_v22_preserves_the_original_episodes_and_uses_only_six_public_test_rows(self):
        source = Path(__file__).resolve().parents[1] / "src/steward"
        raw = (source / "benchmark-splits.v2.2.json").read_bytes().replace(b"\r\n", b"\n")
        cases.validate(raw)
        previous = (source / "benchmark-splits.v2.1.json").read_bytes().replace(b"\r\n", b"\n")
        with self.assertRaises(ValueError):
            cases.validate(previous)
        self.assertEqual(optional.TOTAL, 36)
        self.assertEqual(list(cases.CASES), ["robotwin", "libero", "robocasa", "metaworld", "steward", "simplerenv"])
        for name, (field, indices, values) in {
            "robotwin": ("key", [0, 1, 2, 3, 6, 7], [0] * 6),
            "libero": ("init", [1, 10, 11, 21, 22, 24], [0] * 6),
            "robocasa": ("seed", [6, 9, 11, 16, 41, 48], [0, 1, 6, 10, 2, 4]),
            "metaworld": ("variant", [0, 3, 5, 6, 7, 8], [10] * 6),
            "steward": ("seed", list(range(6)), [100] * 6),
            "simplerenv": ("idx", [0, 1, 2, 3, 96, 459], [0, 0, 0, 0, 160, 80]),
        }.items():
            rows = cases.CASES[name]
            self.assertEqual(list(rows), indices)
            self.assertEqual([r["params"][field] for r in rows.values()], list(map(str, values)))
            self.assertEqual({r["split_version"] for r in rows.values()}, {"v2.2"})
            self.assertEqual({r["split"] for r in rows.values()}, {"test" if name == "simplerenv" else "validation"})
        with self.assertRaises(ValueError):
            cases.validate(raw + b" ")
        with patch.dict(cases.CASES["robotwin"][0]["params"], task="different"), self.assertRaises(ValueError):
            cases.validate(raw)

    def test_reject_mixed_versions_training_data_and_duplicate_indices(self):
        for change in ({"split_version": "v2.1"}, {"split_version": "v2"}, {"split": "train"}, {"index": 1},
                       {"index": False}, {"params": {"key": 0}}, {"group": "unknown"}):
            data = json.loads(cases.MATRIX.read_bytes())
            data["cases"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                cases.load_matrix(json.dumps(data))

    def test_coverage_rejects_repeated_skills_areas_or_seeds(self):
        source = Path(__file__).resolve().parents[1] / "src/steward"
        taxonomy = json.loads((source / "world/scene_taxonomy.json").read_bytes())
        cases.validate_coverage(taxonomy)
        with self.assertRaises(ValueError):
            cases.validate_coverage(dict(taxonomy, revision=cases.REVISION))
        first, other = [cases.label(taxonomy, cases.CASES["robocasa"][i]) for i in (6, 9)]
        for field in ("task", "zone", "template"):
            with patch.dict(first, {field: other[field]}), self.assertRaises(ValueError):
                cases.validate_coverage(taxonomy)
        with patch.dict(cases.CASES["robocasa"][9]["params"], seed="0"), self.assertRaises(ValueError):
            cases.validate_coverage(taxonomy)

    def test_v22_rejects_missing_or_small_frames_on_ports_reporting_camera_size(self):
        for bench in ("libero", "robocasa", "robotwin"):
            cfg = SimpleNamespace(bench=bench)
            result = dict(success=True, endReason="success")
            self.assertEqual(driver.score(cfg, result)[0], 1)
            self.assertEqual(driver.score(cfg, dict(result, camera_size=[128, 128]))[0], 1)
            self.assertEqual(driver.score(cfg, dict(result, camera_size=[640, 480]))[0], 0)

    def test_world_requires_scoring_and_clean_exit(self):
        cfg = SimpleNamespace(bench="steward_bot", task="puzzle-dog", seed=100)
        result = dict(task=cfg.task, seed=100, status="passed", success=True, endReason="success",
                      worker_rc=0, goal_total=9)
        self.assertEqual(driver.score(cfg, result)[0], 0)
        for change in (dict(goal_total=0), dict(worker_rc=2), dict(task="other"), dict(status="incomplete")):
            self.assertEqual(driver.score(cfg, {**result, **change})[0], 1)
        self.assertEqual(driver.score(cfg, dict(result, status="timeout", success=False, endReason="timeout"))[0], 12)

    def test_google_success_at_any_control_step_keeps_the_step_80_diagnostic(self):
        cfg = SimpleNamespace(bench="simplerenv")
        for steps in (1, 12, 79, 80):
            with self.subTest(steps=steps):
                code, metrics = driver.score(cfg, google_result(steps))
                self.assertEqual(code, 0)
                self.assertTrue(metrics["success_within_80"])
                self.assertEqual(metrics["success_at_80"], steps == 80)
                self.assertEqual(optional.metrics(b"STEWARD_METRICS " + json.dumps(metrics).encode()), metrics)

    def test_google_snapshot_never_overrides_a_timeout_or_crash(self):
        cfg = SimpleNamespace(bench="simplerenv")
        for reason, code in (("timeout", 12), ("agent_done", 1), ("horizon_done", 1), ("port_crash", 1),
                             ("ego_crash", 1), ("dsh_crash", 1)):
            for steps in (12, 80):
                with self.subTest(reason=reason, steps=steps):
                    self.assertEqual(driver.score(cfg, google_result(steps, reason=reason))[0], code)
                    self.assertEqual(driver.score(cfg, dict(google_result(steps), endReason=reason))[0], 1)
        miss = google_result(80, reason="horizon_done", snapshot=False)
        self.assertEqual(driver.score(cfg, miss)[0], 11)
        self.assertEqual(driver.score(cfg, google_result(12, reason="agent_done", snapshot=False))[0], 10)
        self.assertEqual(driver.score(cfg, google_result(0, reason="agent_done"))[0], 10)
        self.assertEqual(driver.score(cfg, google_result(79, reason="horizon_done", snapshot=False))[0], 1)

    def test_google_success_requires_a_consistent_final_snapshot(self):
        cfg = SimpleNamespace(bench="simplerenv")
        for steps in (0, True, 81):
            self.assertEqual(driver.score(cfg, google_result(steps))[0], 1)
        for change in (dict(steps=11), dict(sim_steps=None), dict(sim_steps=12.0), dict(final=False),
                       dict(horizon_steps=81), dict(max_steps=79), dict(port_snapshot=1), dict(port_snapshot=False),
                       dict(end_at_80=True), dict(success_at_80=True), dict(success_within_80=None),
                       dict(stop_on_success=False), dict(official_comparable=True),
                       dict(success=False), dict(infra_error=True)):
            with self.subTest(change=change):
                self.assertEqual(driver.score(cfg, dict(google_result(12), **change))[0], 1)

    def test_driver_applies_replica_parameters_to_all_36_catalog_rows(self):
        checkout = Path(__file__).resolve().parents[1]
        root = self.root.resolve() / "bench {offline}"
        root.mkdir()
        scenarios = root / "scenarios"
        scenarios.mkdir()
        shutil.copy(checkout / "config/examples/benchmark-scenes.toml", scenarios)
        source = checkout / "src/steward/benchmark-splits.v2.2.json"
        (root / "config").mkdir()
        shutil.copy(source, root / "config")
        worlds = json.loads(source.read_bytes())["benchmarks"]["steward"]
        # Only the published World names and seed fields are needed to select scenes offline.
        with (scenarios / "steward.toml").open("w", encoding="utf-8") as catalog:
            print("version=1", file=catalog)
            for entries in worlds.values():
                for row in entries:
                    print(f'[scene.{row["scenario"]}]\nbody="steward-bot"\npython="python"\n'
                          'port=["unused"]\nsmoke=["unused"]\nparams={seed="0"}', file=catalog)
        paths = [str(checkout / "src"), str(checkout / "rsi/src"), *sys.path]
        with patch.object(sys, "path", paths), patch.dict(os.environ, DSH_HOME="fixture"):
            from steward_rsi.bench_driver import build_port_command

            for group, rows in cases.CASES.items():
                for index, row in rows.items():
                    cfg = driver.configuration(group, index, checkout, root)
                    self.assertEqual(cfg.ego_engine, "universal")
                    self.assertIsNone(cfg.baseline_params)
                    self.assertEqual(cfg._google_80, group == "simplerenv")
                    self.assertEqual(cfg.port_env.get("SX_STOP_ON_SUCCESS"), "1" if group == "simplerenv" else None)
                    if group == "steward":
                        self.assertEqual((cfg.bench, cfg.task, cfg.seed), ("steward_bot", row["task"], 100))
                        self.assertFalse(cfg.port_cmd_template)
                        self.assertEqual(cfg.extra_port_args, ["--controller", "robot-1"])
                        continue
                    argv, _, env, body = build_port_command(cfg)
                    for key, value in {
                        "robotwin": {"RT_CAMERA_TYPE": "Large_D435"},
                        "robocasa": {"RC_CAMERA_SIZE": "640x480"},
                        "libero": {"LB_IMG": "640x480"},
                        "metaworld": {"MW_IMG": "480"},
                        "simplerenv": {},
                    }[group].items():
                        self.assertEqual(env[key], value)
                    for name, value in row["params"].items():
                        self.assertEqual(argv[argv.index("--" + name) + 1], value)
                    if group == "metaworld":
                        self.assertTrue(cfg.port_env["MW_LANG"])
                    if group == "simplerenv":
                        self.assertEqual(body, "simplerenv-google-robot")
                        self.assertEqual(argv, ["env", "-C", str(root), str(root / "envs/simplerenv/bin/python"),
                                                "-u", str(checkout / "benchmarks/simplerenv/simplerenv_port.py"),
                                                "--key", row["params"]["key"], "--idx", row["params"]["idx"],
                                                "--port", str(cfg.port), "--out", str(cfg.out_dir)])
                        self.assertEqual(env["SX_STOP_ON_SUCCESS"], "1")
                        self.assertEqual(env["SX_STEP_COUNT"], "all")
                        self.assertNotIn("LD_PRELOAD", env)
                        self.assertEqual((cfg.task, cfg.seed), (row["params"]["key"], int(row["params"]["idx"])))

    def test_kitchen_seed_must_match_the_reviewed_episode(self):
        params = dict(task="PressChicken", split="pretrain", seed="2")
        result = dict(mode="agent", scenario="bench:robocasa", split="validation", splitVersion="v2.2",
                      index=41, params=params, manifestSha256=cases.REVISION,
                      status="incomplete", eval={"success": False})
        cases.check_selection("robocasa", 41, result)
        params["seed"] = "0"
        with self.assertRaises(ValueError):
            cases.check_selection("robocasa", 41, result)

    def test_score_requires_exact_episode_and_official_result(self):
        result = dict(mode="agent", scenario="bench:libero", split="validation", splitVersion="v2.2",
                      index=24, params={"suite": "libero_spatial", "task-id": "0", "init": "0"},
                      manifestSha256=cases.REVISION, status="passed", eval={"success": True})
        cases.check_selection("libero", 24, result)
        for key, value in (("mode", "smoke"), ("index", 1), ("split", "test"), ("splitVersion", "v1"),
                           ("params", {}), ("manifestSha256", "old")):
            with self.assertRaises(ValueError):
                cases.check_selection("libero", 24, {**result, key: value})

    def test_driver_separates_task_limits_from_unavailable_or_inconsistent_scores(self):
        counts = {"deepseek": 19, "sam": 72}
        for reason, success, state in (("success", True, "passed"), ("agent_done", False, "agent_done"),
                                       ("timeout", False, "timeout"), ("horizon_done", False, "horizon_done"),
                                       ("port_crash", False, "error"), ("success", False, "error"),
                                       ("agent_done", True, "error")):
            code = cases.verdict({"endReason": reason, "success": success})
            self.assertEqual(optional.classify(code, counts), state)
        for record in ({"success": True, "endReason": "success", "infra_error": True},
                       {"endReason": "timeout"}, {"success": "false", "endReason": "agent_done"}):
            self.assertEqual(cases.verdict(record), 1)
        self.assertEqual(optional.classify(0, dict(counts, sam=0)), "missing_live_response")
        self.assertEqual(optional.classify(124, counts), "infrastructure_timeout")

    def test_container_output_has_only_bounded_steps_and_boolean_flags(self):
        output = b'log text\nSTEWARD_METRICS {"steps":12,"limit":400,"raw":"untrusted text"}\n'
        self.assertEqual(optional.metrics(output), dict(steps=12, limit=400))
        for data in (b'invalid', b'[]', b'{"steps":-1,"limit":true}', b'{"steps":"1","limit":4294967296}'):
            self.assertEqual(optional.metrics(b"STEWARD_METRICS " + data), {})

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
        full = dict(ok, **driver.score(SimpleNamespace(bench="simplerenv"), google_result(80))[1])
        calls = [OSError("fixture"), (124, ok), (0, dict(ok, sam=0)), (10, ok)] + [(0, ok)] * 26 + [(0, full)] * 6
        with patch.object(optional.worker, "download"), patch.object(optional, "episode", side_effect=calls), \
                self.assertLogs(level="ERROR"):
            optional.execute(jobs.claim_extension(), "placeholder")
        check = jobs.extension_result(self.id)
        self.assertEqual(check["state"], "error")
        self.assertEqual([r["status"] for r in check["cases"]],
                         ["error", "infrastructure_timeout", "missing_live_response", "agent_done"] + ["passed"] * 32)
        self.assertEqual([r["split"] for r in check["cases"]], ["validation"] * 30 + ["test"] * 6)
        self.assertEqual({r["splitVersion"] for r in check["cases"]}, {"v2.2"})
        self.assertEqual([r["success_at_80"] for r in check["cases"][-6:]], [True] * 6)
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

    def test_host_requires_matching_google_evidence_and_live_responses_before_credit(self):
        ok = dict(deepseek=1, sam=1)
        cfg = SimpleNamespace(bench="simplerenv")
        early = dict(ok, **driver.score(cfg, google_result(12))[1])
        timeout = dict(ok, **driver.score(cfg, google_result(80, reason="timeout"))[1])
        calls = [(0, ok)] * 30 + [(0, early), (12, timeout), (0, dict(early, sim_steps=13)),
                                  (0, dict(early, steps=0, sim_steps=0)), (0, dict(early, sam=0)), (1, early)]
        with patch.object(optional.worker, "download"), patch.object(optional, "episode", side_effect=calls):
            optional.execute(jobs.claim_extension(), "placeholder")
        rows = jobs.extension_result(self.id)["cases"]
        self.assertEqual(len(rows), 36)
        self.assertEqual([r["status"] for r in rows[-6:]],
                         ["passed", "timeout", "error", "error", "missing_live_response", "error"])
        self.assertEqual([r["success_within_80"] for r in rows[-6:]], [True] + [False] * 5)
        self.assertTrue(rows[-5]["port_snapshot"] and rows[-5]["end_at_80"])
        self.assertFalse(any(r["success_at_80"] for r in rows[-6:]))

    def test_slow_queue_preserves_each_matrix_and_its_final_publication(self):
        with jobs.transaction() as db:
            db.execute("UPDATE jobs SET created=created-8*86400,state='success' WHERE id=?", (self.id,))
        jobs.submit("other", 101, "e" * 40)
        self.assertEqual(jobs.claim_extension()["id"], self.id)
        jobs.submit("another", 102, "d" * 40)
        jobs.update_extension(self.id, "failure", "Scored", [])
        jobs.submit("third", 103, "a" * 40)
        with patch.object(report, "post") as post:
            self.assertTrue(report.publish_next("placeholder", extensions=True))
            self.assertEqual(post.call_args.args[1]["state"], "failure")

    def test_existing_extension_rows_survive_the_timestamp_migration(self):
        with jobs.transaction() as db:
            db.execute("ALTER TABLE extensions RENAME TO saved")
            db.execute("CREATE TABLE extensions AS SELECT job,state,summary,cases,sent,attempts,next_at FROM saved")
        jobs.init()
        jobs.init()
        self.assertEqual(jobs.claim_extension()["id"], self.id)

    def test_replaced_delivery_cannot_publish_a_late_failure(self):
        old = jobs.claim_extension()
        new = jobs.submit("new", 96, self.sha, report=True)
        jobs.update_extension(old["id"], "failure", "Old", [])
        with patch.object(report, "post") as post:
            self.assertTrue(report.publish_next("placeholder", extensions=True))
            self.assertEqual(post.call_args.args[1]["id"], new)
            self.assertEqual(post.call_args.args[1]["state"], "pending")
            self.assertFalse(report.publish_next("placeholder", extensions=True))
