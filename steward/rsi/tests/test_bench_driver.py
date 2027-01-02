"""Offline episode driver, batch cancellation and benchmark accounting tests."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from steward_rsi import bench_driver as driver, bench_runner, bench_score
from steward_rsi.__main__ import main
from steward_rsi.config import load


class EpisodeDriverTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "episode"

    def config(self, **options):
        return driver.DriverConfig(**{
            "bench": "robotwin", "task": "place_empty_cup", "seed": 3, "out_dir": self.out,
            "port": 20971, "repo_root": self.root, **options,
        })

    def test_universal_profile_and_promoted_explorer_instructions(self):
        url = "http://127.0.0.1:7420"
        patch_text = driver.ego_runtime_patch(url, owner="operator")
        self.assertIn("owner: operator", patch_text)
        self.assertIn("timeoutMs: 220000", patch_text)
        self.assertIn("mode: native", patch_text)
        self.assertIn("steward-ego-reflection", patch_text)
        self.assertNotIn("mode: native", driver.ego_runtime_patch(url, engine="stock"))
        prompt = driver.build_robot_prompt(self.config(wall_s=82), url, "move a cup")
        self.assertTrue(prompt.startswith(driver.INSTRUCTION_MARKER + "move a cup"))
        self.assertIn("82 秒", prompt)
        self.assertIn("ego_run_python(sam=true)", prompt)
        self.assertIn("ego_plugin_install", prompt)
        self.assertIn("on_motion", prompt)
        self.assertIn("优先用 ego_predict 预测原生技能", prompt)
        self.assertIn("不能额外传 arm 或 target", prompt)
        self.assertIn("只有传感器提供 ee_contact", prompt)
        self.assertIn("TASK_UNCONFIRMED", prompt)

    def test_ci_placeholder_does_not_enable_external_visual_grounding(self):
        env = dict(DEEPSEEK_API_KEY="ci-placeholder")
        driver.resolve_vlm_env(env)
        self.assertNotIn("STEWARD_VLM_BASE_URL", env)
        self.assertNotIn("STEWARD_VLM_API_KEY", env)

    def test_publish_only_step_counts_and_wall_budget(self):
        path = self.root / "public-budget.json"
        driver._publish_clock(path, {"success": False, "steps": True, "horizon_steps": 400}, 5)
        self.assertFalse(path.exists())
        driver._publish_clock(path, {"success": True, "take_action_cnt": 3, "step_lim": 400}, 5.5)
        self.assertEqual(json.loads(path.read_bytes()), {
            "physicsSteps": 3, "horizonSteps": 400, "remainingSeconds": 5,
        })

    def test_episode_refuses_old_perception_and_plugin_evidence(self):
        (self.out / "ego_obs").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            driver.run_episode(self.config())

    def test_render_recovery_is_visible_and_cannot_score_as_a_pinned_run(self):
        for requested, baseline, strict in (("t4", None, True), ("auto", None, False), ("auto", {}, True)):
            cfg = self.config(port_env=dict(STEWARD_RENDER_PIPELINE="t4", STEWARD_RENDER_REQUESTED=requested),
                              baseline_params=baseline)
            report = {"renderer": {"renderer": "native SAPIEN 3", "fallback": "RuntimeError"}}
            driver._verify_rendering(cfg, report)
            self.assertIs(report["renderer_verified"], False)
            self.assertEqual(bool(report.get("infra_error")), strict)
            self.assertIn("Ascend C", report["renderer_error"])

    def test_cli_dry_run_is_offline_and_masks_port_secrets(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(subprocess, "Popen") as spawn:
            rc = main(["bench-driver", "--bench", "robotwin", "--task", "place_empty_cup", "--seed", "3",
                       "--port", "20971", "--out", str(self.out), "--port-env", "API_KEY=sensitive",
                       "--port-python", "sim-python", "--steward-python", "ego-python", "--dry-run"])
        self.assertEqual(rc, 0)
        spawn.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertNotIn("sensitive", output.getvalue())
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["portCmd"][0], "sim-python")
        self.assertEqual(plan["portCmd"][2:6], ["--task", "place_empty_cup", "--key", "3"])
        self.assertEqual(plan["egoCmd"][0], "ego-python")
        self.assertIn("robotwin-aloha-agilex", plan["egoCmd"])
        self.assertEqual(plan["egoUrl"], "http://127.0.0.1:20972")

    def test_robodojo_cpu_selection_requires_fresh_matching_layout(self):
        selector = dict(task="stack_blocks", layout="1", seed="0", renderer="mujoco-cpu", layout_sha256="a"*64)
        cfg = self.config(bench="robodojo", task="stack_blocks", seed=0, baseline_params=selector)
        report = dict(selector, layout=1, seed=0, steps=0, done=False, development_success=False, official=False)
        driver._validate_selection(cfg, report)
        for change in (dict(layout=2), dict(layout_sha256="b"*64), dict(steps=1), dict(official=True), dict(done=True)):
            with self.assertRaises(ValueError):
                driver._validate_selection(cfg, report | change)

    def test_metaworld_pinned_selection(self):
        selector = dict(task="drawer-close-v3", variant="10")
        cfg = self.config(bench="metaworld", task=selector["task"], seed=10, baseline_params=selector)
        report = dict(selector, variant=10, steps=0, success=False)
        driver._validate_selection(cfg, report)
        for change in (dict(variant=0), dict(task="other"), dict(steps=1), dict(success=True)):
            with self.assertRaises(ValueError):
                driver._validate_selection(cfg, report | change)

    def test_libero_suite_selects_body_and_task_id(self):
        plan = driver.dry_run_plan(self.config(bench="libero", task="libero_object:2"))
        self.assertEqual(plan["portEnv"]["STEWARD_BODY"], "libero-mounted-panda-floor")
        self.assertEqual(plan["portCmd"][-2:], ["--task-id", "2"])
        self.assertIn("libero_object", plan["portCmd"])
        self.assertIn("libero-mounted-panda-floor", plan["egoCmd"])

    def test_robocasa_split_override_replaces_default_and_vlabench_track(self):
        default_plan = driver.dry_run_plan(self.config(bench="robocasa", task="PnPCounterToCab"))
        self.assertEqual(default_plan["portCmd"].count("--split"), 1)
        idx = default_plan["portCmd"].index("--split")
        self.assertEqual(default_plan["portCmd"][idx + 1], "target")

        for bench in ("robocasa", "robocasa_gr1"):
            for extra in (["--split", "pretrain"], ["--split=pretrain"]):
                with self.subTest(bench=bench, extra=extra):
                    plan = driver.dry_run_plan(self.config(bench=bench, task="PnPCounterToCab", extra_port_args=extra))
                    split_tokens = [a for a in plan["portCmd"] if a == "--split" or a.startswith("--split=")]
                    self.assertEqual(len(split_tokens), 1)
                    self.assertNotIn("target", plan["portCmd"])
                    self.assertTrue("pretrain" in plan["portCmd"] or "--split=pretrain" in plan["portCmd"])

        vla_plan = driver.dry_run_plan(
            self.config(bench="vlabench", task="select_poker", extra_port_args=["--track", "track_2_cross_category"])
        )
        self.assertIn("--track", vla_plan["portCmd"])
        self.assertIn("track_2_cross_category", vla_plan["portCmd"])

    def test_resolve_vlm_env_handles_placeholders_and_base_url(self):
        env = {
            "STEWARD_VLM_API_KEY": "EMPTY",
            "DEEPSEEK_API_KEY": "sk-real-key",
            "STEWARD_RSI_CONTROLLER_BASE_URL": "https://example.com/v1",
        }
        driver.resolve_vlm_env(env)
        self.assertEqual(env["STEWARD_VLM_API_KEY"], "sk-real-key")
        self.assertEqual(env["STEWARD_VLM_BASE_URL"], "https://example.com/v1")

        env_empty = {"STEWARD_VLM_API_KEY": "EMPTY", "OPENAI_API_KEY": "none"}
        driver.resolve_vlm_env(env_empty)
        self.assertNotIn("STEWARD_VLM_API_KEY", env_empty)
        self.assertNotIn("STEWARD_VLM_BASE_URL", env_empty)

    def test_steward_batch_report_and_three_ports(self):
        plan = driver.dry_run_plan(self.config(bench="steward_bot", task="screw-board"))
        self.assertEqual(plan["mode"], "steward_up")
        self.assertEqual((plan["wcaPort"], plan["robotPort"], plan["apiPort"]), (20971, 20972, 20973))
        self.assertIn("--batch-report", plan["stewardUpCmd"])
        self.assertIn("screw-board", plan["stewardUpCmd"])
        self.assertFalse(self.out.exists())

    def test_invalid_plans_are_rejected_before_launch(self):
        with self.assertRaisesRegex(ValueError, "port"):
            self.config(bench="steward_bot", port=65534)
        with self.assertRaisesRegex(ValueError, "timeouts"):
            self.config(wall_s=float("nan"))
        output = io.StringIO()
        with redirect_stderr(output):
            rc = main(["bench-driver", "--bench", "unsupported", "--task", "x", "--seed", "0",
                       "--out", str(self.out), "--port", "19000", "--dry-run"])
        self.assertEqual(rc, 1)
        self.assertIn("unknown --bench", output.getvalue())

    def test_api_profile_expands_to_a_runnable_dry_run(self):
        profile = Path(__file__).resolve().parents[1] / "profiles" / "npu_8card_api.toml"
        cfg = load(profile)
        plan = bench_runner.plan_benchmark(cfg, self.root / "round one")[0]
        argv = shlex.split(plan.command)
        self.assertEqual(argv[1:4], ["-m", "steward_rsi", "bench-driver"])
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([*argv[3:], "--dry-run"]), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(Path(data["outDir"]), plan.dir.resolve())
        self.assertEqual(data["bench"], plan.benchmark)
        self.assertIn(str(plan.port), data["portCmd"])

    def test_invalid_cli_port_exits_without_launch(self):
        output = io.StringIO()
        with redirect_stderr(output):
            code = main(["bench-driver", "--bench", "robotwin", "--task", "x", "--seed", "0",
                         "--port", "65535", "--out", str(self.out)])
        self.assertEqual(code, 1)
        self.assertIn("base port", output.getvalue())
        self.assertFalse(self.out.exists())

    def test_existing_episode_data_is_never_replaced(self):
        self.out.mkdir()
        old = self.out / "eval.json"
        old.write_text('{"success":true}', encoding="utf8")
        with self.assertRaises(FileExistsError):
            driver.run_episode(self.config())
        self.assertTrue(json.loads(old.read_text())["success"])

    def test_end_conditions_include_both_step_counter_formats(self):
        defaults = dict(stopped=False, timed_out=False, ev={}, dsh_rc=None, port_rc=None, ego_rc=None)
        for fields, reason in [
            ({}, None), ({"ev": {"success": True}}, "success"),
            ({"ev": {"take_action_cnt": 80, "step_lim": 80}}, "horizon_done"),
            ({"ev": {"steps": 10, "horizon_steps": 10}}, "horizon_done"),
            ({"ev": {"steps": 9, "horizon_steps": 10}}, None),
            ({"ev": {"done": True}}, "horizon_done"),
            ({"dsh_rc": 0}, "agent_done"), ({"timed_out": True}, "timeout"),
            ({"ego_rc": 1}, "ego_crash"), ({"port_rc": 1}, "port_crash"),
            ({"dsh_rc": 1}, "dsh_crash"), ({"stopped": True, "ev": {"success": True}}, "cancelled"),
        ]:
            with self.subTest(fields=fields):
                self.assertEqual(driver._classify_port_end(**{**defaults, **fields}), reason)

    def test_startup_cancellation_stops_before_polling_the_port(self):
        proc = Mock()
        with self.assertRaises(driver.DriverCancelled):
            driver._wait_http("http://unused.invalid", proc, 10, "test", should_stop=lambda: True)
        proc.poll.assert_not_called()

    def test_worker_report_cannot_hide_an_error_or_timeout(self):
        passed = {"status": "passed"}
        for report, rc, stop, status in [(passed, 0, None, "passed"), (None, 0, None, "error"),
                                          (passed, 1, None, "error"), (passed, 0, "timeout", "timeout")]:
            with self.subTest(rc=rc, stop=stop):
                self.assertEqual(driver._steward_up_outcome(report, rc, stop)["status"], status)

    def test_port_cleanup_reads_final_report_and_protects_proxy_keys(self):
        template = self.root / "harness"
        template.mkdir()
        (template / "sessions").mkdir()
        cfg = self.config(dsh_template=template, dsh_bin="dsh", instruction="place the cup")
        cfg.t4_fd = 21
        groups = [Mock() for _ in range(3)]
        order = []
        for name, group in zip(("port", "ego", "dsh"), groups):
            group.spawn.return_value.poll.return_value = None
            group.spawn.return_value.returncode = 0

            def finish(role=name, **kw):
                order.append(role)
                if role == "port":
                    (self.out / "eval.json").write_text('{"success":true,"steps":12}', encoding="utf8")

            group.cleanup.side_effect = finish
        groups[2].spawn.return_value.poll.return_value = 0
        env = {"STEWARD_RSI_BRIDGE_URL": "http://unused.invalid", "DEEPSEEK_API_KEY": "secret",
               "STEWARD_VLM_API_KEY": "secret", "STEWARD_RSI_MODEL_PATCH": ""}
        with (patch.dict(os.environ, env), patch.object(driver, "_ManagedGroup", side_effect=groups),
              patch.object(driver, "_wait_http", return_value={}), patch.object(driver, "_http_json") as http,
              patch.object(driver, "build_robot_prompt", return_value="place the cup")):
            self.assertEqual(driver._run_port_episode(cfg), 0)
        self.assertEqual(order, ["dsh", "ego", "port"])
        self.assertEqual(groups[1].spawn.call_args.kwargs["env"]["STEWARD_EGO_INSTRUCTION"], "place the cup")
        self.assertEqual([c.args[2]["action"] for c in http.call_args_list], ["acquire", "release"])
        port = groups[0].spawn.call_args.kwargs
        self.assertEqual(port["pass_fds"], (21,))
        self.assertEqual(port["env"]["STEWARD_T4_FD"], "21")
        for group in groups[1:]:
            self.assertNotIn("STEWARD_T4_FD", group.spawn.call_args.kwargs["env"])
        child = groups[2].spawn.call_args.kwargs["env"]
        self.assertNotIn("STEWARD_VLM_API_KEY", child)
        self.assertNotIn("DEEPSEEK_API_KEY", child)
        self.assertFalse((self.out / "dsh_home" / "sessions").exists())
        self.assertEqual(json.loads((self.out / "driver.json").read_text())["endReason"], "success")
        self.assertEqual(json.loads((self.out / "eval.json").read_text())["steps"], 12)

    def test_startup_crash_invalidates_initial_verdict(self):
        def failed(*args, **kwargs):
            (self.out / "eval.json").write_text('{"success":false}', encoding="utf8")
            raise RuntimeError("port exited early")

        with (patch.object(driver, "_ManagedGroup") as group,
              patch.object(driver, "_wait_http", side_effect=failed)):
            group.return_value.spawn.return_value.returncode = 1
            self.assertEqual(driver._run_port_episode(self.config()), 1)
        group.return_value.cleanup.assert_called_once()
        result = bench_score.score_benchmark_episode(self.out)
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "infra_port_startup_failed")

    @unittest.skipUnless(os.name == "posix", "process groups require POSIX")
    def test_group_reaps_child_and_leader_and_allows_repeated_cleanup(self):
        group = driver._ManagedGroup()
        self.addCleanup(group.cleanup)
        proc = group.spawn([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.addCleanup(proc.stdin.close)
        self.assertEqual(os.getpgid(proc.pid), group.pgid)
        group.cleanup()
        self.assertIsNotNone(proc.returncode)
        self.assertIsNotNone(group.anchor.returncode)
        with patch.object(os, "killpg") as kill:
            group.cleanup()
            kill.assert_not_called()

    def test_runner_stops_the_owned_process_on_cancellation_and_deadline(self):
        profile = Path(__file__).resolve().parents[1] / "profiles" / "npu_8card_api.toml"
        cfg = load(profile)
        cfg.controller.provider = "none"
        for idx, reason in enumerate(("interrupted", "wall_limit")):
            with self.subTest(reason=reason):
                stop = threading.Event()
                if idx == 0:
                    stop.set()
                plan = bench_runner.plan_benchmark(cfg, self.root / str(idx))[0]
                self.assertIn("-m steward_rsi bench-driver", plan.command)
                with (patch.object(bench_runner.subprocess, "Popen") as spawn,
                      patch.object(bench_runner, "stop_group") as cleanup,
                      patch.object(bench_runner.time, "monotonic", side_effect=[0, 10000, 10001])):
                    proc = spawn.return_value
                    proc.pid = 123
                    proc.poll.side_effect = [None, -15]
                    result = bench_runner._run_one(cfg, plan, stop, self.root / "pids", threading.Lock())
                cleanup.assert_called_once_with(proc)
                self.assertEqual(result["endReason"], reason)

    def test_scoring_separates_invalid_episodes_from_timeouts(self):
        for seed, (reason, success) in enumerate([
            ("success", True), ("agent_done", False), ("timeout", False), ("ego_crash", False),
        ]):
            ep = self.out / str(seed)
            ep.mkdir(parents=True)
            (ep / "episode.json").write_text(json.dumps({"benchmark": "robotwin", "task": "place_empty_cup",
                "endReason": "completed", "seed": seed}), encoding="utf8")
            (ep / "eval.json").write_text(json.dumps({"benchmark": "robotwin2", "endReason": reason,
                "success": success, "steps": 4}), encoding="utf8")
        rows, summary = bench_score.score_benchmark_runs([self.out], self.root / "score")
        self.assertEqual([r["stage"] for r in rows], ["success", "incomplete", "timeout", "infra_ego_crash"])
        self.assertEqual({r["benchmark"] for r in rows}, {"robotwin"})
        self.assertEqual(summary["infraFailures"], 1)
        self.assertEqual(summary["successRate"], 0.3333)
        self.assertEqual(summary["successRateAll"], 0.25)
        report = (self.root / "score" / "funnel.md").read_text(encoding="utf8")
        self.assertIn("1/3 (33.3%)", report)
        self.assertIn("1/4 (25.0%)", report)


    def test_cancellation_overrides_partial_success_and_missing_verdict_is_invalid(self):
        self.out.mkdir()
        ev = self.out / "eval.json"
        ep = self.out / "episode.json"
        ev.write_text('{"success":true}', encoding="utf8")
        ep.write_text('{"endReason":"interrupted"}', encoding="utf8")
        result = bench_score.score_benchmark_episode(self.out)
        self.assertFalse(result["valid"])
        self.assertFalse(result["success"])
        ep.unlink()
        ev.write_text('{"steps":4}', encoding="utf8")
        result = bench_score.score_benchmark_episode(self.out)
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "infra_missing_eval")
