"""Offline Google Robot selection, budget and terminal verdict tests."""

import importlib.util
import itertools
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from steward_rsi import bench_driver as driver, bench_score


BODY = "simplerenv-google-robot"
T3 = dict(STEWARD_BENCH_RENDERER="tex_lit", STEWARD_RENDER_PIPELINE="t3", STEWARD_RENDER_REQUESTED="t3",
          NPU_DEVICE="7", SX_STEP_COUNT="all")


def report(steps=0, **overrides):
    return {
        "key": "coke_h", "idx": 0, "env_name": "GraspSingleOpenedCokeCanInScene-v0",
        "body": BODY, "robot": "google_robot_static", "lang": "pick up the can",
        "control_hz": 3, "max_steps": 80, "renderer": "native", "step_count": "all",
        "official_comparable": True, "steps": steps, "sim_steps": steps, "final": False,
        **overrides,
    }


def t3_report(steps=0, **overrides):
    runtime = dict(ready=True, device="npu:0", physical_card="7", mode="tex_lit",
                   resolution=[512, 640], camera="overhead_camera", captures=steps + 1, fallback=False)
    return report(steps, renderer="tex_lit", official_comparable=False, renderer_runtime=runtime, **overrides)


class SimplerEnvDriverTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"

    def config(self, **overrides):
        return driver.DriverConfig(**{
            "bench": "simplerenv", "task": "coke_h", "seed": 0, "body_override": BODY,
            "port": 20961, "repo_root": self.root, "out_dir": self.out, "dsh_bin": "dsh",
            "port_env": {"STEWARD_BENCH_RENDERER": "native", "SX_STEP_COUNT": "all"}, **overrides,
        })

    def test_only_explicit_google_profile_selects_the_official_grid(self):
        for changes in (dict(body_override=""), dict(bench="simplerenv_widowx"), dict(bench="robotwin"),
                        dict(body_override="simplerenv-widowx"), dict(baseline_params={})):
            self.assertFalse(self.config(**changes)._google_80)
        for key, count in (("coke_h", 100), ("coke_s", 100), ("coke_v", 100), ("move_near", 240)):
            for idx in range(count):
                cfg = self.config(task=key, seed=idx)
                rec = report(key=key, idx=idx)
                if key == "move_near":
                    rec["env_name"] = "MoveNearGoogleBakedTexInScene-v0"
                self.assertEqual(driver._google_report(cfg, rec, "initial")["horizon_steps"], 80)
            for idx in (count, -1, False, 0.0):
                with self.assertRaises(ValueError):
                    self.config(task=key, seed=idx)
        with self.assertRaises(ValueError):
            self.config(task="unknown")

    def test_pinned_baseline_selector_preserves_endpoint(self):
        cfg = self.config(baseline_params={"key": "coke_h", "idx": "0"})
        self.assertTrue(cfg._google_80)
        driver._validate_selection(cfg, report())
        with self.assertRaises(ValueError):
            driver._validate_selection(cfg, report(idx=1))
        early = driver._google_report(cfg, report(32, final=True, success=True), "final")
        self.assertTrue(early["port_snapshot"])
        self.assertFalse(early["success"])

    def test_native_launch_and_public_prompt(self):
        root = Path(__file__).resolve().parents[3]
        for bench, body, task, idx, camera, robot in (
            ("simplerenv", BODY, "move_near", 239, "overhead_camera", "google_robot"),
            ("simplerenv_widowx", "simplerenv-widowx", "widowx_stack_cube", 23, "3rd_view_camera", "widowx"),
        ):
            cfg = self.config(repo_root=root, bench=bench, body_override=body, task=task, seed=idx, port_env={})
            with patch.dict(os.environ, STEWARD_SIMPLERENV_PYTHON="/sim/python"):
                argv, cwd, env, selected = driver.build_port_command(cfg)
            self.assertEqual((argv[0], selected), ("/sim/python", body))
            self.assertTrue((cwd / "simplerenv_port.py").is_file())
            self.assertEqual(argv[argv.index("--idx")+1], str(idx))
            self.assertEqual(env["STEWARD_BODY"], body)
            self.assertEqual(env["SX_ROBOT"], robot)
            self.assertEqual((env["SX_STEP_COUNT"], env["STEWARD_BENCH_RENDERER"]), ("all", "native"))
            prompt = driver.build_robot_prompt(cfg, "", "pick up the object")
            self.assertIn(camera, prompt)
            self.assertNotIn(task, prompt)
            with self.assertRaises(ValueError):
                driver.build_port_command(self.config(repo_root=root, bench=bench, body_override=body,
                                                      task=task, seed=idx+1, port_env={}))

    def test_libero_variants_check_the_suite_and_initial_state(self):
        selector = {"suite": "test_suite", "task-id": "0", "init": "0"}
        for name in ("libero_pro", "libero_plus"):
            cfg = self.config(bench=name, baseline_params=selector)
            driver._validate_selection(cfg, dict(suite="test_suite", task_id=0, init=0))
            with self.assertRaises(ValueError):
                driver._validate_selection(cfg, dict(suite="test_suite", task_id=0, init=1))

    def test_initial_and_terminal_reports_must_match_the_requested_episode(self):
        cfg = self.config()
        for phase, rec in (("initial", report()), ("final", report(80, final=True, success=True))):
            for k, bad in dict(key="coke_v", idx=1, body="simplerenv-widowx", env_name="wrong", robot="widowx",
                               renderer="npu_tex", step_count="motion", control_hz=5, max_steps=60,
                               official_comparable=1, steps=True, sim_steps=12, final=1, infra_error=True).items():
                with self.subTest(phase=phase, key=k), self.assertRaises(ValueError):
                    driver._google_report(cfg, {**rec, k: bad}, phase)
        for rec in (report(1), report(lang="  "), report(idx=False), report(final=True, success=True)):
            with self.assertRaises(ValueError):
                driver._google_report(cfg, rec, "initial")
        for rec in (report(10), report(80), report(80, final=True), report(80, final=True, success=1),
                    report(81, final=True, success=True), report(-1, final=True, success=False)):
            with self.assertRaises(ValueError):
                driver._google_report(cfg, rec, "final")

    def episode(self, final, *, initial=None, running=None, body=BODY, dsh_rc=0, timed_out=False, **options):
        cfg = self.config(wall_s=0.25 if timed_out else 1800, **options)
        port, ego, dsh = Mock(), Mock(), Mock()
        for group in (port, ego, dsh):
            group.spawn.return_value.poll.return_value = None
            group.spawn.return_value.returncode = 0
        dsh.spawn.return_value.poll.return_value = dsh_rc
        path = self.out / "eval.json"

        def write(rec):
            path.write_text(json.dumps(rec), encoding="utf-8")

        def start_port(*args, **kwargs):
            write(initial or report())
            return port.spawn.return_value

        port.spawn.side_effect = start_port
        port.cleanup.side_effect = lambda **kw: write(final)
        dsh.spawn.return_value.stdin.close.side_effect = lambda: write(running or report(14))
        with (patch.object(driver, "_ManagedGroup", side_effect=[port, ego, dsh]),
              patch.object(driver, "_wait_http", return_value={"embodiment": body}),
              patch.object(driver, "_episode_memory", return_value=("", None, ())),
              patch.object(driver, "_http_json"),
              patch.object(driver, "_prepare_dsh_home", return_value=self.out / "home"),
              patch.object(driver, "build_robot_prompt", return_value="pick up the can"),
              patch.object(driver.time, "monotonic", side_effect=itertools.count())):
            rc = driver._run_port_episode(cfg)
        ev = json.loads(path.read_bytes())
        dr = json.loads((self.out / "driver.json").read_bytes())
        self.assertEqual(ev["endReason"], dr["endReason"])
        self.assertEqual(bool(rc), dr["infraError"])
        self.assertEqual(bench_score.score_benchmark_episode(self.out)["valid"], rc == 0)
        if ev["endReason"] == "port_startup_failed":
            ego.spawn.assert_not_called()
        return rc, ev

    def test_wrong_port_is_rejected_before_ego_starts(self):
        rc, ev = self.episode(report(80, final=True, success=True), body="simplerenv-widowx")
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "port_startup_failed", False))

    def test_non_fresh_start_is_rejected_before_ego_starts(self):
        rc, ev = self.episode(report(80, final=True, success=True), initial=report(1))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "port_startup_failed", False))

    def test_early_signal_snapshot_is_auditable_but_does_not_win(self):
        rc, ev = self.episode(report(14, final=True, success=True))
        self.assertEqual((rc, ev["endReason"]), (0, "agent_done"))
        self.assertEqual((ev["port_snapshot"], ev["end_at_80"], ev["success"]), (True, False, False))
        budget = json.loads((self.out / "public-budget.json").read_bytes())
        self.assertEqual((budget["physicsSteps"], budget["horizonSteps"]), (14, 80))
        self.assertNotIn("port_snapshot", budget)

    def test_final_step_success(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end)
        self.assertEqual((rc, ev["endReason"], ev["horizon_steps"]), (0, "success", 80))
        self.assertEqual((ev["port_snapshot"], ev["end_at_80"], ev["success"]), (True, True, True))

    def test_ci_accepts_the_first_positive_control_step_on_either_renderer(self):
        for base in (report, t3_report):
            env = dict(T3 if base is t3_report else self.config().port_env, SX_STOP_ON_SUCCESS="1")
            initial = dict(base(), stop_on_success=True, official_comparable=False)
            for steps in (1, 27, 79, 80):
                with self.subTest(renderer=initial["renderer"], steps=steps):
                    end = dict(base(steps), stop_on_success=True, official_comparable=False, final=True, success=True)
                    rc, ev = self.episode(end, initial=initial, running=end, port_env=env, dsh_rc=None)
                    self.assertEqual((rc, ev["endReason"], ev["steps"]), (0, "success", steps))
                    self.assertTrue(ev["port_snapshot"] and ev["success"] and ev["success_within_80"])
                    self.assertEqual((ev["end_at_80"], ev["success_at_80"]), (steps == 80, steps == 80))

    def test_ci_rejects_zero_steps_changed_verdict_or_late_success(self):
        env = dict(T3, SX_STOP_ON_SUCCESS="1")
        initial = t3_report(stop_on_success=True)
        early = t3_report(14, stop_on_success=True, final=True, success=True)
        zero = dict(initial, final=True, success=True)
        for running, final, dsh_rc, timeout, reason in (
            (initial, zero, 0, False, "agent_done"),
            (early, dict(early, steps=15, sim_steps=15), 0, False, "worker_error"),
            (early, dict(early, success=False), 0, False, "worker_error"),
            (early, early, 0, True, "timeout"),
            (early, early, 1, False, "dsh_crash"),
            (initial, early, None, True, "timeout"),
        ):
            with self.subTest(reason=reason, final=final):
                _, ev = self.episode(final, initial=initial, running=running, dsh_rc=dsh_rc, timed_out=timeout,
                                     port_env=env)
                self.assertEqual(ev["endReason"], reason)
                self.assertFalse(ev["success"] or ev["success_within_80"] or ev["success_at_80"])
                if reason != "worker_error":
                    self.assertEqual(ev["port_snapshot"], final["success"])

    def test_ci_requires_the_port_to_confirm_the_same_stopping_rule(self):
        env = dict(T3, SX_STOP_ON_SUCCESS="1")
        for override in (dict(port_env=dict(env, SX_STOP_ON_SUCCESS="true")),
                         dict(port_env=env, stop_on_success=False)):
            with self.assertRaises(ValueError):
                self.config(**override)
        for mode in (None, False, 1):
            with self.assertRaises(ValueError):
                driver._google_report(self.config(port_env=env), t3_report(stop_on_success=mode), "initial")
        with self.assertRaises(ValueError):
            driver._google_report(self.config(port_env=T3), t3_report(stop_on_success=True), "initial")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "port observations require numpy")
    def test_ci_port_stops_inside_a_multi_step_wait_and_keeps_the_successful_frame(self):
        import numpy as np

        root = Path(__file__).resolve().parents[2]
        stubs = {k: Mock() for k in ("sapien", "sapien.core", "transforms3d", "transforms3d.euler",
                                     "transforms3d.quaternions")}
        with patch.dict(sys.modules, stubs), patch.dict(os.environ, SX_STEP_COUNT="all"):
            port = runpy.run_path(str(root / "benchmarks/simplerenv/simplerenv_port.py"))
        for early in (True, False):
            cls = port["SimplerPort"]
            bot = cls.__new__(cls)
            bot.stop_on_success, bot.over, bot.max_steps = early, False, 80
            bot.steps = bot.sim_steps = bot.grip_steps = bot.t = bot.frame_dt = 0
            bot.dt = 1 / 3
            bot._finger_metric = bot._moving = bot._action = lambda: 0
            bot.env = Mock()
            bot.env.step.side_effect = [(i, 0, success, False, {"success": np.array([success])})
                                        for i, success in enumerate([False, True, False], 1)]
            reports = []
            bot._dump = lambda: reports.append((bot.over, bot.success_now, bot.steps))
            if early:
                with self.assertRaises(port["EpisodeOver"]):
                    bot.wait_until(None, 1, 30)
                self.assertEqual(reports[0], (True, True, 2))
                self.assertEqual((bot.obs, bot.env.step.call_count), (2, 2))
            else:
                bot.wait_until(None, 1, 30)
                self.assertEqual(reports, [(False, False, 3)])

    def test_final_step_miss_ends_without_waiting_for_the_controller(self):
        end = report(80, final=True, success=False)
        rc, ev = self.episode(end, running=end, dsh_rc=None)
        self.assertEqual((rc, ev["endReason"], ev["success"]), (0, "horizon_done", False))

    def test_timeout_precedes_late_success(self):
        rc, ev = self.episode(report(80, final=True, success=True), dsh_rc=None, timed_out=True)
        self.assertEqual((rc, ev["endReason"], ev["port_snapshot"], ev["success"]), (0, "timeout", True, False))

    def test_controller_exit_cannot_override_the_deadline(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end, dsh_rc=0, timed_out=True)
        self.assertEqual((rc, ev["endReason"], ev["success"]), (0, "timeout", False))

    def test_crash_at_the_endpoint_invalidates_the_episode(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end, dsh_rc=1)
        self.assertEqual((rc, ev["endReason"], ev["port_snapshot"], ev["success"]), (1, "dsh_crash", True, False))

    def test_changed_selector_after_cleanup_cannot_pass(self):
        rc, ev = self.episode(report(80, final=True, success=True, idx=1), running=report(80, final=True, success=True))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    def test_missing_terminal_record_invalidates_the_episode(self):
        rc, ev = self.episode(report(14))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    def test_intermediate_mismatch_cannot_be_repaired_by_final_record(self):
        rc, ev = self.episode(report(80, final=True, success=True), running=report(10, sim_steps=12))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    def test_t3_selection_must_be_complete_and_explicit(self):
        for name in ("STEWARD_BENCH_RENDERER", "STEWARD_RENDER_PIPELINE", "STEWARD_RENDER_REQUESTED", "NPU_DEVICE"):
            env = {k: v for k, v in T3.items() if k != name}
            for rec in (report(), t3_report()):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    driver._google_report(self.config(port_env=env), rec, "initial")
        with self.assertRaises(ValueError):
            driver._google_report(self.config(), t3_report(), "initial")
        with self.assertRaises(ValueError):
            driver._google_report(self.config(port_env=T3), report(), "initial")

    def test_t3_requires_the_assigned_card_and_valid_camera_evidence_at_each_phase(self):
        cfg = self.config(port_env=T3)
        for phase, rec in (("initial", t3_report()), ("running", t3_report(5)),
                           ("final", t3_report(80, final=True, success=True))):
            for bad in (dict(ready=1), dict(device="cpu"), dict(physical_card="0"), dict(mode="npu_tex"),
                        dict(camera="3rd_view_camera"), dict(resolution=[640, 512]), dict(resolution=[512.0, 640]),
                        dict(captures=0), dict(captures=True), dict(fallback=True)):
                with self.subTest(phase=phase, bad=bad), self.assertRaises(ValueError):
                    driver._google_report(cfg, dict(rec, renderer_runtime={**rec["renderer_runtime"], **bad}), phase)
            for invalid in (dict(renderer_runtime=None), dict(official_comparable=True), dict(renderer="native")):
                with self.subTest(phase=phase, invalid=invalid), self.assertRaises(ValueError):
                    driver._google_report(cfg, {**rec, **invalid}, phase)

    def test_t3_retains_the_stop_snapshot_and_the_fixed_step_score(self):
        for steps in (14, 80):
            with self.subTest(steps=steps):
                final = t3_report(steps, final=True, success=True)
                rc, ev = self.episode(final, initial=t3_report(), running=t3_report(14), port_env=T3)
                self.assertEqual((rc, ev["port_snapshot"], ev["end_at_80"], ev["success"]),
                                 (0, True, steps == 80, steps == 80))
                self.assertEqual(ev["renderer_runtime"], final["renderer_runtime"])
                self.assertIs(ev["official_comparable"], False)

    def test_native_frame_during_t3_run_invalidates_a_later_success(self):
        rc, ev = self.episode(t3_report(80, final=True, success=True), initial=t3_report(),
                              running=report(14), port_env=T3)
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "camera buffers require numpy")
    def test_port_counts_completed_camera_observations_and_filters_worker_metadata(self):
        import numpy as np

        root = Path(__file__).resolve().parents[2]
        stubs = {k: Mock() for k in ("sapien", "sapien.core", "transforms3d", "transforms3d.euler",
                                     "transforms3d.quaternions")}
        with (patch.dict(sys.modules, stubs),
              patch.dict(os.environ, T3, STEWARD_BODY=BODY, STEWARD_PROFILE_DIR=str(root / "embodiments/generated"))):
            port = runpy.run_path(str(root / "benchmarks/simplerenv/simplerenv_port.py"))
            uid = "overhead_camera"
            worker = dict(ready=True, device="npu:0", physical_card="7", mode="tex_lit", benchmark="simplerenv",
                          render_mode="SAPIEN2_TEXCLAY_TEX_LIT", resolution=[512, 640], cameras=[uid], vendor="private")
            bridge = SimpleNamespace(cameras=(uid,), runtime=worker, height=512, width=640)
            rgb = np.zeros((512, 640, 3), dtype=np.uint8)
            depth = np.ones((512, 640), dtype=np.float32)
            renderer = SimpleNamespace(index=1, bridges={uid: bridge}, render=lambda name: (rgb, depth))
            official = SimpleNamespace(uid=uid, camera=SimpleNamespace(width=640, height=512), texture_names=["Color"])
            camera = port["NpuRenderCamera"](official, renderer)
            bot = port["SimplerPort"].__new__(port["SimplerPort"])
            bot.cam, bot.npu_render, bot.U = uid, renderer, SimpleNamespace(_cameras={uid: camera})
            bot.obs = {"image": {uid: dict(rgb=rgb, depth=depth[..., None])}}
            with self.assertRaises(RuntimeError):
                bot._google_t3_runtime()
            camera.get_images()
            self.assertEqual(bot._google_t3_runtime(), t3_report()["renderer_runtime"])
            camera.get_images()
            self.assertEqual(bot._google_t3_runtime()["captures"], 2)
            for bad in (dict(cameras=[]), dict(render_mode="SAPIEN2_TEXCLAY"), dict(physical_card="6")):
                with patch.dict(worker, bad), self.assertRaises(RuntimeError):
                    bot._google_t3_runtime()
            base = "base_camera"
            base_runtime = dict(worker, cameras=[base], resolution=[128, 128])
            base_bridge = SimpleNamespace(runtime=base_runtime, cameras=(base,), height=128, width=128)
            renderer.bridges = {base: base_bridge, uid: bridge}
            base_official = SimpleNamespace(uid=base, camera=SimpleNamespace(width=128, height=128), texture_names=["Color"])
            base_camera = port["NpuRenderCamera"](base_official, renderer)
            bot.U._cameras = {base: base_camera, uid: camera}
            base_rgb, base_depth = rgb[:128, :128], depth[:128, :128]
            renderer.render = lambda name: (base_rgb, base_depth) if name == base else (rgb, depth)
            bot.obs["image"][base] = dict(rgb=base_rgb, depth=base_depth[..., None])
            base_camera.get_images()
            renderer.index = 2
            self.assertEqual(bot._google_t3_runtime(), t3_report(1)["renderer_runtime"])
            with patch.dict(base_runtime, device="cpu"), self.assertRaises(RuntimeError):
                bot._google_t3_runtime()
