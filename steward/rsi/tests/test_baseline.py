"""Offline checks for V0 episode selection, injection and scoring."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from steward_rsi import baseline, bench_driver, bench_runner
from steward_rsi.config import BUNDLED_LIBRARY, load
from steward_rsi.world_icl.store import load_published_wicl_pair


class BaselineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = bench_driver.DriverConfig(
            bench="robotwin", task="click_bell", seed=0, out_dir=self.root, port=18660, repo_root=self.root,
            baseline_params={"task": "click_bell", "key": "0"}, robotwin_seed=0,
        )

    def test_injection_matches_the_recorded_bell_episode(self):
        env = {}
        instruction = "Use the left arm to press the lightweight bell with smooth surface's top center."
        text, version, ids = bench_driver._episode_memory(self.cfg, instruction, env)
        self.assertEqual((version, ids), (3, ("wicl-809422101c20",)))
        self.assertEqual(hashlib.sha256(text.strip().encode()).hexdigest(),
                         "5f5d8e0552e3345dd68ff0521149828520fd849e29251dee768f47791c8cfa2b")
        self.assertEqual(env["STEWARD_WORLD_ICL"], "shadow")
        self.assertEqual(env["STEWARD_WORLD_ICL_ACTIVATION"], "always")
        guidance = json.loads(Path(env["STEWARD_WORLD_ICL_GUIDANCE"]).read_bytes())
        self.assertEqual(guidance["topCardId"], ids[0])

    def test_off_discarding_stale_hints(self):
        env = {"STEWARD_WORLD_ICL": "0", "STEWARD_WORLD_ICL_ACTIVATION": "always",
               "STEWARD_WORLD_ICL_CONTEXT": "old", "STEWARD_WORLD_ICL_GUIDANCE": "old",
               "STEWARD_WORLD_ICL_ACTIVE_PARAMS": "old"}
        self.assertEqual(bench_driver._episode_memory(self.cfg, "press bell", env), ("", None, ()))
        self.assertEqual(env, {"STEWARD_WORLD_ICL": "0", "STEWARD_WORLD_ICL_ACTIVATION": "off"})
        self.assertFalse(list(self.root.iterdir()))

    def test_parent_rsi_guidance_is_not_injected_again(self):
        self.cfg.baseline_params = None
        env = {"STEWARD_WORLD_ICL_ACTIVATION": "always", "STEWARD_WORLD_ICL_GUIDANCE": "parent"}
        self.assertEqual(bench_driver._episode_memory(self.cfg, "press bell", env), ("", None, ()))
        self.assertEqual(env["STEWARD_WORLD_ICL_GUIDANCE"], "parent")

    def test_selection_requires_both_clean_key_and_seed(self):
        report = dict(task="click_bell", key=0, seed=0, task_config="demo_clean")
        bench_driver._validate_selection(self.cfg, report)
        for field, wrong in (("key", 1), ("seed", 2), ("task_config", "demo_randomized")):
            with self.assertRaises(ValueError):
                bench_driver._validate_selection(self.cfg, {**report, field: wrong})

    def test_pinned_artifacts_and_disjoint_training_tasks(self):
        rsi = Path(__file__).resolve().parents[1]
        raw = BUNDLED_LIBRARY.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), baseline.LIBRARY_SHA256)
        self.assertEqual(len(json.loads(raw)["cards"]), 15)
        with (rsi / "baseline-v0.csv").open(encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        self.assertEqual([x["Case"] for x in results],
                         [f"{g}-{i:02}" for g, cases in baseline.VALIDATION.items() for i in cases])
        self.assertEqual(sum(x["State"] == "success" for x in results), 11)
        cfg = load(rsi / "v0-train.toml")
        cfg.output_dir = self.root
        plans = bench_runner.plan_benchmark(cfg, self.root)
        self.assertEqual(len(plans), 4)
        self.assertFalse({p.task for p in plans} & {x["Task"] for x in results})
        pb, lib = load_published_wicl_pair(cfg)
        for p in plans:
            p.dir.mkdir()
            text, _, ids = bench_runner.prepare_world_icl(cfg, p, {}, pb, lib)
            self.assertTrue(text and ids)

    def test_training_uses_the_room_camera_for_both_port_and_ego(self):
        from steward import benchmark
        from steward.assets.generated import GENERATED_DIR

        task_map = self.root / "sources/LIBERO-master/libero/libero/benchmark/libero_suite_task_map.py"
        task_map.parent.mkdir(parents=True)
        task_map.write_text('libero_task_map = {"libero_10": ["LIVING_ROOM_SCENE2", "STUDY_SCENE1", "KITCHEN_SCENE1"]}',
                            encoding="utf-8")
        spec = dict(body="libero-mounted-panda", python="envs/libero/bin/python", port=["{python}", "{body}"],
                    env={"STEWARD_PROFILE_PATH": "{root}/profiles/{body}.yaml"})
        rows = [dict(index=i, scenario="bench:libero", split="train", manifestSha256=baseline.SPLIT_SHA256,
                     params={"suite": "libero_10", "task-id": str(i), "init": "0"}) for i in range(3)]
        profiles = self.root / "profiles"
        profiles.mkdir()
        (profiles / "libero-mounted-panda-living-room.yaml").touch()
        with (patch.object(benchmark, "_catalog", return_value=(self.root, {"libero": spec}, None)),
              patch.object(benchmark, "_select", return_value=rows)):
            for i, room in enumerate(("-living-room", "-study", "")):
                with self.subTest(room=room):
                    args = argparse.Namespace(train_index=i, init=1, bench_root=self.root, repo_root=Path(__file__).resolve().parents[3],
                                              port=18660, out=self.root, seg_config=None, dsh_template=None, dsh_bin="")
                    cfg, = baseline.plan(args)
                    body = "libero-mounted-panda" + room
                    argv, _, env, chosen = bench_driver.build_port_command(cfg)
                    self.assertEqual((chosen, env["STEWARD_BODY"], cfg.seed), (body, body, 1))
                    self.assertIn(body, argv)
                    folder = GENERATED_DIR if room == "-study" else profiles
                    self.assertEqual(Path(env["STEWARD_PROFILE_PATH"]), folder / f"{body}.yaml")

            spec["port"].insert(1, "adapters/benchmarks/robot_ports/planar_bridge.py")
            with patch.dict(os.environ, STEWARD_BENCH_RENDERER="t3", NPU_DEVICE="0"):
                cfg, = baseline.plan(args)
                self.assertEqual(cfg.port_env["STEWARD_BENCH_RENDERER"], "tex_lit")
                self.assertEqual(cfg.port_env["STEWARD_TEX_LIT_DEVICE"], "npu:0")
                args.renderer = "t4"
                cfg, = baseline.plan(args)
                self.assertEqual(cfg.port_env["STEWARD_BENCH_RENDERER"], "t4")
                self.assertNotIn("STEWARD_RENDER_FALLBACK", cfg.port_env)

    def test_comparisons_use_checkout_ports_and_pin_the_requested_device(self):
        repo = Path(__file__).resolve().parents[3]
        with patch.dict(os.environ, {"NPU_DEVICE": "3", "ASCEND_RT_VISIBLE_DEVICES": "4"}):
            for group, port in baseline._PORTS.items():
                for mode in ("native", "t2", "t3", "t4"):
                    with self.subTest(group=group, mode=mode):
                        command = ["python", "-u", f"adapters/benchmarks/{port}"]
                        env = {"PYTHONPATH": "installed"}
                        baseline._comparison_port(repo, group, mode, command, env)
                        self.assertEqual(Path(command[2]), repo / "steward/benchmarks" / port)
                        if mode != "native":
                            self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "3")
                            self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[-1], "installed")
        with self.assertRaises(ValueError):
            baseline._comparison_port(repo, "robotwin", "t4", ["unknown.py"], {})
        self.assertEqual(baseline._renderer("robotwin", "t3"), "t3_pre93")
        self.assertEqual(baseline._renderer("libero", "t3"), "tex_lit")

    def test_renderer_evidence_is_required_before_scoring(self):
        rt = {"using_ascendc": True, "ascendc_captures": 3, "shadows_active": False}
        report = {"renderer": {"renderer": "t4", "runtime": rt}}
        baseline._check_renderer("robotwin", "t4", report)
        for key, value in (("using_ascendc", False), ("other_captures", 1), ("ascendc_captures", 0),
                           ("shadows_active", True)):
            with self.assertRaises(ValueError), patch.dict(rt, {key: value}):
                baseline._check_renderer("robotwin", "t4", report)
        for group in ("robocasa", "libero"):
            mj = {"renderer": "tex_lit", "renderer_runtime": {"mode": "tex_lit", "captures": 1, "device": "npu:0"}}
            baseline._check_renderer(group, "t3", mj)
            for key, value in (("device", "cpu"), ("captures", 0), ("mode", "native")):
                with self.assertRaises(ValueError), patch.dict(mj["renderer_runtime"], {key: value}):
                    baseline._check_renderer(group, "t3", mj)
            with self.assertRaises(ValueError):
                baseline._check_renderer(group, "t4", mj)

    def test_t5_requires_a_mujoco_pipeline(self):
        with self.assertRaisesRegex(ValueError, "No T5"):
            baseline._check_renderer("robotwin", "t5", {"renderer": {"renderer": "t4"}})
        runtime = {"mode": "t4", "captures": 2}
        report = {"renderer": "t4", "renderer_runtime": runtime}
        with self.assertRaisesRegex(ValueError, "pipeline"):
            baseline._check_renderer("libero", "t5", report)
        with self.assertRaisesRegex(ValueError, "pipeline"):
            baseline._check_renderer("libero", "t6", report)
        runtime["pipeline"] = "t5"
        with self.assertRaisesRegex(ValueError, "profiles"):
            baseline._check_renderer("libero", "t5", report)
        runtime["camera_profiles"] = [dict(
            camera="agentview", width=640, height=480, captures=2, camera_samples=2,
            operator="SapienBatchPbrShade", status_checked=True, shading="gouraud", coverage="gl8",
            msaa4=True, adaptive_room=False, rgb_samples=2, rgb_depth_sample=None,
        )]
        baseline._check_renderer("libero", "t5", report)
        with patch.dict(runtime, pipeline="t6"):
            baseline._check_renderer("libero", "t6", report)
        with self.assertRaises(ValueError):
            baseline._check_renderer("libero", "t4", report)
        with patch.object(self.cfg, "bench", "libero"), patch.dict(self.cfg.port_env, STEWARD_RENDER_PIPELINE="t5"):
            baseline._check_episode(self.cfg, "auto", report)
            with self.assertRaises(ValueError):
                baseline._check_episode(self.cfg, "auto", {"renderer": "cpu"})

    def test_infrastructure_failure_does_not_publish_a_score(self):
        output = self.root / "run"
        self.cfg.out_dir = output / "robotwin-00"
        argv = ["baseline", "--bench-root", str(self.root), "--out", str(output)]
        with (patch("sys.argv", argv), patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}, clear=True),
              patch.object(baseline, "plan", return_value=[self.cfg]), patch.object(baseline, "run_episode", return_value=1)):
            self.assertEqual(baseline.main(), 1)
        self.assertFalse((output / "summary.json").exists())
