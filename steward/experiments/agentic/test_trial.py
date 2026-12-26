"""Offline checks for engine dispatch, policy identity and the episode protocol."""

import hashlib
import subprocess
import sys
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import trial


class TestTrial(unittest.TestCase):
    def test_audit_rejects_geometry_only_t4_and_cpu_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trial.save(root / "selector.json", {"renderer": "t4"})
            frame = dict(card=0, group="libero", device="npu:0", batch=1, backend="t4")
            audit = root / "npu_frames.jsonl"
            for backend in ("npu_tex", "t4"):
                audit.write_text(json.dumps(dict(frame, backend=backend)))
                with self.assertRaisesRegex(ValueError, "Wrong renderer"):
                    trial.npu_records(root, 0, "libero")
            audit.write_text(json.dumps(dict(frame, operator="SapienBatchPbrShade")))
            self.assertEqual(len(trial.npu_records(root, 0, "libero")), 1)
            (root / "renderer-failure.txt").write_text("MemoryError")
            with self.assertRaisesRegex(ValueError, "CPU fallback"):
                trial.npu_records(root, 0, "libero")

    def test_port96_selects_the_current_adapter_and_honors_pins(self):
        import port96

        spec = dict(port=["{python}", "adapters/benchmarks/robot_ports/planar_bridge.py", "libero_port"])
        def validation(*args):
            return spec, dict(params={}, body="libero-mounted-panda")

        with patch.object(port96, "_validation", validation), patch.object(sys, "platform", "linux"), \
                patch.dict(os.environ, {}, clear=True):
            row, argv, env = port96.select("libero", 1, 2)
            self.assertEqual(row["renderer"], "t4")
            self.assertEqual(env["STEWARD_RENDER_FALLBACK"], "cpu")
            self.assertEqual(argv[1], str(port96.SRC / "benchmarks/robot_ports/planar_bridge.py"))
            for version, expected in (("t2", "npu_tex"), ("t3", "tex_lit"), ("t4", "t4"), ("cpu", "native")):
                row, _, env = port96.select("libero", 1, 2, version)
                self.assertEqual(row["renderer"], expected)
                self.assertNotIn("STEWARD_RENDER_FALLBACK", env)

    def test_rsi_train_renderer_selection_preserves_the_approved_case(self):
        import port96

        spec = dict(port=["{python}", "adapters/benchmarks/robot_ports/planar_bridge.py", "libero_port"])
        case = dict(benchmark="libero", index=1, body="libero-mounted-panda", fixed={}, params={})
        key = ("libero", 1)
        catalog = {key: case}
        def panel():
            return {"libero": spec}, catalog, {key: port96._match(case, catalog)}

        with patch.object(port96, "catalog_train", panel), patch.object(sys, "platform", "linux"), \
                patch.dict(os.environ, {"RSI_REV": "base"}, clear=True):
            for version, expected in ((None, "t4"), ("t2", "npu_tex"), ("t3", "tex_lit")):
                row, _, env = port96.select(*key, card=2, renderer=version)
                self.assertEqual(row["selection"], "panel")
                self.assertEqual(row["caseSha256"], trial.fingerprint(case))
                self.assertEqual(row["renderer"], expected)
                self.assertEqual(env["STEWARD_BENCH_RENDERER"], expected)
            with self.assertRaisesRegex(ValueError, "outside the 48-case train panel"):
                port96.select("libero", 2, card=2, renderer="t4")

    def test_motion_source_and_independent_import(self):
        import port_motion
        from steward.ego import lite_port_motion, plus_bench_hooks

        self.assertIs(port_motion.prepare, lite_port_motion.prepare)
        self.assertIs(port_motion.Rig, lite_port_motion.Rig)
        digest = hashlib.sha256(Path(lite_port_motion.__file__).read_bytes()).hexdigest()
        key = "src/steward/ego/lite_port_motion.py"
        with patch.dict(os.environ, {}, clear=True):
            guidance, version = trial.policy()
            self.assertEqual(guidance, "")
            self.assertEqual(version["engine"], "bridge")
            self.assertEqual(version["sources"][key], digest)
            self.assertEqual(version["sources"]["src/steward/ego/plus_bench_hooks.py"],
                             hashlib.sha256(Path(plus_bench_hooks.__file__).read_bytes()).hexdigest())
            self.assertNotIn("hooks/bench_hooks.py", version["sources"])
        env = dict(os.environ)
        for name in ("STEWARD_SOURCE", "PYTHONPATH"):
            env.pop(name, None)
        subprocess.run([sys.executable, "-B", "-c",
                        "from port_motion import Rig; Rig('libero-mounted-panda')"],
                       cwd=trial.ROOT / "hooks", env=env, check=True, timeout=30)

    def test_lite_agent_configuration(self):
        for flag in (None, "0", "1"):
            env = dict(STEWARD_EGO_ENGINE="universal_lite", DEEPSEEK_BASE_URL="https://example.invalid")
            if flag is not None:
                env["STEWARD_LITE_LEGACY_SKILLS"] = flag
            with (self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp,
                  patch.dict(os.environ, env, clear=True), patch.object(trial, "profile"),
                  patch.object(trial, "credential", return_value="dummy"),
                  patch.object(trial.subprocess, "Popen") as launch, patch.object(trial.threading, "Thread")):
                launch.return_value.pid = 1
                _, version = trial.policy()
                trial.launch_agent(Path(tmp), 12345, "test", "", version)
                child = launch.call_args.kwargs["env"]
                self.assertEqual(child.get("STEWARD_LITE_LEGACY_SKILLS"), flag)
                self.assertEqual(child["DEEPSEEK_BASE_URL"], env["DEEPSEEK_BASE_URL"])
                self.assertEqual("原生技能" in launch.call_args.args[0][-1], flag == "1")

    def test_rsi_requires_bridge_or_explicit_slim_lite(self):
        for engine in ("universal_lite", "universal_plus", "unknown"):
            with patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine, "RSI_REV": "base"}, clear=True):
                with self.assertRaises(ValueError):
                    trial.engine_name()
        with patch.dict(os.environ, {"RSI_REV": "base", "RSI_LITE_BIDIRECTIONAL": "1",
                                     "STEWARD_EGO_ENGINE": "universal_lite"}, clear=True):
            self.assertEqual(trial.engine_name(), "universal_lite")
            os.environ["STEWARD_LITE_LEGACY_SKILLS"] = "1"
            with self.assertRaises(ValueError):
                trial.engine_name()

    def test_standalone_validation_is_separate_from_rsi_training(self):
        import port96

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(port96.active_split(), "validation")
            for key in ("RSI_REV", "RSI_CASE"):
                with patch.dict(os.environ, {key: "pinned"}):
                    self.assertEqual(port96.active_split(), "train")
                    os.environ["STEWARD_AGENT_SPLIT"] = "validation"
                    with self.assertRaises(ValueError):
                        port96.active_split()

    def test_shared_helpers_are_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rev = work / "candidate"
            rev.mkdir()
            (rev / "guidance.txt").write_text("Use rsi_scale when appropriate.")
            (rev / "helpers.py").write_text("def rsi_scale(value): return value * 2")
            with patch.dict(os.environ, {"RSI_REV": str(rev)}, clear=True):
                controller = Mock(out_dir=work)
                no_call = {"source": "result = 'rsi_scale'"}
                self.assertIs(trial.Bridge.with_shared(controller, no_call, "helpers.py"), no_call)
                call = {"source": "result = rsi_scale(3)"}
                composed = trial.Bridge.with_shared(controller, call, "helpers.py")
                self.assertTrue(composed["source"].startswith("def rsi_scale("))
                self.assertNotIn("def ", call["source"])
                _, before = trial.policy()
                (rev / "helpers.py").write_text("def rsi_scale(value): return value * 3")
                _, after = trial.policy()
                self.assertNotEqual(before["policySha256"], after["policySha256"])
                self.assertEqual(before["sources"], after["sources"])
                self.assertIn("src/steward/ego/lite_port_motion.py", before["sources"])

    def test_dispatch_and_independent_score(self):
        for engine in trial.PROMPTS:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                self.simulate(Path(tmp), engine, True)
        with tempfile.TemporaryDirectory() as tmp:
            self.simulate(Path(tmp), "bridge", False)

    def test_managed_trial_rechecks_and_uses_the_replacement_pair(self):
        with tempfile.TemporaryDirectory() as tmp, patch("rsi_worker.port_pair", return_value=18002) as pick:
            root = Path(tmp)
            self.simulate(root, "bridge", True, managed=True)
            pick.assert_called_once_with(18000, 0)
            run = trial.read(root / "runs/fake/run.json")
            self.assertEqual((run["requested_port"], run["port"]), (18000, 18002))

    def simulate(self, root, engine, passed, managed=False):
        sam = root / "sam" / "0"
        sam.mkdir(parents=True)
        (sam / "services.toml").touch()

        def start(d, group, i, device, port):
            self.assertEqual(port, 18002 if managed else 18000)
            (d / "port").mkdir()
            trial.save(d / "selector.json", dict(body="test", task="fake", split="validation", renderer="npu_tex"))
            trial.save(d / "port/eval.json", dict(steps=0, success=False))
            return Mock()

        def launch(d, *args):
            self.assertEqual(args[0], 18003 if managed else 18001)
            trial.save(d / "port/eval.json", dict(steps=1, success=passed))
            for name, data in {
                "actor": [
                    {"type": "tool_call", "tool": "ego_predict", "callId": "a"},
                    {"type": "tool_result", "callId": "a", "status": "completed",
                     "result": json.dumps({"trialClock": {"physicsSteps": 0}})},
                    {"type": "final", "text": "TASK_COMPLETE"},
                ],
                "cells": [{"ok": True, "sam": True}],
                "npu_frames": [
                    {"card": 0, "group": "libero", "backend": "npu_tex", "device": "npu:0", "batch": 1}
                ],
            }.items():
                (d / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in data))
            return Mock(**{"poll.return_value": 0}), Mock(), 1.0

        rt = Mock(objects={}, segmentation={}, last_error="", engine_name=engine)
        rt.control.return_value = {"engine": engine}
        rt.hooks.status.return_value = {"stats": {"on_estimate": 1, "on_motion": 1, "on_plan": 1}}
        rt.corrections.snapshot.return_value = {}
        rt.busy.return_value = rt.binding.busy.return_value = False
        with (
            patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine, "RSI_MANAGED_LANE": str(int(managed))}, clear=True),
            patch.object(trial, "ROOT", root),
            patch.object(trial, "Bridge", return_value=rt) as bridge,
            patch.object(trial, "ThreadingHTTPServer"),
            patch.object(trial.socket, "socket"),
            patch.object(trial, "credential"),
            patch.object(trial, "start", start),
            patch.object(trial, "stop"),
            patch.object(trial, "ready", return_value={"embodiment": "test"}),
            patch.object(trial, "precheck"),
            patch.object(trial, "launch_agent", launch),
            patch.object(trial, "_classify_port_end", return_value="agent_done"),
            patch("steward.ego.segmenter.Segmenter.from_files"),
            patch("steward.cli._start_ego", return_value=(rt, Mock())) as native,
        ):
            report = trial.episode("libero", 1, 0, 18000, "fake")
        self.assertEqual(report["engine"], engine)
        self.assertEqual(report["tool_clocks"]["recorded"], 1)
        self.assertEqual(trial.read(root / "runs/fake/tool_clocks.json")[0]["trialClock"], {"physicsSteps": 0})
        self.assertEqual(report["success"], passed, report)
        self.assertEqual(report["false_completion"], not passed)
        self.assertEqual(bridge.called, engine == "bridge")
        self.assertEqual(native.called, engine != "bridge")


if __name__ == "__main__":
    unittest.main()
