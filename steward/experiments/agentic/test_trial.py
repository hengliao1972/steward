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
    def test_motion_source_and_independent_import(self):
        import port_motion
        from steward.ego import lite_port_motion

        self.assertIs(port_motion.prepare, lite_port_motion.prepare)
        self.assertIs(port_motion.Rig, lite_port_motion.Rig)
        digest = hashlib.sha256(Path(lite_port_motion.__file__).read_bytes()).hexdigest()
        key = "src/steward/ego/lite_port_motion.py"
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(trial.policy()["sources"][key], digest)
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
                version = trial.policy()
                trial.launch_agent(Path(tmp), 12345, "test", version)
                child = launch.call_args.kwargs["env"]
                self.assertEqual(child.get("STEWARD_LITE_LEGACY_SKILLS"), flag)
                self.assertEqual(child["DEEPSEEK_BASE_URL"], env["DEEPSEEK_BASE_URL"])
                self.assertEqual("原生技能" in launch.call_args.args[0][-1], flag == "1")

    def test_reject_non_standalone_runs(self):
        for engine in ("universal_lite", "bridge", "unknown"):
            with patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine, "RSI_REV": "base"}, clear=True):
                with self.assertRaises(ValueError):
                    trial.engine_name()

    def test_dispatch_and_independent_score(self):
        for engine in trial.PROMPTS:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                self.simulate(Path(tmp), engine, True)
        with tempfile.TemporaryDirectory() as tmp:
            self.simulate(Path(tmp), "bridge", False)

    def simulate(self, root, engine, passed):
        sam = root / "sam" / "0"
        sam.mkdir(parents=True)
        (sam / "services.toml").touch()

        def start(d, group, i, device, port):
            (d / "port").mkdir()
            trial.save(d / "selector.json", dict(body="test", task="fake", split="validation"))
            trial.save(d / "port/eval.json", dict(steps=0, success=False))
            return Mock()

        def launch(d, *args):
            trial.save(d / "port/eval.json", dict(steps=1, success=passed))
            for name, data in {
                "actor": [
                    {"type": "tool_call", "tool": "ego_predict"},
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
            patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine}, clear=True),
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
        self.assertEqual(report["success"], passed, report)
        self.assertEqual(report["false_completion"], not passed)
        self.assertEqual(bridge.called, engine == "bridge")
        self.assertEqual(native.called, engine != "bridge")


if __name__ == "__main__":
    unittest.main()
