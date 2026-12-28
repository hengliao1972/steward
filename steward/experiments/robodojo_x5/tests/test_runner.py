"""Checks for the local simulation entry point. All actuators are mocked."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import run
from controller import batch, ego


class Simulation(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.robot = batch.Evaluation.__new__(batch.Evaluation)
        self.robot.group = 1
        self.robot.out = self.out
        self.robot.send = Mock(side_effect=AssertionError("unexpected simulation command"))

    def test_mismatched_group_and_debug_refused(self):
        expected = dict(current_task=batch.TASK, eval_seed=1, step_budget=800, debug_mode=False)
        for changes in (dict(current_task="other"), dict(eval_seed=2), dict(debug_mode=True)):
            self.robot.env = Mock(return_value=expected | changes)
            with self.assertRaisesRegex(RuntimeError, "unexpected evaluation group"):
                self.robot.verify_group()
        self.robot.env = Mock(return_value=expected)
        self.robot.verify_group()
        self.assertEqual(json.loads((self.out / "group.json").read_text())["eval_seed"], 1)
        self.robot.send.assert_not_called()

    def test_refuse_to_reset_active_or_changed_episode(self):
        initial = dict(
            episode_id="expected",
            steps=0,
            step_limit_enabled=True,
            step_limit=800,
            task=batch.TASK,
            done=False,
            recording=dict(status="idle"),
        )
        for change in (
            dict(episode_id="unexpected"),
            dict(steps=40),
            dict(recording=dict(status="recording")),
            dict(step_limit=400),
            dict(task="other"),
        ):
            self.robot.env = Mock(return_value=initial | change)
            with self.assertRaises(RuntimeError):
                self.robot.begin(1, "expected", change.get("steps", 0))
        self.robot.send.assert_not_called()

    def test_snapshot_is_unique_and_detects_changed_sources(self):
        out = self.out / "snapshot"
        run.freeze(out, {})
        with self.assertRaises(FileExistsError):
            run.freeze(out, {})
        with patch.object(batch, "base", out), patch.object(batch, "here", out / "controller"):
            batch.integrity()
            file = out / "controller" / "task.txt"
            file.chmod(0o600)
            file.write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "changed source"):
                batch.integrity()

    def test_receipt_cannot_execute_twice(self):
        robot = SimpleNamespace(
            out=self.out, step=1, done=False, episode="test", state=lambda: dict(steps=1)
        )
        with (
            patch.object(ego.vision, "mugs", return_value=[{}]),
            patch.object(ego.vision, "branches", return_value=[{}]),
        ):
            runtime = ego.Runtime(robot)
        choice = dict(mug="mug-1", arm="left", hook="hook-1", estimatedSteps=200)
        runtime.catalog = Mock(
            return_value={"rim-1": ("left", "mug-1", dict(selection=choice), 80)}
        )
        params = dict(target="rim-1", arm="left")
        key = runtime.predict("pick", params)["id"]
        with patch.object(ego.motion, "grasp", return_value={}) as grasp:
            runtime.execute(key)
            self.assertEqual(runtime.holding[:2], ("mug-1", "left"))
            with self.assertRaisesRegex(RuntimeError, "bad receipt"):
                runtime.execute(key)
            grasp.assert_called_once()
