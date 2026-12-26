"""Cross-check controller, queued worker, trial and the no-robot replay boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
from unittest.mock import patch

import baseline96
import research_policy as policy
from research_replay import replay
from rsi_worker import validate
import trial


class TestResearchPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                STEWARD_EGO_ENGINE="universal_lite",
                RSI_RESEARCH="1",
                RSI_NATIVE_CORE="1",
                RSI_LITE_BIDIRECTIONAL="1",
                RSI_WORKER_ROLE="kitchen",
                RSI_REV=str(self.tmp),
            )
        )
        for k in ("STEWARD_LITE_LEGACY_SKILLS", "RSI_BASELINE"):
            os.environ.pop(k, None)
        self.base = baseline96.load_baseline()

    def test_pinned_trial_policy(self):
        generated = trial.SRC / "dsh/packages/dsh-tool-ego/lib/index.js"
        read = Path.read_bytes
        self.enterContext(
            patch.object(Path, "read_bytes", lambda p: b"offline-DSH" if p == generated else read(p))
        )
        self.enterContext(
            patch("research_runtime.pinned_sources", return_value={"research_image": "offline"})
        )
        name = "src/steward/ego/segmenter.py"
        current = policy.original(name)
        candidate = dict(self.base, robot=policy.encode({name: current + "\nVALUE_FOR_TEST = 11\n"}))

        def snapshot(p):
            for file, raw in baseline96._contents(p).items():
                (self.tmp / file).write_bytes(raw)
            _, meta = trial.policy()
            self.assertTrue(meta["researchMode"])
            self.assertEqual(meta["policySha256"], baseline96.policysha(p))
            return meta

        a, b = snapshot(self.base), snapshot(candidate)
        self.assertEqual(a["sources"], b["sources"])
        self.assertNotEqual(a["policySha256"], b["policySha256"])
        payload = json.loads(candidate["robot"])
        payload["source"] = "stale"
        (self.tmp / "robot.json").write_text(json.dumps(payload))
        with self.assertRaises(ValueError):
            trial.policy()
        with patch.dict(os.environ, RSI_RESEARCH="0"), self.assertRaises(ValueError):
            trial.policy()

    def test_job_id_and_heldout(self):
        def job(tag):
            validate(dict(revision="x0120", tag=tag, g="libero", i=85), "x0120")

        job("x0120-libero-85")
        job("x0120-libero-85-try2")
        for tag in ["h-x0120-libero-85", "x0120-libero-85-repeat", "r01-libero-85", "x0120-libero-85/"]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                job(tag)
        with patch.dict(os.environ, RSI_RESEARCH="0"), self.assertRaises(ValueError):
            job("x0120-libero-85")

    def test_replay_is_separate_from_scores(self):
        tag = "b-libero-85"
        with patch("research_replay.diagnose") as cpu:
            for frames in ([], [1, 2, 3], [False], [0], ["1"]):
                with self.assertRaises(ValueError):
                    replay(self.tmp, self.tmp, dict(tag=tag, frames=frames))
            with self.assertRaises(ValueError):
                replay(self.tmp, self.tmp, dict(tag=tag, frames=[1, 2], probe="result={}"))
            cpu.assert_not_called()
            replay(self.tmp, self.tmp, dict(tag=tag, frames=[4, 5]))
            self.assertTrue(cpu.call_args.kwargs["replay"])
            self.assertEqual(cpu.call_args.args[2]["frames"], [4, 5])
            replay(self.tmp, self.tmp, dict(tag=tag, frames=[5], probe="result={'ok':False}"))
            self.assertIn("CUSTOM=", cpu.call_args.args[2]["program"])
