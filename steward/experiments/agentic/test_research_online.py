"""Exercise the online experiment gate without issuing commands or calling models."""

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from link96 import load
import research_session as research
import roles96 as roles
import test_research_session as fx
from test_research_session import DRAFT, REVISION, MODULE, RUN, WRITE, INSPECT, SUBMIT
from test_research_session import action, assessment, batch, review


def patch_draft(code):
    return [INSPECT, assessment(), batch(action("write", MODULE, code), WRITE, RUN, SUBMIT)]


def choose(decision):
    return "evolver-direction", dict(
        decision=decision,
        evidence="The trigger was unobserved.",
        reason="Missing transcript cannot resolve impact.",
        next_question="Measure query changes on distinct prompts and duplicate controls.",
    )


KEEP = [INSPECT, assessment(), batch(action("submit", "keep", "Preserve the current behavior."))]


class OnlineResearch(unittest.TestCase):
    def setUp(self):
        self.lab = fx.TestResearchSession()
        self.addCleanup(self.lab.doCleanups)
        self.lab.setUp()
        self.enterContext(patch.dict(os.environ, RSI_RESEARCH_PROBES="2"))

    def test_explicit_conditional_exit_after_two_unchanged_rewrites_is_resumable(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"), *KEEP,
        ]
        candidate, audit = self.lab.propose()
        self.assertEqual(candidate["robot"], self.lab.parent["robot"])
        self.assertEqual(audit["decision"], "keep")
        self.assertEqual(audit["checks"], [])
        self.assertEqual(audit["evolver_direction"]["if_unchanged"], "next_round")
        self.assertEqual(audit["evolver_direction"], load(roles.path(1, "rewrite-direction")))
        self.assertIn("Measure query changes", self.lab.prompts[-3][1]["feedback"])
        self.assertFalse(roles.path(1, "rewrite-03-proposal").exists())
        self.assertEqual((candidate, audit), self.lab.propose())
        self.assertFalse(self.lab.replies)

    def test_changed_submission_resets_conditional_exit_and_requires_review(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"),
            *patch_draft(REVISION), review(False), *KEEP, choose("next_round"),
        ]
        _, audit = self.lab.propose()
        self.assertEqual(audit["decision"], "keep")
        self.assertEqual(audit["evolver_direction"]["decision"], "next_round")
        self.assertEqual([r for r, *_ in self.lab.prompts].count("verifier"), 2)
        self.assertFalse(self.lab.replies)

    def test_actual_revision_can_reach_trial_without_any_preexisting_live_gain(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"),
            *patch_draft(REVISION), review(),
        ]
        candidate, audit = self.lab.propose()
        self.assertEqual(audit["decision"], "trial")
        self.assertIn("transfer", [x["kind"] for x in audit["checks"]])
        self.assertEqual([t["kind"] for t in candidate["research"]["tests"]], ["diagnostic"])
        self.assertFalse(self.lab.replies)

    def test_unchanged_policy_probe_requires_diagnostic_and_verifier(self):
        lab = research.Lab(1, 0, self.lab.parent, self.lab.parent, self.lab.base, {},
                           [dict(benchmark="libero", index=85)], [])
        probe = action("explore", text="Compare duplicated and unique prompts.", tag="libero-85")
        collect = Mock()
        with patch.dict(sys.modules, experiment96=SimpleNamespace(collect=collect)):
            with self.assertRaisesRegex(ValueError, "offline diagnostic"):
                lab.probe(probe, {})
            lab.log = [dict(op="run", policy=research.policysha(lab.files()),
                            measurement=dict(kind="diagnostic", ok=True))]
            self.lab.replies = [("verifier", dict(allow=False, reason="Insufficient control."))]
            self.assertFalse(lab.probe(probe, {})["allow"])
            collect.assert_not_called()
