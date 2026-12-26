"""Offline Lite proposals with public fixtures. No CLI, worker or robot is launched."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import actors96 as actors
import baseline96 as baseline
from link96 import load, save
from lite_policy import OPTIONAL
import roles96 as roles

EMPTY = dict(guidance="", helpers="", guards="")


def audit(choice="remove", feasible=True):
    return dict(
        decision_point="latest observation after contact",
        evidence="same frame repeated",
        subtraction=dict(
            target="review" if feasible else "none",
            feasible=feasible,
            change_or_reason="remove redundant instruction" if feasible else "no repeated actions",
            replacement_evidence="fresh depth",
        ),
        alternative=dict(keep_or_add="keep guidance", risk="extra actions"),
        protection=dict(
            trigger="uncertain contact", counterexample="occluded fingers", restore="restore review"
        ),
        abstraction="measured motion",
        transfer="other grippers",
        effectiveness=dict(prediction="more independent successes", falsifier="no gain"),
        recommendation=choice,
    )


def proposal(operation, guidance="", **changes):
    return dict(EMPTY, operation=operation, rationale="test or restore on loss", guidance=guidance, **changes)


def verdict(trial=False):
    checks = []
    if trial:
        checks.append(
            dict(
                kind="transfer",
                benchmark="robotwin",
                index=28,
                risk="loss",
                trigger="repeated view",
                expectation="success",
                failure="drop",
                inconclusive="hidden",
            )
        )
    return dict(
        decision="trial" if trial else "revise",
        abstraction=dict(invariant="relative pose", dependencies="depth", task_independent=True),
        transfer=dict(mechanism="motion", trigger="confidence", abstain="occlusion", plausible=True),
        effectiveness=dict(prediction="gain", falsifier="no gain"),
        coaching=dict(remove="redundancy", replace_with="depth", verify="contact"),
        feedback="narrow trigger",
        checks=checks,
    )


class Subtractive(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, STEWARD_EGO_ENGINE="universal_lite"))
        os.environ.pop("RSI_BASELINE", None)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(roles, "STATE", self.root))
        self.enterContext(patch.object(roles, "base", EMPTY))
        self.enterContext(redirect_stdout(StringIO()))
        save(roles.path(1, "evidence"), {"cause": "repeated views"})

    def propose(self, parent=EMPTY):
        return roles.propose(1, parent, [], [("libero", 85)], {("libero", 85): False})

    def test_audit_precedes_each_proposal_including_coached_rewrite(self):
        first = proposal("remove", "@omit=review")
        revision = proposal("narrow", "@omit=review\n仅在证据冲突时额外复查。")
        outputs = [audit(), first, verdict(), audit("narrow"), revision, verdict(True)]
        with patch.object(actors, "_ask", side_effect=outputs) as ask:
            self.assertEqual(self.propose(), (revision, outputs[-1]))
            self.assertEqual(self.propose(), (revision, outputs[-1]))  # resume from saved phases
        self.assertEqual(
            [c.args[0] for c in ask.call_args_list], ["evolver-subtraction", "evolver", "verifier"] * 2
        )
        for offset, prefix in [(0, ""), (3, "rewrite-")]:
            assessment = load(roles.path(1, prefix + "subtraction"))
            self.assertEqual(assessment, outputs[offset])
            audit_request, proposal_request, reviewer = [
                c.args for c in ask.call_args_list[offset : offset + 3]
            ]
            self.assertEqual(audit_request[2]["optional_guidance"], OPTIONAL)
            self.assertEqual(proposal_request[2]["assessment"], assessment)
            self.assertEqual(reviewer[2]["history"][-1]["subtraction"], assessment)
            self.assertEqual(reviewer[2]["parent"], EMPTY)
            self.assertEqual(reviewer[2]["history"][-1]["edit_parent"], audit_request[2]["parent"])
            self.assertIn("ego_locate", proposal_request[1])
            self.assertIn("ego_base_delta", proposal_request[1])
        revised = ask.call_args_list[3].args[2]
        self.assertEqual(revised["history"][-1]["verifier"], outputs[2])
        self.assertEqual(revised["parent"]["guidance"], first["guidance"])
        self.assertEqual(revised["round_parent"], EMPTY)

    def test_keep_and_rollback_skip_verifier_and_trials_by_content(self):
        cases = [
            ("keep", EMPTY, audit("keep", False), proposal("keep")),
            ("keep", dict(EMPTY, guidance="@omit=review"), audit(), proposal("remove", "@omit=review\n")),
            ("rollback", dict(EMPTY, guidance="extra"), audit("rollback"), proposal("rollback")),
            ("rollback", dict(EMPTY, guidance="@omit=inspect"), audit(), proposal("remove")),
        ]
        for i, (decision, parent, assessment, candidate) in enumerate(cases):
            with self.subTest(decision=decision), patch.object(roles, "STATE", self.root / str(i)):
                save(roles.path(1, "evidence"), {})
                with patch.object(actors, "_ask", side_effect=[assessment, candidate]) as ask:
                    actual, result = self.propose(parent)
                self.assertEqual(
                    baseline.policysha(actual), baseline.policysha(parent if decision == "keep" else EMPTY)
                )
                self.assertEqual(ask.call_count, 2)
                self.assertEqual(result["source"], "controller")
                self.assertEqual(result["decision"], decision)
                self.assertEqual(result["checks"], [])

    def test_empty_against_nonempty_frozen_policy_requires_a_real_trial(self):
        frozen = dict(EMPTY, guidance="extra review")
        with patch.object(roles, "base", frozen), patch.object(
            actors, "_ask", side_effect=[audit(), proposal("remove"), verdict(True)]
        ):
            candidate, reviewed = self.propose(frozen)
        self.assertEqual(baseline.policysha(candidate), baseline.policysha(EMPTY))
        self.assertEqual(reviewed["decision"], "trial")

    def test_add_when_no_removal_is_supported(self):
        candidate = proposal("add", "测量 rsi_gap(x,y)", helpers="def rsi_gap(x,y): return abs(x-y)")
        with patch.object(actors, "_ask", side_effect=[audit("add", False), candidate, verdict(True)]):
            self.assertEqual(self.propose(), (candidate, verdict(True)))

    def test_reject_unjustified_subtraction_and_fictitious_restores(self):
        for invalid in (
            audit("remove", False),
            dict(audit(), protection=dict(trigger=" ", counterexample="x", restore="x")),
        ):
            with patch.object(actors, "_ask", return_value=invalid), self.assertRaises(ValueError):
                actors.subtraction({}, EMPTY, EMPTY, EMPTY, [])
        for op in ("keep", "rollback", "narrow"):
            with patch.object(actors, "_ask", return_value=proposal(op, "extra")), self.assertRaises(
                ValueError
            ):
                actors.evolve(
                    {}, EMPTY, [], assessment=audit("keep", False), frozen=EMPTY, round_parent=EMPTY
                )
        with self.assertRaises(ValueError):
            actors.evolve({}, EMPTY, [])

    def test_validate_options_and_deleted_or_mismatched_calls(self):
        source = "def rsi_measure(x, y): return abs(x-y)"
        actors.validate_lite(
            dict(EMPTY, guidance="@omit=inspect,review\n测量rsi_measure(x, y)", helpers=source)
        )
        for text, helper in [
            ("@omit=motion", ""),
            ("@omit=review,review", ""),
            ("first\n@omit=inspect", ""),
            ("rsi_measure(x,y)", ""),
            ("rsi_measure(x,z)", source),
            ("", source),
            ("@omit=review", source),
            ("   ", ""),
            ("ok", "import os"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                actors.validate_lite(dict(EMPTY, guidance=text, helpers=helper))

    def test_lite_shared_empty_restores_defaults_but_old_engine_rejects_it(self):
        record = dict(version="r01", stage="shared", policy=EMPTY, sha256=baseline.policysha(EMPTY))
        f = self.root / "approved.json"
        save(f, record)
        os.environ["RSI_BASELINE"] = str(f)
        self.assertEqual(baseline.load_baseline(), EMPTY)
        del os.environ["STEWARD_EGO_ENGINE"]
        with self.assertRaises(ValueError):
            baseline.load_baseline()


if __name__ == "__main__":
    unittest.main()
