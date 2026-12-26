"""Only synthetic public data. The real restricted AST reader checks native source."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jsonschema

import actors96 as actors
from core96 import DEFAULT_SOURCE
from link96 import load, save
import roles96 as roles
from test_subtractive import EMPTY, audit, verdict

BASE = dict(EMPTY, core=DEFAULT_SOURCE)
PLAN = DEFAULT_SOURCE.replace("return 8", "return 6 if move and not grip else 8")
EXECUTE = DEFAULT_SOURCE.replace("return 4", "return 2 if grip else 4")
ESTIMATE = DEFAULT_SOURCE.replace(
    "return confidence", "return confidence * 0.8 if sigma_m > size_m else confidence"
)


def assessment():
    return dict(
        audit("narrow"),
        native=dict(
            estimate="unknown",
            plan="default duration observed",
            execute="check contact",
            priority="examine native timing first",
        ),
    )


def review(trial=True):
    return dict(
        verdict(trial),
        native=dict(
            diff="motion timing",
            trigger_evidence="plan calls observed",
            counterexample="long translation",
            transferable=True,
        ),
    )


def proposal(source, operation="narrow", **overlay):
    return dict(
        BASE,
        core=source,
        operation=operation,
        rationale="Reduce repeated holds. Restore on failed contact.",
        **overlay,
    )


class TestCoreRoles(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, STEWARD_EGO_ENGINE="universal_lite", RSI_NATIVE_CORE="1"))
        self.enterContext(patch.object(roles, "base", BASE))

    def evolve(self, reply, parent=BASE, previous=None):
        with patch.object(actors, "_ask", return_value=reply):
            return actors.evolve(
                {}, previous or parent, [], assessment=assessment(), frozen=BASE, round_parent=parent
            )

    def test_opt_in_requires_both_switches(self):
        self.assertTrue(actors.core_enabled())
        for engine, mode in [("bridge", "1"), ("universal_lite", "0"), ("", "1")]:
            with patch.dict(os.environ, STEWARD_EGO_ENGINE=engine, RSI_NATIVE_CORE=mode):
                self.assertFalse(actors.core_enabled())
                actors.validate_lite(EMPTY)
                self.assertNotIn("default_core", actors._lite_context())

    def test_native_proposal_requires_one_edit_only(self):
        for source in (PLAN, EXECUTE, ESTIMATE):
            with self.subTest(source=source):
                self.assertEqual(self.evolve(proposal(source))["core"], source)
                self.assertNotEqual(roles._effective(BASE), roles._effective(dict(BASE, core=source)))
        for reply in [
            proposal(PLAN.replace("return 4", "return 3")),
            proposal(PLAN, guidance="@omit=recent"),
            proposal(PLAN, guidance="rsi_x(x)", helpers="def rsi_x(x):return x"),
            proposal(PLAN, "keep"),
            proposal(PLAN, "rollback"),
            proposal(DEFAULT_SOURCE.replace("return 4", "return (4)")),
        ]:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.evolve(reply)

    def test_invalid_size_selector_and_unsafe_source(self):
        for item in [
            EMPTY,
            dict(BASE, core=""),
            dict(BASE, core="import os\n" + DEFAULT_SOURCE),
            dict(BASE, core=DEFAULT_SOURCE.replace("return confidence", "return confidence + 0.1")),
            dict(BASE, core=DEFAULT_SOURCE.replace("return 4", "return 5")),
            dict(BASE, core=DEFAULT_SOURCE.replace("return 8", "return 8 if move else __import__('os')")),
            dict(BASE, guidance="X" * (4001 - len(DEFAULT_SOURCE))),
            dict(BASE, guidance="LIBERO-85 fixed pose"),
            dict(BASE, guidance="skip_safety"),
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                actors.validate_lite(item)
        actors.validate_lite(dict(BASE, guidance="X" * (4000 - len(DEFAULT_SOURCE))))

    def test_rewrite_can_switch_direction_not_stack_changes(self):
        rejected = dict(BASE, core=PLAN)
        self.assertEqual(self.evolve(proposal(EXECUTE), previous=rejected)["core"], EXECUTE)
        self.assertEqual(
            self.evolve(proposal(DEFAULT_SOURCE, guidance="@omit=review"), previous=rejected)["core"],
            DEFAULT_SOURCE,
        )
        with self.assertRaises(ValueError):
            self.evolve(proposal(PLAN, guidance="@omit=review"), previous=rejected)
        with self.assertRaises(ValueError):
            self.evolve(proposal(PLAN.replace("return 4", "return 3")), previous=rejected)

    def test_preserve_rollback_and_overlay_whitespace(self):
        parent = dict(BASE, core=PLAN, guidance="keep evidence")
        self.assertEqual(self.evolve(proposal(PLAN, "keep", guidance="keep evidence"), parent)["core"], PLAN)
        self.assertEqual(self.evolve(proposal(DEFAULT_SOURCE, "rollback"), parent)["core"], DEFAULT_SOURCE)
        with self.assertRaises(ValueError):
            self.evolve(proposal(PLAN, guidance="keep  evidence\n"), parent)
        with self.assertRaises(ValueError):
            self.evolve(proposal(PLAN, guidance="keep evidence", helpers="# whitespace only"), parent)

    def test_real_propose_and_rewrite_send_both_source_diffs_and_native_audits(self):
        parent = dict(BASE, core=ESTIMATE)
        draft = proposal(ESTIMATE.replace("return 8", "return 6"))
        revised = proposal(ESTIMATE.replace("return 4", "return 2 if grip else 4"))
        replies = iter([assessment(), draft, review(False), assessment(), revised, review()])

        def respond(role, task, inputs, schema, workdir):
            value = next(replies)
            actors._public(inputs)
            jsonschema.validate(value, schema)
            self.assertIn("native_core", task)
            self.assertEqual(inputs["default_core"], DEFAULT_SOURCE)
            return value

        with (
            TemporaryDirectory() as temp,
            patch.object(roles, "STATE", Path(temp)),
            redirect_stdout(StringIO()),
            patch.object(actors, "_ask", side_effect=respond) as calls,
        ):
            save(roles.path(1, "evidence"), {"native_core": {"plan": {"calls": 4, "changed": 0}}})
            self.assertEqual(
                roles.propose(1, parent, [], [("libero", 85)], {("libero", 85): False}), (revised, review())
            )
            self.assertEqual(load(roles.path(1, "rewrite-subtraction")), assessment())
            self.assertEqual(
                [c.args[0] for c in calls.call_args_list], ["evolver-subtraction", "evolver", "verifier"] * 2
            )
            for j, name in [(2, "plan"), (5, "execute")]:
                data = calls.call_args_list[j].args[2]
                self.assertEqual(data["round_parent"], parent)
                self.assertEqual(data["source_delta"]["round_parent"]["functions"], [name])
                self.assertIn("estimate", data["source_delta"]["frozen"]["functions"])
                self.assertIn("return", data["source_delta"]["round_parent"]["diff"])
            self.assertEqual(calls.call_args_list[3].args[2]["parent"]["core"], draft["core"])
            self.assertEqual(calls.call_args_list[3].args[2]["round_parent"], parent)

    def test_untransferable_native_diff_stops_before_trial(self):
        initial = review()
        initial["native"]["transferable"] = False
        catalog = [dict(benchmark="robotwin", index=28, transfer_eligible=True)]
        with patch.object(actors, "_ask", return_value=initial):
            decided = actors.review({}, BASE, proposal(PLAN), catalog, [])
        self.assertEqual(decided["decision"], "revise")
        self.assertEqual(decided["checks"], [])

    def test_native_confidence_calls_and_effects_are_distinct_in_final_review(self):
        final = dict(
            abstraction="general",
            transfer="unseen skills",
            effectiveness="not exposed",
            improvement="test branch",
            verdicts=[dict(outcome="unknown", reason="missing trace")],
        )
        with patch.object(actors, "_ask", return_value=final) as ask:
            self.assertEqual(actors.final(review(), {"candidate_policy": proposal(ESTIMATE)}, []), final)
            self.assertIn("native_core", ask.call_args.args[1])
            self.assertIn("Missing evidence is unknown", ask.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
