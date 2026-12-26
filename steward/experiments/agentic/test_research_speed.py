"""Offline coverage for model dispatch and cross-revision evidence isolation."""

import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import actors96
import research_session as research
import test_research_session as fixtures
import test_research_evidence as evidence
from link96 import load, save
from research_workspace import _META
from test_research_session import INSPECT, MODULE, DRAFT, WRITE, RUN, SUBMIT, assessment, action, batch


class ModelRouting(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RSI_EVOLVER_MODEL="design",
                                     RSI_EVOLVER_FAST_MODEL="quick", RSI_CODEX_MODEL="review"))
        self.request = self.enterContext(patch.object(actors96, "_request", return_value=INSPECT[1]))

    def ask(self, role="evolver-research", images=(), **changes):
        data = dict(phase="investigate", notebook=[], turns_left=48)
        data.update(changes)
        return actors96._ask(role, "task", data, research._BATCH, None, images=images)

    def test_first_survey_has_only_read_actions(self):
        self.ask()
        args = self.request.call_args.args
        self.assertEqual(args[5], "quick")
        ops = args[3]["properties"]["actions"]["items"]["properties"]["op"]["enum"]
        self.assertIn("read", ops)
        self.assertFalse(set(ops) & {"run", "replay", "policy", "edit", "write", "submit", "explore"})
        self.assertIn("write", research._ACTION["properties"]["op"]["enum"])

    def test_design_reviewer_and_followups_keep_their_models(self):
        self.ask(phase="develop")
        self.ask(images=(Path("diagram"),))
        self.ask(notebook=[{"op": "run"}])
        self.ask(turns_left=1)
        self.ask("evolver-subtraction")
        self.ask("evolver-direction")
        self.ask("verifier")
        os.environ["RSI_EVOLVER_FAST_MODEL"] = ""
        self.ask()
        self.assertEqual([c.args[5] for c in self.request.call_args_list],
                         ["design"] * 6 + ["review", "design"])

    def test_failed_survey_retries_once_with_full_schema(self):
        self.request.side_effect = [RuntimeError("unavailable"), INSPECT[1]]
        self.assertEqual(self.ask(), INSPECT[1])
        self.assertEqual([c.args[5] for c in self.request.call_args_list], ["quick", "design"])
        self.assertIs(self.request.call_args.args[3], research._BATCH)

    def test_private_inputs_never_reach_either_model(self):
        with self.assertRaises(ValueError):
            self.ask(evidence={"h-r01-libero-85": {}})
        self.request.assert_not_called()


class Inheritance(TestCase):
    def setUp(self):
        self.fx = fixtures.TestResearchSession()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.fx.replies = [INSPECT, batch(action("write", MODULE, DRAFT), WRITE, RUN, SUBMIT)]
        self.lab = research.Lab(1, 0, self.fx.parent, self.fx.parent, self.fx.base, {}, [], [])
        self.lab.investigate()
        self.candidate = self.lab.develop(None, None, [], assessment=assessment()[1])
        self.previous = {k: self.candidate[k] for k in self.fx.base}

    def resume(self, decision="revise", evidence=None):
        return research.Lab(1, 1, self.previous, self.fx.parent, self.fx.base,
                            evidence or {}, [], [dict(verifier=dict(decision=decision))])

    def test_archive_revalidated_and_old_tests_never_approve_a_revision(self):
        fixture = evidence.ResearchEvidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        research.materialize(self.lab.ws.root, fixture.tag, fixture.collect())
        self.lab.log.insert(0, dict(op="fetch", phase="investigate", tag=fixture.tag))
        save(self.lab.journal, self.lab.log)
        revised = self.resume()
        self.assertEqual(revised.inherited["public_archives"][0]["tag"], fixture.tag)
        self.assertIn(f"evidence/{fixture.tag}/frames/1/f0.npz", revised.ws.list("evidence"))
        self.assertIn(f"evidence/{fixture.tag}/tool_clocks.json", revised.ws.list("evidence"))
        self.assertIn(MODULE, revised.inherited["inspected"])
        self.assertEqual(revised.inherited["previous_checks"][0]["output"], "control result")
        self.assertEqual(revised.log, [])
        self.assertFalse(revised.ws.list("scratch"))
        recall = action("recall", "previous/investigate-0-0")
        self.assertIn(fixtures.PARENT, revised.act(recall, {}))
        with self.assertRaisesRegex(ValueError, "Unknown previous"):
            revised.act(action("recall", "previous/../../log.json"), {})
        with self.assertRaisesRegex(ValueError, "offline diagnostic"):
            revised.check(revised.files())
        self.fx.replies = [INSPECT]
        revised.investigate()
        self.assertEqual(self.fx.prompts[-1][1]["previous_investigation"], revised.inherited)
        self.assertEqual(self.resume().inherited, revised.inherited)
        self.assertEqual(len(self.fx.diagnostics), 1)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.resume(evidence={"new": True})

    def test_rejected_revision_has_no_notes(self):
        self.assertEqual(self.resume("reject").inherited, {})

    def test_incompatible_previous_round_inputs_are_not_reused(self):
        self.assertEqual(self.resume(evidence={"new": True}).inherited, {})

    def test_changed_source_tree_never_inherits_notes(self):
        marker = self.lab.ws.root / _META
        save(marker, dict(load(marker), source="older"))
        self.assertEqual(self.resume().inherited, {})

    def test_changed_diagnostic_script_is_rejected(self):
        rows = load(self.lab.journal)
        next(row for row in rows if row["op"] == "run")["measurement"]["program"] = "print(0)"
        save(self.lab.journal, rows)
        with self.assertRaisesRegex(ValueError, "program digest mismatch"):
            self.resume()

    def test_wrong_policy_never_reuses_diagnostic(self):
        rows = load(self.lab.journal)
        next(row for row in rows if row["op"] == "run")["policy"] = "obsolete"
        save(self.lab.journal, rows)
        self.assertFalse(self.resume().inherited["previous_checks"])

    def test_changed_observation_is_not_replayed(self):
        revised = self.resume()
        save(revised.root / "previous-observations.json", {})
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            revised.act(action("recall", "previous/investigate-0-0"), {})

    def test_tampered_public_archive_is_rejected(self):
        fixture = evidence.ResearchEvidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        dest = research.materialize(self.lab.ws.root, fixture.tag, fixture.collect())
        (dest / "actions.json").write_text("changed")
        self.lab.log.insert(0, dict(op="fetch", phase="investigate", tag=fixture.tag))
        save(self.lab.journal, self.lab.log)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.resume()

    def test_legacy_fetch_recovers_tag_from_saved_action(self):
        fixture = evidence.ResearchEvidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        research.materialize(self.lab.ws.root, fixture.tag, fixture.collect())
        self.lab.log.insert(0, dict(key="investigate-8-0", op="fetch", phase="investigate"))
        save(self.lab.journal, self.lab.log)
        save(self.lab.root / "investigate-08.json", batch(action("fetch", tag=fixture.tag))[1])
        self.assertEqual(self.resume().inherited["public_archives"][0]["tag"], fixture.tag)

    def test_latest_batch_does_not_allocate_negative_space_to_older_results(self):
        self.lab.log = [dict(key=f"investigate-{turn}-{i}", phase="investigate", turn=turn,
                             op="read", path=MODULE, finding="", result="a" * 12000)
                        for turn in range(3) for i in range(24)]
        ctx = self.lab.context()
        self.assertLessEqual(sum(x["result"].count("a") for x in ctx), 44000 + len(ctx))
        self.assertTrue(all(x["result"].startswith("a") for x in ctx[-24:]))
