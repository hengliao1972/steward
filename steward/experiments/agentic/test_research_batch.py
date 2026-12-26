"""Offline checks for multi-action Evolver requests and per-action recovery."""

import os
import unittest
from unittest.mock import patch

import actors96 as actors
from link96 import load
import research_session as research
import test_research_session as fixtures
from test_research_session import (
    DRAFT,
    INSPECT,
    MODULE,
    PARENT,
    REVISION,
    RUN,
    SUBMIT,
    WRITE,
    action,
    assessment,
    batch,
)

EDIT = action("edit", MODULE, old="[:2]")
READ = action("read", MODULE)
EXPLORE = action("explore", tag="libero-85", text="Check query coverage.")


class TestResearchBatch(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.TestResearchSession()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()

    def lab(self):
        return research.Lab(1, 0, self.fx.parent, self.fx.parent, self.fx.base, {}, [], [])

    def develop(self, lab):
        return lab.develop(None, None, [], assessment=assessment()[1])

    def test_default_budgets_and_full_mixed_batch(self):
        for name in ("RSI_RESEARCH_INSPECT", "RSI_RESEARCH_TURNS"):
            os.environ.pop(name, None)
        paths = sorted(
            p
            for p in research.EDITABLE
            if p.startswith("src/steward/ego/") and p.count("/") == 3 and p.endswith(".py") and p != MODULE
        )[:16]
        for path in paths:
            (self.fx.source / path).write_bytes(f"# {path}\n".encode())
        # Project the augmented source manifest into both policy payloads.
        self.fx.base["robot"] = research.encode({})
        self.fx.parent["robot"] = research.encode({MODULE: PARENT})
        actions = [
            *(action("read", p) for p in paths),
            READ,
            WRITE,
            EDIT,
            action("edit", MODULE, "return list(dict.fromkeys(words))", old="return words"),
            RUN,
            dict(RUN, old="parent"),
            action("diff"),
            SUBMIT,
        ]
        lab = self.lab()
        with patch.object(actors, "_ask", side_effect=[INSPECT[1], batch(*actions)[1]]) as ask:
            lab.investigate()
            candidate = self.develop(lab)
        self.assertEqual([c.args[2]["turns_left"] for c in ask.call_args_list], [48, 112])
        self.assertEqual(ask.call_args.args[3]["properties"]["actions"]["maxItems"], 24)
        rows = [r for r in load(lab.journal) if r["phase"] == "develop"]
        self.assertEqual([r["key"] for r in rows], [f"develop-0-{i}" for i in range(24)])
        self.assertFalse([r for r in rows if r.get("error")])
        self.assertEqual(rows[16]["result"], PARENT)
        self.assertIn("+    return list(dict.fromkeys(words))", rows[-2]["result"])
        self.assertEqual(self.fx.diagnostics, [{MODULE: REVISION}, {MODULE: PARENT}])
        self.assertEqual(research.decode(candidate["robot"]), {MODULE: REVISION})
        self.assertEqual([t["revision"] for t in candidate["research"]["tests"]], ["current"])

    def test_invalid_saved_batches_cannot_partially_execute(self):
        lab = self.lab()
        for size in (0, 25):
            with self.subTest(size=size), self.assertRaises(ValueError):
                lab.execute_batch("develop", 0, batch(*([WRITE] * size))[1], "submit")
        self.assertEqual(lab.log, [])
        self.assertEqual(lab.ws.list("scratch"), [])

    def test_resume_after_former_investigation_and_development_limits(self):
        self.fx.replies = [batch(READ)] * 6 + [batch(action("ready"))]
        self.fx.replies += [batch(EDIT, WRITE, RUN)] + [batch(action("diff"))] * 13 + [batch(SUBMIT)]
        os.environ.update(RSI_RESEARCH_INSPECT="6", RSI_RESEARCH_TURNS="14")
        with self.assertRaisesRegex(RuntimeError, "RSI_RESEARCH_INSPECT"):
            self.lab().investigate()
        os.environ.pop("RSI_RESEARCH_INSPECT")
        lab = self.lab()
        lab.investigate()
        self.assertEqual(self.fx.prompts[-1][1]["turns_left"], 42)
        with self.assertRaisesRegex(RuntimeError, "RSI_RESEARCH_TURNS"):
            self.develop(lab)
        os.environ.pop("RSI_RESEARCH_TURNS")
        lab = self.lab()
        lab.investigate()
        candidate = self.develop(lab)
        self.assertEqual(self.fx.prompts[-1][1]["turns_left"], 98)
        self.assertEqual(len(self.fx.prompts), 7 + 15)
        self.assertEqual(self.fx.diagnostics, [{MODULE: DRAFT}])
        self.assertEqual(research.decode(candidate["robot"]), {MODULE: DRAFT})
        self.assertFalse(self.fx.replies)

    def test_latest_large_batch_preserves_a_slice_of_each_result(self):
        lab = self.lab()
        lab.log = [
            dict(
                key=f"investigate-{i // 24}-{i % 24}",
                phase="investigate",
                turn=i // 24,
                finding="",
                op="read",
                path=MODULE,
                result=f"{i} " + "x" * (11000 if i < 72 else 925),
            )
            for i in range(96)
        ]
        context = lab.context()
        self.assertEqual(len(context), 72)
        for i, row in enumerate(context[-24:], start=72):
            self.assertTrue(row["result"].startswith(f"{i} "))
        self.assertLess(sum(len(r["result"]) for r in context), 46000)
        for row in lab.log[-24:]:
            row["result"] += "y" * 10000
        context = lab.context()
        self.assertTrue(all("recall" in r["result"] and len(r["result"]) > 1000 for r in context[-24:]))
        self.assertLess(sum(len(r["result"]) for r in context), 46000)
        self.assertEqual(lab.act(action("recall", "investigate-0-0"), {}), lab.log[0]["result"])

    def test_inline_program_and_recall_do_not_repeat_diagnostic(self):
        self.fx.replies = [
            batch(EDIT, dict(RUN, text=WRITE["text"])),
            batch(action("recall", "develop-0-1"), SUBMIT),
        ]
        lab = self.lab()
        candidate = self.develop(lab)
        run, recall = lab.log[1:3]
        self.assertEqual(run["result"], recall["result"])
        self.assertEqual(run["image"], recall["image"])
        self.assertEqual(len(candidate["research"]["tests"]), 1)
        self.assertEqual(self.fx.diagnostics, [{MODULE: DRAFT}])

    def check_failed_batch(self, failure, *, interrupt=False):
        # An earlier successful measurement for the same digest must not mask failure.
        self.fx.replies = [
            batch(WRITE, EDIT, RUN),
            batch(failure, READ, EXPLORE, SUBMIT),
            batch(RUN, SUBMIT),
        ]
        lab = self.lab()
        if interrupt:
            with patch.object(lab, "act", side_effect=self.interrupt_before(lab, "read")):
                with self.assertRaises(KeyboardInterrupt):
                    self.develop(lab)
            self.assertEqual(load(lab.journal)[-1]["key"], "develop-1-0")
            lab = self.lab()
        with patch.object(lab, "probe", side_effect=AssertionError("Unexpected Explorer call")):
            candidate = self.develop(lab)
        self.assertFalse(self.fx.replies)
        rows = {r["key"]: r for r in load(lab.journal)}
        self.assertEqual(rows["develop-1-1"]["result"], DRAFT)
        for key in ("develop-1-2", "develop-1-3"):
            self.assertTrue(rows[key]["error"])
            self.assertTrue(rows[key]["blocked"])
        self.assertEqual(lab.probes_used(), 0)
        self.assertEqual(rows["develop-2-1"]["result"], "submitted")
        self.assertEqual(research.decode(candidate["robot"]), {MODULE: DRAFT})
        return rows["develop-1-0"]

    def test_failed_edit_blocks_exploration_and_submission_until_next_request(self):
        failed = self.check_failed_batch(dict(EDIT, old="not in the source"))
        self.assertTrue(failed["error"])

    def test_failed_edit_skips_dependent_writes_and_runs_but_preserves_diff(self):
        lab = self.lab()
        lab.assessment = assessment()[1]
        actions = batch(EDIT, EDIT, WRITE, RUN, dict(RUN, op="replay"), action("diff"))[1]
        with patch.object(research, "call", side_effect=AssertionError("Unexpected worker call")):
            self.assertFalse(lab.execute_batch("develop", 0, actions, "submit"))
        self.assertTrue(lab.log[1]["error"])
        self.assertTrue(all(row.get("blocked") for row in lab.log[2:5]))
        self.assertEqual(lab.ws.list("scratch"), [])
        self.assertIn("+    return words", lab.log[5]["result"])

    def test_failed_diagnostic_blocks_dependent_actions_even_after_restart(self):
        self.fx.outcomes = [{}, dict(ok=False, exit_code=1, stdout="failed control")]
        failed = self.check_failed_batch(RUN, interrupt=True)
        self.assertFalse(failed["measurement"]["ok"])
        self.assertEqual(self.fx.diagnostics, [{MODULE: DRAFT}] * 3)

    @staticmethod
    def interrupt_before(lab, op):
        act = lab.act

        def interrupted(a, row):
            if a["op"] == op:
                raise KeyboardInterrupt
            return act(a, row)

        return interrupted

    def test_restart_reuses_saved_batch_and_skips_checkpointed_edits_and_runs(self):
        self.fx.replies = [batch(WRITE, EDIT, RUN, action("diff"), SUBMIT)]
        lab = self.lab()
        with patch.object(lab, "act", side_effect=self.interrupt_before(lab, "diff")):
            with self.assertRaises(KeyboardInterrupt):
                self.develop(lab)
        prefix = load(lab.journal)
        self.assertEqual([r["op"] for r in prefix], ["write", "edit", "run"])
        lab = self.lab()
        with patch.object(lab, "act", wraps=lab.act) as act:
            self.develop(lab)
        self.assertEqual([c.args[0]["op"] for c in act.call_args_list], ["diff", "submit"])
        self.assertEqual(load(lab.journal)[:3], prefix)
        self.assertEqual(len(self.fx.prompts), 1)
        self.assertEqual(self.fx.diagnostics, [{MODULE: DRAFT}])
