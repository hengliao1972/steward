"""Offline integration of roles96.propose with the real research journal and policy checks."""

from __future__ import annotations

import hashlib
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import actors96 as actors
import baseline96
import promotion96
import research_policy as policy
import research_session as research
from research_workspace import patch_sha256
from link96 import load, save
import roles96 as roles
from test_subtractive import audit, verdict

MODULE = "src/steward/ego/segmenter.py"
FROZEN = "def prompts(words):\n    return words[:1]\n"
PARENT = FROZEN.replace("[:1]", "[:2]")
DRAFT = FROZEN.replace("[:1]", "")
REVISION = DRAFT.replace("return words", "return list(dict.fromkeys(words))")
SCRIPT = "scratch/check.py"
PROGRAM = "from steward.ego.segmenter import prompts\nprint(prompts(['a', 'b', 'c', 'b']))\n"
TAG = "b-libero-85"
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB" "AScY42YAAAAASUVORK5CYII="


def action(op, path="", text="", **fields):
    return dict(dict(op=op, path=path, text=text, old="", start=0, limit=0, tag="", frames=[]), **fields)


def batch(*actions):
    return "evolver-research", dict(finding="Test coverage and duplicated queries.", actions=list(actions))


def assessment():
    return "evolver-subtraction", dict(
        audit("simplify"),
        native=dict(
            estimate="Prompt cap discards evidence.",
            plan="No change.",
            execute="No change.",
            priority="Remove the prompt cap before adding another filter.",
        ),
    )


def review(trial=True):
    result = dict(
        verdict(trial),
        native=dict(
            diff="prompt cap",
            trigger_evidence="missing third prompt",
            counterexample="duplicate words",
            transferable=True,
        ),
    )
    result["feedback"] = "Check duplicate words."
    return "verifier", result


INSPECT = batch(action("read", MODULE), action("ready"))
WRITE = action("write", SCRIPT, PROGRAM)
RUN = action("run", SCRIPT, tag=TAG, frames=[1])
SUBMIT = action("submit", "simplify", "Remove truncation. Check unique query coverage and restore on loss.")


class TestResearchSession(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.state = self.tmp / "steward", self.tmp / "state"
        (self.source / MODULE).parent.mkdir(parents=True)
        (self.source / MODULE).write_bytes(FROZEN.encode())
        self.enterContext(
            patch.dict(
                os.environ,
                STEWARD_EGO_ENGINE="universal_lite",
                RSI_RESEARCH="1",
                RSI_NATIVE_CORE="1",
                RSI_LITE_BIDIRECTIONAL="1",
                STEWARD_LITE_LEGACY_SKILLS="0",
                RSI_RESEARCH_PROBES="0",
                RSI_RESEARCH_INSPECT="4",
                RSI_RESEARCH_TURNS="6",
            )
        )
        os.environ.pop("RSI_BASELINE", None)
        # Use the installed core interpreter. Project only the synthetic robot source.
        for owner in (research, policy):
            self.enterContext(patch.object(owner, "source", return_value=self.source))
        self.base = baseline96.load_baseline()
        self.parent = dict(self.base, robot=policy.encode({MODULE: PARENT}))
        self.enterContext(patch.object(roles, "base", self.base))
        for owner in (research, roles):
            self.enterContext(patch.object(owner, "STATE", self.state))
        public = [
            dict(benchmark="libero", index=85, body="arm", instruction="inspect originals"),
            dict(benchmark="robotwin", index=28, body="dual", instruction="inspect transfer"),
        ]
        self.enterContext(patch.object(roles, "public", public))
        self.enterContext(patch.object(promotion96, "skill", side_effect=lambda r: r["instruction"]))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(roles.time, "sleep"))
        save(roles.path(1, "evidence"), dict(reason="missing third prompt", tag=TAG))
        self.replies, self.prompts, self.diagnostics = [], [], []
        self.outcomes = []
        self.enterContext(patch.object(actors, "_ask", side_effect=self.ask))
        self.enterContext(patch.object(research, "call", side_effect=self.rpc))

    def ask(self, role, task, inputs, schema, workdir, *, images=()):
        self.assertTrue(self.replies, f"Unexpected role invocation: {role}")
        wanted, response = self.replies.pop(0)
        self.assertEqual(role, wanted)
        data = policy.compact(inputs)
        actors._public(data)
        self.prompts.append((role, data, [p.read_bytes() for p in images]))
        if isinstance(response, Exception):
            raise response
        self.assertEqual(set(response), set(schema["required"]))
        if role == "evolver-research":
            self.assertTrue(1 <= len(response["actions"]) <= schema["properties"]["actions"]["maxItems"])
            for item in response["actions"]:
                self.assertEqual(set(item), set(research._ACTION["required"]))
        return response

    def rpc(self, host, operation, **request):
        self.assertEqual((host, operation), ("kitchen", "diagnose"))
        self.assertEqual((request["tag"], request["frames"], request["program"]), (TAG, [1], PROGRAM))
        changes = request["robot"]
        self.diagnostics.append(changes)
        result = dict(
            ok=True,
            exit_code=0,
            program_sha256=hashlib.sha256(PROGRAM.encode()).hexdigest(),
            robot_sha256=patch_sha256(changes),
            stdout="control result",
            png=PNG,
        )
        if self.outcomes:
            result.update(self.outcomes.pop(0))
        return result

    def propose(self):
        return roles.propose(1, self.parent, [], [("libero", 85)], {("libero", 85): False})

    def directory(self, attempt="draft"):
        return self.state / "research" / ("r01-" + attempt)

    def test_real_rewrite_reaudits_source_remeasures_and_resumes(self):
        self.replies = [
            batch(
                action("ready"),
                action("edit", MODULE, "", old="[:2]"),
                action("fetch", tag="h-r01-libero-85"),
                action("search", text="words[:2]"),
                action("read", MODULE),
                action("ready"),
            ),
            assessment(),
            batch(action("edit", MODULE, "", old="[:2]"), WRITE, action("diff"), RUN),
            batch(SUBMIT),
            review(False),
            INSPECT,
            assessment(),
            batch(
                action("edit", MODULE, "return list(dict.fromkeys(words))", old="return words"),
                WRITE,
                action("diff"),
                RUN,
            ),
            batch(SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked, review()[1])
        self.assertEqual(candidate["research"]["sha256"], baseline96.policysha(candidate))
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: REVISION})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}, {MODULE: REVISION}])
        self.assertFalse(self.replies)
        self.assertEqual((self.source / MODULE).read_bytes(), FROZEN.encode())
        self.assertEqual(
            [entry[0] for entry in self.prompts],
            ["evolver-research", "evolver-subtraction", "evolver-research", "evolver-research", "verifier"]
            * 2,
        )
        journal = load(self.directory() / "log.json")
        self.assertTrue(all(row.get("error") for row in journal[:3]))
        self.assertIn("words[:2]", journal[4]["result"])
        self.assertIn("Check duplicate words.", self.prompts[5][1]["feedback"])
        inherited = self.prompts[5][1]["previous_investigation"]
        self.assertEqual(inherited["previous_checks"][0]["output"], "control result")
        self.assertEqual(self.prompts[6][1]["history"][-1]["previous_investigation"], inherited)
        self.assertNotIn("previous_investigation", str(self.prompts[9][1]))
        for offset, attempt, ancestor, revised in [
            (0, "draft", PARENT, DRAFT),
            (5, "rewrite", DRAFT, REVISION),
        ]:
            previous = self.prompts[offset + 1][1]["history"][-1]["investigation"]
            self.assertIn(ancestor.strip(), next(row["result"] for row in previous if row["op"] == "read"))
            self.assertEqual(self.prompts[offset + 2][1]["assessment"], assessment()[1])
            self.assertEqual(len(self.prompts[offset + 3][2]), 1)
            data = self.prompts[offset + 4][1]
            self.assertIn("-    return words[:2]", data["robot_diff"]["round_parent"])
            self.assertIn("-    return words[:1]", data["robot_diff"]["frozen"])
            self.assertIn("+" + revised.splitlines()[-1], data["robot_diff"]["round_parent"])
            tests = data["candidate"]["research"]["tests"]
            self.assertEqual([t["robot_sha256"] for t in tests], [patch_sha256({MODULE: revised})])
            self.assertEqual(tests[0]["program"], PROGRAM)
            self.assertEqual(
                (self.directory(attempt) / "change.diff").read_text(), data["robot_diff"]["round_parent"]
            )
        files = {
            p: p.read_bytes() for p in self.state.rglob("*") if p.is_file() and p.name != "progress.json"
        }
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertEqual(len(self.prompts), 10)
        self.assertEqual(len(self.diagnostics), 2)
        self.assertEqual(files, {p: p.read_bytes() for p in files})

    def test_submission_requires_successful_diagnostic_on_identical_source(self):
        self.outcomes = [
            {},
            {"robot_sha256": "different"},
            {"program_sha256": "different"},
            {"ok": False, "exit_code": 1},
            {},
        ]
        self.replies = [
            INSPECT,
            assessment(),
            batch(
                WRITE, action("write", MODULE, DRAFT), SUBMIT, RUN, action("write", MODULE, REVISION), SUBMIT
            ),
            batch(RUN, SUBMIT, RUN, SUBMIT, RUN, SUBMIT),
            batch(RUN, SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        journal = load(self.directory() / "log.json")
        submits = [r for r in journal if r["op"] == "submit"]
        self.assertEqual([bool(r.get("error")) for r in submits], [True] * 5 + [False])
        self.assertTrue(all("diagnostic" in r["result"] for r in submits[:-1]))
        self.assertEqual(sum("different code" in r["result"] for r in journal), 2)
        self.assertEqual(len(self.diagnostics), 5)
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: REVISION})
        self.assertTrue(candidate["research"]["tests"][-1]["ok"])

    def test_public_probe_review_precedes_collection_and_cannot_replace_a_diagnostic(self):
        events = []

        def collect(n, revisions, cases, label):
            self.assertEqual([r for r, *_ in self.prompts][-1], "verifier")
            self.assertEqual(self.diagnostics, [{MODULE: DRAFT}])
            revision, files = next(iter(revisions.items()))
            self.assertEqual((n, cases), (1, [("libero", 85)]))
            self.assertEqual(policy.decode(files["robot"]), {MODULE: DRAFT})
            events.append(revision)
            return {revision: {cases[0]: {"tag": f"{revision}-libero-85"}}}

        explorer = SimpleNamespace(collect=collect, summarize=lambda results: {"attempted": len(results)})
        probe = action("explore", text="Check general query coverage.", tag="libero-85")
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), RUN, probe),
            ("verifier", {"allow": True, "reason": "Public development case."}),
            batch(action("write", MODULE, REVISION), SUBMIT, RUN, SUBMIT),
            review(),
        ]
        with patch.dict(os.environ, RSI_RESEARCH_PROBES="1"), patch.dict(sys.modules, experiment96=explorer):
            candidate, checked = self.propose()
            self.assertEqual((candidate, checked), self.propose())
        self.assertEqual(events, ["x0100"])
        self.assertEqual(checked["decision"], "trial")
        journal = load(self.directory() / "log.json")
        test = next(row["measurement"] for row in journal if row["op"] == "explore")
        self.assertEqual((test["tag"], test["scored"]), ("x0100-libero-85", False))
        self.assertTrue(next(row for row in journal if row["op"] == "submit")["error"])
        self.assertEqual([t["kind"] for t in candidate["research"]["tests"]], ["diagnostic"])

    def test_parent_control_cannot_replace_candidate_diagnostic(self):
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), dict(RUN, old="parent"), SUBMIT),
            batch(RUN, SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        journal = load(self.directory() / "log.json")
        self.assertEqual([bool(r.get("error")) for r in journal if r["op"] == "submit"], [True, False])
        self.assertEqual(candidate["research"]["tests"][0]["revision"], "current")
        self.assertEqual(checked["decision"], "trial")

    def test_repeated_return_pauses_and_resumes_same_round(self):
        def draft(version):
            return [INSPECT, assessment(), batch(action("write", MODULE, version), WRITE, RUN, SUBMIT)]

        after = REVISION.replace("list(dict.fromkeys(words))", "sorted(set(words))")
        self.replies = [*draft(DRAFT), review(False), *draft(REVISION), review(False)]
        with patch.dict(os.environ, RSI_RESEARCH_REVISIONS="1"):
            with self.assertRaisesRegex(RuntimeError, "Same-round revision paused"):
                self.propose()
        self.assertFalse(self.replies)
        self.assertFalse(roles.path(2, "input").exists())
        self.assertFalse(roles.path(1, "decision").exists())
        self.replies = [*draft(after), review()]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: after})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}, {MODULE: REVISION}, {MODULE: after}])
        self.assertTrue(roles.path(1, "rewrite-02-subtraction").exists())
        self.assertTrue(self.directory("rewrite-02").is_dir())
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertFalse(roles.path(2, "input").exists())

    def test_image_from_ready_batch_reaches_first_development_request(self):
        self.replies = [
            batch(action("read", MODULE), WRITE, RUN, action("ready")),
            assessment(),
            batch(action("submit", "keep", "Preserve the existing implementation.")),
        ]
        self.propose()
        self.assertEqual(len(self.prompts[2][2]), 1)

    def test_rejection_does_not_discard_later_investigation_of_restored_source(self):
        keep = batch(action("submit", "keep", "Restore the round parent."))
        def choose(decision):
            return "evolver-direction", dict(decision=decision, evidence="No repeated failure",
                                              reason="Check another function", next_question="Check inputs")

        self.replies = [
            INSPECT, assessment(), batch(action("write", MODULE, DRAFT), WRITE, RUN, SUBMIT),
            ("verifier", dict(review(False)[1], decision="reject")),
            INSPECT, assessment(), keep, choose("revise"),
            INSPECT, assessment(), keep, choose("next_round"),
        ]
        self.propose()
        self.assertEqual(self.prompts[4][1]["previous_investigation"], {})
        self.assertEqual(self.prompts[8][1]["previous_investigation"]["notebook"], "r01-rewrite")

    def test_only_evolver_can_leave_returned_question_without_trial(self):
        def choose(direction):
            return "evolver-direction", dict(
                decision=direction,
                evidence="No repeated failure",
                reason="Inspect another boundary",
                next_question="Check applicability",
            )

        keep = batch(action("submit", "keep", "Restore the round parent."))
        self.replies = [
            INSPECT,
            assessment(),
            batch(action("write", MODULE, DRAFT), WRITE, RUN, SUBMIT),
            review(False),
            INSPECT,
            assessment(),
            keep,
            choose("revise"),
            INSPECT,
            assessment(),
            keep,
            choose("next_round"),
        ]
        candidate, checked = self.propose()
        self.assertFalse(self.replies)
        self.assertEqual(checked["decision"], "keep")
        self.assertEqual(checked["evolver_direction"]["decision"], "next_round")
        self.assertEqual(candidate["robot"], self.parent["robot"])
        self.assertEqual(load(roles.path(1, "rewrite-direction"))["decision"], "revise")
        self.assertEqual(load(roles.path(1, "rewrite-02-direction"))["decision"], "next_round")
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertFalse(roles.path(1, "plan").exists())

    def test_unapproved_subtraction_cannot_ship_and_keep_restores_parent(self):
        role, audit_result = assessment()
        audit_result["subtraction"]["feasible"] = False
        audit_result["recommendation"] = "keep"
        self.replies = [
            INSPECT,
            (role, audit_result),
            batch(
                WRITE,
                action("write", MODULE, DRAFT),
                RUN,
                SUBMIT,
                action("submit", "keep", "Keep the original protection."),
            ),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "keep")
        self.assertEqual(candidate["robot"], self.parent["robot"])
        self.assertNotIn("verifier", [r for r, *_ in self.prompts])
        journal = load(self.directory() / "log.json")
        rejected = next(row for row in journal if row["op"] == "submit")
        self.assertTrue(rejected["error"])
        self.assertIn("unsupported", rejected["result"])

    def test_interruption_between_diagnostic_and_submission_replays_only_missing_turn(self):
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), RUN),
            ("evolver-research", InterruptedError("fixture interruption")),
        ]
        with self.assertRaises(InterruptedError):
            self.propose()
        self.assertFalse(roles.path(1, "proposal").exists())
        self.replies = [batch(SUBMIT), review()]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: DRAFT})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}])
        self.assertEqual(sum(role == "evolver-subtraction" for role, *_ in self.prompts), 1)
        self.assertEqual(self.prompts[-2][2], self.prompts[-3][2])
        keys = [row["key"] for row in load(self.directory() / "log.json")]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
