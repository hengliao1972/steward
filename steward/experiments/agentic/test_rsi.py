"""Offline verification. No jobs launched and no external service contacted."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import actors96
import campaign96
import catalog96
import evidence96
import experiment96 as exp
import link96
import live96
import roles96
import rpc96
import rsi_worker as worker
import telemetry
import promotion96
import validation_cases


def preflight(checks, decision="trial"):
    return dict(
        decision=decision,
        abstraction=dict(
            invariant="pose change", dependencies="synchronized measurements", task_independent=True
        ),
        transfer=dict(
            mechanism="relative motion", trigger="support changes", abstain="occlusion", plausible=True
        ),
        effectiveness=dict(prediction="more port successes", falsifier="no gain"),
        coaching=dict(remove="task names", replace_with="support relation", verify="measure after release"),
        feedback="Check geometry",
        checks=checks,
    )


class TestRSI(unittest.TestCase):
    def test_frozen_task_sets(self):
        self.assertEqual(len(exp.public), 337)
        self.assertEqual(catalog96.build(), exp.public)
        self.assertEqual(len(exp.panel), 48)
        reserved = exp.controls_private()
        self.assertEqual(len(reserved), 12)
        self.assertTrue(set(reserved).isdisjoint(exp.catalog))
        self.assertTrue(exp.panel.keys() <= exp.catalog.keys())
        self.assertEqual((link96.ROOT / "revisions/base/guidance.txt").read_bytes(), b"")

    def test_reviewed_labels_preserve_validation_and_reject_local_changes(self):
        taxonomy = catalog96.load_taxonomy()
        validation_cases.validate_coverage(taxonomy)
        with TemporaryDirectory() as root:
            path = Path(root) / "src/steward/world/scene_taxonomy.json"
            path.parent.mkdir(parents=True)
            taxonomy["groups"]["libero"]["train"].reverse()
            path.write_text(json.dumps(taxonomy), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Unexpected source revision"):
                catalog96.load_taxonomy(Path(root))

    def test_evidence_and_inputs_remain_public(self):
        self.assertEqual(evidence96.evidence("h-r01-libero-0"), evidence96.DENIED)
        self.assertEqual(evidence96.evidence("../outside"), evidence96.DENIED)
        for item in ({"payload": [{"verifier_only": True}]}, {"h-b-libero-1": {}}, {"split": "validation"}):
            with self.assertRaises(ValueError):
                actors96._public(item)
        with self.assertRaises(AssertionError):
            exp.summarize({next(iter(exp.panel)): {"tag": "h-b-libero-1"}})

    def test_component_restrictions(self):
        actors96._component("def rsi_check(x): return abs(x)", "rsi_check(x)")
        for source in (
            "import os",
            "def rsi_check(x): return x.method()",
            "def rsi_check(x): return y",
            "def helper(x): return x",
        ):
            with self.assertRaises(ValueError):
                actors96._component(source, "rsi_check(x)")

    def test_verifier_rejects_private_and_noncatalog_cases(self):
        check = dict(
            benchmark="libero",
            index=-1,
            risk="risk",
            trigger="trigger",
            expectation="expectation",
            failure="failure",
            inconclusive="unknown",
        )
        check["kind"] = "transfer"
        with patch.object(actors96, "_ask", return_value=preflight([check])):
            with self.assertRaises(ValueError):
                actors96.review({}, roles96.base, {}, exp.public, [])

    def test_rejects_mismatched_pair(self):
        row = dict(caseSha256="x", actual_seed=2, sources="a", limit=100, cameraCalibration="v1")
        exp.compare(row, row)
        for key in row:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                exp.compare(row, dict(row, **{key: None}))

    def test_endpoint_only_accepts_configured_alias(self):
        with patch.dict(os.environ, RSI_KITCHEN_HOST="kitchen", RSI_KITCHEN_DIR="/a folder"):
            host, cmd = link96.endpoint("kitchen")
            self.assertEqual(host, "kitchen")
            self.assertIn("cd '/a folder'", cmd)
            for bad in ("-v", "bad host", ""):
                os.environ["RSI_KITCHEN_HOST"] = bad
                with self.assertRaises(ValueError):
                    link96.endpoint("kitchen")

    def test_worker_role_and_cards(self):
        with patch.dict(os.environ, RSI_WORKER_ROLE="robotwin", SAM_CARDS="0,2"):
            self.assertEqual(worker.cards(), [0, 2])
            self.assertEqual(worker.groups(), ("robotwin",))
            os.environ["SAM_CARDS"] = "0,0"
            with self.assertRaises(ValueError):
                worker.cards()
            with self.assertRaises(ValueError):
                worker.validate(dict(tag="b-libero-1", g="libero", i=1, revision="base"), "base")

    def test_queue_is_idempotent_and_bound_to_revision(self):
        with TemporaryDirectory() as temp, chdir(temp), patch.dict(os.environ, RSI_WORKER_ROLE="kitchen"):
            worker.initialize()
            job = dict(tag="r01-libero-85", g="libero", i=85, revision="r01")
            req = dict(
                action="submit",
                jobs=[job],
                revision="r01",
                policy=dict(roles96.base, guidance="fresh frame"),
            )
            self.assertEqual(rpc96.dispatch(req), [job["tag"]])
            self.assertEqual(rpc96.dispatch(req), [])
            self.assertEqual(rpc96.snapshot()["pending"], [job["tag"]])
            self.assertEqual(len(list(Path("queue").iterdir())), 1)
            with self.assertRaises(AssertionError):
                rpc96.dispatch(dict(req, policy=dict(roles96.base, guidance="second")))
            for change in (dict(i=86), dict(tag="../bad"), dict(revision="r02")):
                with self.assertRaises(ValueError):
                    rpc96.dispatch(dict(req, jobs=[dict(job, **change)]))
            rpc96.dispatch(dict(action="drain"))
            with self.assertRaises(AssertionError):
                rpc96.dispatch(req)

    def test_result_mismatch_is_invalid(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            link96.save(d / "port/eval.json", dict(success=False))
            link96.save(
                d / "result.json",
                dict(official_success=True, success=True, reason="success", infra_error=False),
            )
            row = telemetry.episode(d, 1)
            self.assertEqual((row["state"], row["error"]), ("invalid", "score_mismatch"))

    def test_dashboard_hides_held_out_tags(self):
        with TemporaryDirectory() as temp:
            page = Path(temp) / "test.html"
            tag = "h-r01-libero-1234"
            live96.render(
                page, {"kitchen": {"runs": [dict(tag=tag, state="running", card=0)]}}, dict(stage="<x>")
            )
            rendered = page.read_text("utf8")
            self.assertNotIn(tag, rendered)
            self.assertNotIn("<x>", rendered)

    def test_collect_finished_pair(self):
        k = next(iter(exp.panel))
        policies = {"base": roles96.base, "r01": dict(roles96.base, guidance="fresh")}
        rows = [
            dict(
                tag=exp.basename(v, k),
                policy_revision=v,
                policySha256=exp.policysha(p),
                state="finished",
                caseSha256=exp.sha(exp.panel[k]),
                success=False,
                official_success=False,
                npu_frames=1,
                actual_seed=1,
                sources="same",
                limit=100,
            )
            for v, p in policies.items()
        ]
        with (
            patch.object(exp, "latest", return_value={"kitchen": dict(runs=rows, pending=[])}),
            patch.object(exp, "note"),
        ):
            result = exp.collect(1, policies, [k], "pilot")
            self.assertEqual(result["r01"][k], rows[1])
            rows[1]["official_success"] = True
            with self.assertRaises(ValueError):
                exp.collect(1, policies, [k], "pilot")
            rows[1]["official_success"] = False
            rows[1]["policySha256"] = "wrong"
            with self.assertRaises(AssertionError):
                exp.collect(1, policies, [k], "pilot")

    def test_three_roles_end_to_end_with_synthetic_endpoints(self):
        """Use the real orchestration, private gate and review caches with no external calls."""
        candidate = dict(roles96.base, guidance="Reobserve after release.", rationale="synthetic policy")
        gains = {("libero", 85), ("robotwin", 28), ("robocasa", 37)}
        losses = {("libero", 86)}
        challenge = ("robotwin", 28)
        held = list(exp.controls_private())
        check = dict(
            kind="transfer",
            benchmark=challenge[0],
            index=challenge[1],
            risk="r",
            trigger="t",
            expectation="e",
            failure="f",
            inconclusive="i",
        )
        answer = dict(
            abstraction="scope",
            transfer="different skills",
            effectiveness="net gain",
            improvement="refine trigger",
            verdicts=[dict(outcome="unknown", reason="trigger not observed")],
        )
        versions = {"base": roles96.base, "r01": candidate}
        by_tag = {}
        for selector, case in {**exp.catalog, **exp.controls_private()}.items():
            for label, policy in versions.items():
                tag = exp.basename(label, selector, selector not in exp.catalog)
                success = selector not in (gains | {held[0]} if label == "base" else losses | {held[1]})
                row = dict(
                    g=selector[0],
                    index=selector[1],
                    tag=tag,
                    policy_revision=label,
                    policySha256=exp.policysha(policy),
                    state="finished",
                    caseSha256=exp.sha(exp.onlycase(case)),
                    npu_frames=1,
                    actual_seed=1,
                    sources="same",
                    limit=100,
                    success=success,
                    official_success=success,
                )
                by_tag[tag] = row
                if label == "r01" and selector in (gains | losses | set(held[:2])):
                    by_tag[tag + "-repeat"] = dict(row, tag=tag + "-repeat")

        def ask(role, task, inputs, schema, workdir):
            actors96._public(inputs)
            if role == "evolver":
                if not inputs["history"]:
                    return dict(candidate, guidance="Close one specific drawer")
                self.assertEqual(
                    inputs["history"][-1]["verifier"]["coaching"]["replace_with"], "support relation"
                )
                self.assertEqual(inputs["parent"]["guidance"], "Close one specific drawer")
                return candidate
            if role == "verifier":
                if not inputs["history"]:
                    return preflight([], decision="revise")
                return preflight([check])
            self.assertNotIn("approve", schema["properties"])
            self.assertNotIn("h-b-", str(inputs))
            if "public_panel" in inputs["results"]:
                rows = inputs["results"]["public_panel"]
                self.assertEqual(len(rows), 48)
                for r in rows:
                    trace = r["behavior"]
                    self.assertNotIn("references", trace["baseline"]["shared"])
                    self.assertFalse(trace["candidate"]["false_completion"])
                    if (r["benchmark"], r["index"]) in gains | losses:
                        self.assertEqual(trace["repeated"]["shared"]["advice"], {"recheck": 1})
                    else:
                        self.assertIsNone(trace["repeated"])
            return answer

        def call(role, action, tags):
            self.assertEqual(action, "evidence")
            self.assertTrue(all(not t.startswith("h-") for t in tags))
            return {
                tag: dict(
                    state="finished",
                    success=by_tag[tag]["success"],
                    false_completion=False,
                    shared=dict(advice={"recheck": 1}) if tag.endswith("-repeat") else {},
                )
                for tag in tags
            }

        def snapshots():
            return {
                role: dict(
                    pending=[], runs=[r for r in by_tag.values() if exp.host((r["g"], r["index"])) == role]
                )
                for role in link96.HOSTS
            }

        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(exp, "STATE", Path(temp)),
            patch.object(exp, "snapshots", snapshots),
            patch.object(exp, "call", call),
            patch.object(campaign96, "endpoint"),
            patch.object(campaign96, "call") as worker_call,
            patch.object(actors96, "_ask", side_effect=ask) as model_call,
            redirect_stdout(StringIO()),
        ):
            campaign96.campaign()
            self.assertEqual(link96.load(Path(temp) / "approved.json")["version"], "r01")
            self.assertEqual(link96.load(Path(temp) / "baseline.json")["count"], 48)
            self.assertEqual(link96.load(Path(temp) / "r01-private.json")["candidate"], 11)
            self.assertEqual(link96.load(Path(temp) / "r01-private.json")["repeated_losses"], 1)
            for stage in ("draft", "candidate"):
                self.assertEqual(link96.load(Path(temp) / f"r01-{stage}.json")["stage"], stage)
            published = link96.load(Path(temp) / "approved.json")
            self.assertEqual(published["stage"], "shared")
            self.assertEqual(published["diagnostics"]["verdicts"][0]["outcome"], "unknown")
            self.assertEqual(published["transfer"]["net_gain"], 2)
            self.assertEqual(published["policy"]["guidance"], candidate["guidance"])
            self.assertEqual(worker_call.call_count, 2)
            self.assertEqual(model_call.call_count, 6)
            campaign96.campaign()
            self.assertEqual(model_call.call_count, 6)

    def test_reviewer_checks_transfer_and_regression_design(self):
        k = ("libero", 85)
        rows = promotion96.review_catalog(exp.public, [k], {k: False, ("robotwin", 28): True})

        def check(g, i, kind):
            return dict(
                benchmark=g,
                index=i,
                kind=kind,
                risk="r",
                trigger="t",
                expectation="e",
                failure="f",
                inconclusive="i",
            )

        transfer = check("robocasa", 37, "transfer")
        known = check("robotwin", 28, "regression")
        for bad in (
            [known],
            [transfer, transfer],
            [check(*k, "transfer")],
            [check("libero", 86, "transfer")],
            [transfer, check("robotwin", 5, "regression")],
        ):
            with self.subTest(bad=bad), patch.object(actors96, "_ask", return_value=preflight(bad)):
                with self.assertRaises(ValueError):
                    actors96.review({}, roles96.base, {}, rows, [])
        good = preflight([transfer, known])
        with patch.object(actors96, "_ask", return_value=good):
            self.assertEqual(actors96.review({}, roles96.base, {}, rows, [])["decision"], "trial")
            good["abstraction"]["task_independent"] = False
            self.assertEqual(actors96.review({}, roles96.base, {}, rows, [])["decision"], "revise")

    def test_stages_and_transfer(self):
        a, b, c, d, e = ("libero", 85), ("libero", 86), ("robotwin", 28), ("robocasa", 37), ("robotwin", 5)

        def result(gains, losses=()):
            return dict(parent=24, candidate=24 + len(gains) - len(losses), gains=gains, losses=losses)

        self.assertEqual(promotion96.pilot_stage(result([], [b]), []), "draft")
        self.assertEqual(promotion96.pilot_stage(result([a], [b, c]), [a]), "candidate")
        self.assertEqual(promotion96.pilot_stage(result([a]), []), "candidate")

        def score(change, stable, examples=(a,)):
            reruns = {k: k in stable for k in list(change["gains"]) + list(change["losses"])}
            return promotion96.transfer(change, reruns, examples, exp.panel)

        # Two object identities in one skill on one platform give no transfer evidence.
        self.assertFalse(score(result([a, b]), [a, b])["eligible"])
        self.assertFalse(score(result([a, c]), [a, c], (a, c))["eligible"])
        self.assertFalse(score(result([a, c], [b]), [a])["eligible"])
        self.assertFalse(score(result([a, c], [b, d]), [a, c])["eligible"])
        measured = score(result([a, b, c, d], [e]), [a, c, d])
        self.assertTrue(measured["eligible"])
        self.assertTrue(promotion96.shareable(measured, dict(stable_net=0)))
        self.assertFalse(promotion96.shareable(measured, dict(stable_net=-1)))
        with self.assertRaises(ValueError):
            promotion96.transfer(result([a, c]), {a: True, c: True, e: False}, (), exp.panel)
        with self.assertRaises(ValueError):
            score(result([a, a]), [a])

    def test_unconfirmed_losses_do_not_affect_promotion_or_breadth(self):
        a, b, c, d = ("libero", 85), ("libero", 86), ("robotwin", 28), ("robocasa", 37)
        change = dict(parent=24, candidate=24, gains=[a, c], losses=[b, d])
        reruns = {a: True, b: True, c: True, d: True}
        score = promotion96.transfer(change, reruns, [a], exp.panel)
        self.assertTrue(score["eligible"])
        self.assertEqual(score["net_gain"], 0)
        self.assertEqual(score["stable_net"], 2)
        self.assertEqual(score["recovered"], [b, d])
        self.assertNotIn("robocasa", score["by_platform"])
        confirmed = dict(reruns)
        confirmed[b] = confirmed[d] = False
        self.assertFalse(promotion96.transfer(change, confirmed, [a], exp.panel)["eligible"])
        for bad in ({a: True, c: True}, {**reruns, b: None}):
            with self.assertRaises(ValueError):
                promotion96.reassess(change, bad)
        single = dict(parent=7, candidate=6, gains=[], losses=[b])
        for success in (True, False):
            audit = promotion96.private_totals(single, {b: success})
            self.assertEqual(promotion96.shareable(score, audit), success)
            self.assertTrue(all(type(x) is int for x in audit.values()))

    def test_unexposed_component_changes_are_neutral_in_both_directions(self):
        a, b = ("libero", 85), ("libero", 86)
        cases = dict(parent=7, candidate=7, gains=[a], losses=[b])
        old = dict(helpers="def rsi_a(x): return x\ndef rsi_b(x): return x", guards="", guidance="original")
        new = dict(old, helpers="def rsi_a(x): return x+1\ndef rsi_b(x): return x")

        def log(module, name):
            return {"injected_references": [telemetry.reference_id(module, name)]}

        records = {a: log("helpers.py", "rsi_b"), b: log("guards.py", "rsi_a")}
        repeat = {a: log("helpers.py", "rsi_a"), b: log("helpers.py", "rsi_b")}
        skipped = promotion96.no_exposure(old, new, records, records, repeat)
        self.assertEqual(skipped, {a, b})
        net = promotion96.reassess(cases, {a: True, b: False}, unexposed=skipped)
        self.assertEqual((net["repeated"], net["repeated_losses"]), ([], []))
        self.assertEqual(promotion96.pilot_stage(cases, [], unexposed=skipped), "draft")
        self.assertEqual(promotion96.no_exposure(old, new, records, repeat, repeat), {b})
        self.assertEqual(
            promotion96.no_exposure(old, dict(new, guidance="new"), records, records, repeat), set()
        )
        removed = dict(old, helpers="def rsi_b(x): return x")
        self.assertEqual(promotion96.no_exposure(old, removed, repeat, records, records), {b})
        whitespace = dict(old, helpers=old["helpers"].replace("return x", "return (x)"))
        self.assertEqual(promotion96.no_exposure(old, whitespace, repeat, repeat, repeat), {a, b})

    def test_identifier_requires_valid_host_injection_log(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "shared.jsonl"
            evt = dict(component="helpers.py", references=["rsi_a"], sha256="f" * 64)
            self.assertEqual(telemetry.injected_references(root), [])
            log.write_text(json.dumps(dict(evt, sha256="?")) + "\n")
            self.assertEqual(telemetry.injected_references(root), [])
            log.write_text((json.dumps(evt) + "\n") * 2)
            self.assertEqual(
                telemetry.injected_references(root), [telemetry.reference_id("helpers.py", "rsi_a")]
            )
            log.write_text(json.dumps(evt) + "\n{")
            self.assertEqual(telemetry.injected_references(root), [])

    def test_followup_edits_draft_but_control_stays_frozen(self):
        draft = dict(roles96.base, guidance="Track displacement")
        rewrite = dict(draft, guidance="Track relative displacement with uncertainty")
        prior = dict(
            round=1,
            targets=[["libero", 85]],
            stage="candidate",
            candidate=draft,
            verdict=dict(improvement="Measure relative displacement"),
        )
        history = [prior]
        main = ("robotwin", 28)
        rows = {main: dict(success=False)}
        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(campaign96, "summarize", return_value={}),
            patch.object(
                campaign96, "propose", return_value=(rewrite, preflight([], decision="revise"))
            ) as propose,
            patch.object(campaign96, "pilot") as pilot,
        ):
            item = campaign96.decision(2, history, rows)
            self.assertEqual(item["stage"], "draft")
            self.assertEqual(propose.call_args.args[1], draft)
            self.assertEqual(
                propose.call_args.args[2][-1]["verdict"]["improvement"], "Measure relative displacement"
            )
            self.assertEqual(
                link96.load(Path(temp) / "r02-draft.json")["baseline"], exp.policysha(roles96.base)
            )
            pilot.assert_not_called()
            self.assertFalse((Path(temp) / "approved.json").exists())

    def test_abstraction_repair_keeps_the_frozen_control(self):
        first = dict(roles96.base, guidance="check one named task")
        second = dict(roles96.base, guidance="check a relative constraint")
        advice = preflight([], decision="revise")
        trial = preflight([{"kind": "transfer"}])
        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(roles96, "model", side_effect=[first, advice, second, trial]) as steps,
            redirect_stdout(StringIO()),
        ):
            link96.save(Path(temp) / "r02-evidence.json", {})
            parent = dict(roles96.base, guidance="previous candidate")
            cand, review = roles96.propose(2, parent, [], [("libero", 85)], {("libero", 85): False})
            self.assertIs(cand, second)
            self.assertIs(review, trial)
            self.assertEqual(steps.call_args_list[2].args[3][1], first)
            self.assertEqual(steps.call_args_list[2].args[4][-1]["verifier"], advice)
            self.assertEqual(steps.call_args_list[3].args[3][1], roles96.base)

    def test_legacy_approval_cache_cannot_drive_new_review(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(campaign96, "endpoint"),
        ):
            link96.save(Path(temp) / "r01-review.json", dict(approve=True))
            with self.assertRaisesRegex(RuntimeError, "Unversioned campaign"):
                campaign96.campaign()
        item = campaign96.public_history(
            dict(round=1, stage="candidate", private={"secrets": True}, outcome="hidden")
        )
        self.assertEqual(item, dict(round=1, stage="candidate"))


if __name__ == "__main__":
    unittest.main()
