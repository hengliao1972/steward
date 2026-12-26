"""Offline tests of policy selection on a fresh worker. No live process or RPC connection."""

from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from baseline96 import load_baseline, policysha, worker_base
import lane
import baseline_reuse as reuse
import evidence96
import telemetry
from link96 import save
from live96 import render
from port96 import fingerprint
from rpc96 import dispatch
from rsi_worker import initialize


class TestBaseline(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.root = Path(folder).resolve()
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, RSI_WORKER_ROLE="kitchen"))
        os.environ.pop("RSI_BASELINE", None)
        initialize()
        self.blank = dict(guidance="", helpers="", guards="")
        self.policy = dict(
            guidance="复查 rsi_measure(x)",
            helpers="def rsi_measure(x): return abs(x)\n",
            guards="",
        )
        self.approval = self.root / "approved.json"
        self.source = self.root / "revisions/base/guidance.txt"
        self.source.parent.mkdir()
        self.source.touch()

    def select(self, policy=None, **changes):
        policy = self.policy if policy is None else policy
        record = dict(stage="shared", version="r03", policy=policy, sha256=policysha(policy))
        record.update(changes)
        self.approval.write_text(json.dumps(record), encoding="utf8")
        os.environ["RSI_BASELINE"] = str(self.approval)

    def test_empty_default_and_no_switching(self):
        self.assertEqual(load_baseline(), self.blank)
        base = worker_base(self.root)
        self.assertEqual((base / "guidance.txt").read_bytes(), b"")
        self.select()
        with self.assertRaises(ValueError):
            worker_base(self.root)
        self.assertEqual((base / "guidance.txt").read_bytes(), b"")

    def test_bridge_archive_matches_shared_kernel_and_hook_digests(self):
        import trial

        with patch.dict(os.environ, STEWARD_EGO_ENGINE="bridge", RSI_REV=str(self.source.parent)):
            _, policy = trial.policy()
            current = reuse.identity(Path(__file__).resolve().parent, {})
        self.assertEqual(current["sources"], policy["sources"])

    def test_archived_public_controls_reused_once(self):
        old = self.root / "archive"
        old.mkdir()
        (old / "DRAIN").touch()
        for f in reuse.FILES:
            p = self.root / f
            p.parent.mkdir(parents=True, exist_ok=True)
            if f == "train_v2.json":
                p.write_bytes(Path(__file__).with_name(f).read_bytes())
            else:
                p.write_text("same")
        controls = reuse.controls(self.root)
        identity = reuse.identity(self.root, controls)
        tags = list(controls)[:5]
        for n, tag in enumerate(tags):
            row = controls[tag]
            original = tag + ("-try2" if n == 1 else "")
            d = old / "runs" / original
            won = n == 0
            m = dict(policySha256=identity["policy"], revision="base")
            common = dict(
                success=won,
                official_success=won,
                reason="success" if won else "agent_done",
                actual_seed=0,
                limit=600,
                caseSha256=fingerprint(row),
                policy_revision="base",
            )
            save(d / "policy.json", dict(m, sources=identity["sources"]))
            save(d / "start.json", dict(m, model="deepseek-flash", effort="low", fresh_session=True))
            save(d / "selector.json", dict(caseSha256=common["caseSha256"]))
            if n == 1:
                evt = dict(component="helpers.py", references=["rsi_old"], sha256="a" * 64)
                (d / "shared.jsonl").write_text(json.dumps(evt) + "\n")
            save(d / "port/eval.json", dict(success=won if n != 2 else not won))
            save(d / "result.json", dict(**m, **common, **row, infra_error=False, group=row["benchmark"]))
            save(
                d / "snapshot.closed.json",
                dict(
                    **m,
                    **common,
                    state="finished",
                    alive=False,
                    tag=original,
                    g=row["benchmark"],
                    index=row["index"],
                    npu_frames=123,
                    sources=fingerprint(identity["sources"]) if n != 3 else "different",
                ),
            )
        worker_base(self.root)
        (self.root / "runs" / tags[4]).mkdir()
        with (
            patch.dict(os.environ, RSI_CONTROL_ARCHIVE=str(old)),
            patch.object(lane, "ROOT", self.root),
            patch.object(evidence96, "public_case", return_value=True),
        ):
            lane.stage()
            lane.stage()
            cache = reuse.lookup(self.root)
            self.assertEqual(set(cache), set(tags[:2]))
            self.assertEqual(cache[tags[1]]["snapshot"]["baseline_origin"]["tag"], tags[1] + "-try2")
            self.assertFalse(cache[tags[1]]["snapshot"]["success"])
            self.assertEqual(
                cache[tags[1]]["snapshot"]["injected_references"],
                [telemetry.reference_id("helpers.py", "rsi_old")],
            )
            self.assertEqual(len(list(Path("queue").glob("*.json"))), len(controls) - 3)
            self.assertFalse(set(tags[:2]) & set(dispatch(dict(action="snapshot"))["pending"]))
            reply = dispatch(dict(action="evidence", tags=tags[:2] + ["h-b-libero-85"]))
            self.assertEqual(set(reply), set(tags[:2]))
            self.assertTrue(reply[tags[0]]["success"])
            job = dict(
                g=controls[tags[0]]["benchmark"], i=controls[tags[0]]["index"], revision="base", tag=tags[0]
            )
            self.assertEqual(
                dispatch(dict(action="submit", revision="base", policy=self.blank, jobs=[job])), []
            )
            render(
                self.root / "report.html",
                {"kitchen": dict(runs=[v["snapshot"] for v in cache.values()])},
                {},
            )
            html = (self.root / "report.html").read_text("utf8")
            self.assertIn("历史复用 2 项", html)
            self.assertIn("本批 NPU 实帧 —", html)
            (self.root / "trial.py").write_text("changed")
            with self.assertRaises(ValueError):
                reuse.lookup(self.root)

    def test_draft_corrupt_invalid_or_unbounded_approval(self):
        for changes in (
            {"stage": "draft"},
            {"stage": "candidate"},
            {"version": "base"},
            {"sha256": "mismatch"},
            {"policy": dict(self.policy, helpers="import os")},
            {"policy": dict(self.policy, private={"example": 1})},
            {"policy": dict(self.policy, guidance="x" * 4001)},
        ):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.select(**changes)
                load_baseline()

    def test_stage_submission_and_file_digest_agree(self):
        self.select(private={"internal": "never include this in the policy"})
        self.assertEqual(load_baseline(), self.policy)
        (self.root / "train_v2.json").write_text('{"cases":[{"benchmark":"libero","index":85}]}')
        with patch.object(lane, "ROOT", self.root):
            lane.stage()
            lane.stage()
        payload = dict(
            action="submit",
            revision="base",
            jobs=[dict(g="libero", i=85, tag="b-libero-85", revision="base")],
            policy=self.policy,
            baseSha256=policysha(self.policy),
        )
        self.assertEqual(dispatch(payload), [])
        self.assertEqual(len(list(Path("queue").glob("*.json"))), 1)
        base = worker_base(self.root)
        self.assertEqual((base / "guidance.txt").read_text("utf8"), self.policy["guidance"])
        self.assertEqual(base.name, "base")
        digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.iterdir()}
        self.assertEqual(set(digests), {"guidance.txt", "helpers.py"})
        self.assertEqual(fingerprint(digests), payload["baseSha256"])
        self.assertEqual(self.source.read_bytes(), b"")
        for bad in (dict(payload, baseSha256="wrong"), dict(payload, policy=self.blank)):
            with self.assertRaises(ValueError):
                dispatch(bad)
        self.select(dict(self.policy, guidance="another rsi_measure(x)"))
        with self.assertRaises(ValueError):
            worker_base(self.root)

    def test_nonbase_jobs_must_match_selected_parent(self):
        self.select()
        payload = dict(
            action="submit",
            revision="r01",
            jobs=[dict(g="libero", i=85, tag="r01-libero-85", revision="r01")],
            policy=dict(self.blank, guidance="test"),
        )
        for bad in (payload, dict(payload, baseSha256=policysha(self.blank))):
            with self.assertRaises(ValueError):
                dispatch(bad)
        self.assertFalse((self.root / "revisions/r01").exists())
        self.assertEqual(dispatch(dict(payload, baseSha256=policysha(self.policy))), ["r01-libero-85"])

    def test_no_repair_or_overwrite_of_changed_files(self):
        self.select()
        selected = worker_base(self.root)
        altered = selected / "helpers.py"
        altered.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            worker_base(self.root)
        self.assertEqual(altered.read_bytes(), b"unrelated")

    def test_legacy_workspaces_are_not_reused(self):
        self.select()
        for name in ("runs/old", "queue/old", "active/old", "done/old", "revisions/r01", "DRAIN"):
            marker = self.root / name
            marker.touch()
            with self.subTest(name=name), self.assertRaises(ValueError):
                worker_base(self.root)
            marker.unlink()
        self.assertFalse((self.root / "revisions/selected").exists())


if __name__ == "__main__":
    unittest.main()
