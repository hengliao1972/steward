"""No Docker or candidate execution required. Only synthetic records are used."""

import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import evidence96
import research_diagnostic as diag

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "src"), *sys.path]):
    from steward.ego import plugin_worker


IMAGE = ("sha256:" + "f" * 64, "python")
TARGET = "src/steward/ego/segmenter.py"


class ResearchDiagnostic(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name).resolve()
        self.source = self.root / "source"
        (self.source / TARGET).parent.mkdir(parents=True)
        (self.source / TARGET).write_text("value=0\n")
        (self.source / "src/steward/ego/unrelated.txt").write_text("unrelated")
        self.q = dict(
            action="diagnose", program="print('test')", tag="", frames=[], robot={TARGET: "value=17\n"}
        )
        mock = patch.object(plugin_worker, "resolve_image", return_value=IMAGE)
        self.resolve = mock.start()
        self.addCleanup(mock.stop)

    def test_isolated_projection_and_public_evidence(self):
        train = json.loads((evidence96.ROOT / "train_v2.json").read_bytes())
        case = train["cases"][0]
        tag = f"b-{case['benchmark']}-{case['index']}-try2"
        run = self.root / "runs" / tag
        run.mkdir(parents=True)
        report = dict(
            case,
            group=case["benchmark"],
            success=False,
            official_success=False,
            infra_error=False,
            reason="agent_done",
            split="train",
            splitVersion="v2",
            trainSha256=evidence96.PANEL_SHA,
            manifestSha256=train["manifestSha256"],
            selection="panel",
            caseSha256=evidence96.digest(case),
        )
        (run / "result.json").write_text(json.dumps(report))
        (run / "cells.jsonl").write_text(json.dumps(dict(ok=True, frame="obs_" + "1" * 32)))
        q = dict(self.q, tag=tag, frames=[1])
        projections = []

        def fake(work, image):
            self.assertEqual(image, IMAGE)
            self.assertEqual((work / TARGET).read_text(), "value=17\n")
            self.assertFalse((work / "src/steward/ego/unrelated.txt").exists())
            self.assertFalse((work / "runs").exists())
            self.assertTrue((work / "evidence" / tag / "index.json").is_file())
            self.assertEqual((work / "diagnostic.py").read_text(), q["program"])
            projections.append(work)
            return 0, b"17\n", b"", "finished"

        with patch.object(diag, "_run", side_effect=fake):
            data = diag.diagnose(self.root, self.source, q)
        self.assertEqual(data["evidence"], f"evidence/{tag}")
        self.assertEqual(data["selected"], [1])
        self.assertTrue(data["ok"])
        self.assertFalse(data["truncated"])
        self.assertEqual(data["stdout"], "17\n")
        self.assertEqual(data["robot_sha256"], diag.patch_sha256(q["robot"]))
        self.assertEqual(data["program_sha256"], hashlib.sha256(q["program"].encode()).hexdigest())
        self.assertFalse(projections[0].exists())
        self.assertEqual((self.source / TARGET).read_text(), "value=0\n")

    def test_source_only_preview(self):
        data = io.BytesIO()
        Image.new("RGB", (4, 3), "red").save(data, "PNG")
        png = base64.b64encode(data.getvalue())
        with patch.object(diag, "_run", return_value=(0, b"foo" + diag._MARK + png + b"\n", b"", "finished")):
            result = diag.diagnose(self.root, self.source, self.q)
        self.assertEqual(result["png"], png.decode())
        self.assertEqual(result["stdout"], "foo")
        self.assertIsNone(result["evidence"])
        self.assertEqual(result["selected"], [])
        self.assertNotIn("png", diag._result(0, diag._MARK + b"malformed", b"", "finished"))

    def test_no_unsafe_requests(self):
        with patch.object(diag, "_run", side_effect=AssertionError):
            for fields in (
                dict(command="other"),
                dict(image="other"),
                dict(tag="h-b-libero-12"),
                dict(frames=[1]),
                dict(program="x" * 65537),
                dict(robot={"../x.py": "y"}),
                dict(robot={"src/steward/ego/python_worker.py": "x"}),
                dict(robot=None),
            ):
                with self.subTest(fields=fields.keys()), self.assertRaises(ValueError):
                    diag.diagnose(self.root, self.source, dict(self.q, **fields))
        self.resolve.assert_not_called()

    def test_sandbox_flags_and_bounds(self):
        work = Path("/tmp/stage/work")
        args = diag._command(work, "diagnostic", IMAGE)
        self.assertEqual(args.count("--mount"), 1)
        self.assertEqual(args[args.index("--mount") + 1], f"type=bind,src={work},dst=/work,readonly")
        self.assertIn("--read-only", args)
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertEqual(args[args.index("--user") + 1], "65534:65534")
        self.assertEqual(args[args.index("--workdir") + 1], "/work")
        self.assertNotIn("docker.sock", str(args))
        self.assertNotIn(self.q["program"], str(args))
        compile(diag._BOOT, "diagnostic.py", "exec")
        output = diag._result(None, b"a" * 100000, b"b" * 100000, "timeout")
        self.assertTrue(output["timed_out"] and output["truncated"])
        self.assertFalse(output["ok"])
        self.assertLess(len(json.dumps(output)), 51000)
        self.assertNotEqual(
            output["sha256"], diag._result(None, b"a" * 99999, b"b" * 100000, "timeout")["sha256"]
        )


if __name__ == "__main__":
    unittest.main()
