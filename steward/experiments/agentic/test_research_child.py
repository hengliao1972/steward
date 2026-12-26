"""Offline child startup, Lite revision and telemetry checks. No real robot or service."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import research_child as child

ROOT = Path(__file__).resolve().parents[2]


class TestChild(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.revision = self.root / "revision"
        self.revision.mkdir()
        self.enterContext(
            patch.multiple(
                child, WORK=ROOT, INPUT=self.root, OUT=self.root, LINKS=self.root, RETURN=self.root
            )
        )
        self.enterContext(
            patch.dict(
                os.environ,
                RSI_REV=str(self.revision),
                STEWARD_SOURCE=str(ROOT),
                STEWARD_EGO_ENGINE="universal_lite",
                STEWARD_LITE_LEGACY_SKILLS="0",
                STEWARD_POINT_SAM_PORT="36998",
            )
        )
        self.enterContext(patch.object(sys, "path", [str(ROOT / "src"), *sys.path]))
        self.trace = SimpleNamespace(hits=lambda: {"stub": 3})
        self.clock = dict(remainingSeconds=1300, physicsSteps=4, horizonSteps=400)
        (self.root / "clock.json").write_text(json.dumps(dict(self.clock, ignored="extra")))
        self.state = self.root / "state.json"

    def revision_files(self):
        from core96 import DEFAULT_SOURCE, NAME

        (self.revision / NAME).write_text(DEFAULT_SOURCE.replace("return 8", "return 7"), encoding="utf8")
        (self.revision / "guidance.txt").write_text("@omit=recent\n", encoding="utf8")
        (self.revision / "helpers.py").write_text("def measure(x): return x+1")
        (self.revision / "guards.py").write_text("def gate(x): return x>0")

    def test_revision_helpers_and_core(self):
        self.revision_files()
        rt = SimpleNamespace(
            out_dir=self.root,
            legacy_skills=False,
            control=lambda: dict(engine="universal_lite", pointSegmentation=True),
            cells=SimpleNamespace(run=lambda req: req),
            hooks=SimpleNamespace(manage=lambda req: req),
        )
        native = child._bind(rt)
        self.assertEqual(rt.trial_clock(), self.clock)
        self.assertTrue(rt.omit_recent_programs)
        self.assertEqual(rt.cells.run(dict(reuse="r")), dict(reuse="r"))
        self.assertTrue(rt.cells.run(dict(source="result=measure(5)"))["source"].startswith("def measure"))
        self.assertTrue(rt.hooks.manage(dict(source="ok=gate(1)"))["source"].startswith("def gate"))
        self.assertEqual(rt.hooks.manage(dict(source="x=measure(3)"))["source"], "x=measure(3)")
        refs = [json.loads(row) for row in (self.root / "shared.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["references"] for r in refs], [["measure"], ["gate"]])
        self.assertEqual(native.plan(False, False, True, 1), 7)
        self.assertEqual(native.summary()["plan"], dict(calls=1, changed=1))

    def test_real_segmenter_local_config_only(self):
        os.environ.pop("STEWARD_SAM_LOCAL_URL", None)
        client = child._segmenter(38311).client
        self.assertEqual(list(client.service.urls), ["http://127.0.0.1:38311"])
        self.assertEqual(
            client.service.url(client.service.urls[0], "segment"),
            ("POST", "http://127.0.0.1:38311/api/segment"),
        )
        self.assertEqual(client.service.timeout_s, 120)

    def test_mocked_lifecycle_and_stop(self):
        self.revision_files()
        from lite.test_lite_integration import TestLiteIntegration

        fixture = TestLiteIntegration()
        self.addCleanup(fixture.doCleanups)
        rt = fixture.runtime()
        rt.hooks.stats["on_estimate"] = 1
        rt.hooks.stats["on_plan"] = 3
        rt.hooks.stats["on_motion"] = 2
        rt.start = Mock()
        self.enterContext(patch.object(child, "_runtime", return_value=(rt, rt.link.identity())))
        broker = self.enterContext(patch("research_cells.install_client"))
        api = self.enterContext(patch("steward.ego.server.ego_api")).return_value.start.return_value
        api.port = 29001
        proxy = self.enterContext(patch.object(child, "Proxy"))
        proxy.return_value.start.return_value.port = 29000
        observed = []

        def stop(s):
            observed.append(json.loads(self.state.read_bytes()))
            (self.root / "stop").touch()

        with patch.object(child, "time", SimpleNamespace(sleep=stop)):
            self.assertEqual(child.main(self.trace), 0, self.state.read_text())
        broker.assert_called_once_with(str(self.root / "cells"))
        rt.start.assert_called_once()
        api.stop.assert_called_once()
        self.assertEqual({args[0][2] for args in proxy.call_args_list}, {"robot", "sam", "point", "ego"})
        self.assertEqual(proxy.return_value.start.return_value.close.call_count, 4)
        self.assertTrue(observed[0]["ready"])
        self.assertFalse(observed[0]["busy"])
        self.assertEqual(observed[0]["source_hits"], {"stub": 3})
        final = json.loads(self.state.read_bytes())
        self.assertFalse(final["ready"])
        self.assertIsNone(final["error"])
        self.assertEqual(final["hooks"]["on_motion"], 2)
        self.assertEqual(final["native"]["estimate"], dict(calls=0, changed=0))
        self.assertEqual(rt.link.commands, [])

    def test_error_and_bounded_atomic_write(self):
        child._publish({"ready": False})
        with self.assertRaises(ValueError):
            child._publish({"data": "X" * 100000})
        self.assertEqual(json.loads(self.state.read_bytes()), {"ready": False})

        def bad(trace, state):
            state.update(source_hits=["x" * 120000])
            raise RuntimeError("startup issue")

        with patch.object(child, "_serve", side_effect=bad):
            self.assertEqual(child.main(self.trace), 1)
        final = json.loads(self.state.read_bytes())
        self.assertIn("startup issue", final["error"])
        self.assertFalse(final["ready"])
        self.assertLess(self.state.stat().st_size, 100000)
        self.assertFalse(list(self.root.glob(".state-*")))

    def test_preexisting_stop_skips_robot(self):
        (self.root / "stop").touch()
        with patch.object(child, "_serve") as call:
            self.assertEqual(child.main(self.trace), 0)
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
