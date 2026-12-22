"""Offline source reuse through the real Bridge API and PythonPerception registry."""
import importlib.util
import itertools
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE / "src"), str(HERE)]
os.environ.setdefault("STEWARD_SOURCE", str(TREE))

spec = importlib.util.spec_from_file_location("bridge_under_test", HERE / "bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
from steward.ego import perception_python

CELL = "/ego/perception/python"
SOURCE = "result = {'waypoints': [{'gripper': 'open'}]}"


class TestFreshness(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        robot = SimpleNamespace(group="libero", episode="offline", current_camera="cam",
                                intrinsics={}, last={}, tracks={}, rig=None,
                                state=lambda: {"joints": {}})
        self.enterContext(patch.object(bridge, "public", side_effect=AssertionError("no robot I/O")))
        with patch.object(bridge, "Robot", return_value=robot), patch.object(bridge.Segmenter, "from_files"):
            self.rt = bridge.Bridge(directory.name, 0, "libero")
        self.rt.hooks = SimpleNamespace(active=True, revision=1, event=lambda *args: {})
        self.rt.sam_cells = 1
        self.frame = self.enterContext(patch.object(perception_python, "public_frame"))
        self.frame.return_value = ("offline", dict(stamp=1., camera="cam"))
        self.worker = self.enterContext(patch.object(perception_python, "run_code"))
        def stage_cell(source, staged, cell):
            cell.mkdir()
            return DEFAULT
        self.worker.side_effect = stage_cell
        self.worker.return_value = dict(waypoints=[{"gripper": "open"}])
        self.api = self.rt.api
        self.pid = self.api(CELL, dict(source=SOURCE))["program_id"]
        self.old = [self.predict(program_id=self.pid)["id"] for _ in range(2)]
        other = self.api(CELL, dict(source="result = {}"))["program_id"]
        self.other = self.predict(program_id=other)["id"]
        self.direct = self.predict(waypoints=[{"gripper": "open"}])["id"]
        self.version = self.rt.review_version()
        for rid in self.old + [self.other, self.direct]:
            self.assertTrue(self.rt.receipt(rid)["feasible"])
            self.assertFalse(self.rt.receipt(rid)["expired"])

    def predict(self, **params):
        return self.api("/ego/predict", dict(skill="move_arms", params=params))

    def check_revocation(self, expected=None):
        self.assertEqual(self.version, self.rt.review_version())
        for rid in self.old:
            self.assertTrue(self.api("/ego/receipt?id="+rid, {})["expired"])
            with self.assertRaisesRegex(ValueError, "stale"):
                self.api("/skill/run", dict(receipt=rid))
        for rid in (self.other, self.direct):
            self.assertFalse(self.rt.receipt(rid)["expired"])
        self.assertEqual(self.rt.python.programs[self.pid][0], SOURCE)
        current = self.predict(program_id=self.pid)
        self.assertEqual(current["feasible"], expected is not None, current)
        if expected is None:
            self.assertNotIn(self.pid, self.rt.programs)
        else:
            self.assertEqual(current["plan"]["waypoints"], [{"gripper": expected}])
            self.assertFalse(self.rt.receipt(current["id"])["expired"])
        self.assertFalse(self.rt.jobs)

    def test_capture_error_revokes_before_capture_and_preserves_source(self):
        def fail_capture(*args):
            self.assertNotIn(self.pid, self.rt.programs)
            self.assertTrue(all(self.rt.receipt(rid)["expired"] for rid in self.old))
            raise RuntimeError("no new frame")
        self.frame.side_effect = fail_capture
        with self.assertRaisesRegex(RuntimeError, "no new frame"):
            self.api(CELL, dict(reuse=self.pid))
        self.check_revocation()
        self.frame.side_effect = None
        self.assertEqual(self.api(CELL, dict(reuse=self.pid))["program_id"], self.pid)
        self.assertEqual(self.worker.call_args.args[0], SOURCE)
        self.check_revocation("open")

    def test_bridge_track_updates_commit_atomically(self):
        self.rt.link._ids = itertools.count(1)
        self.rt.link.version = 0
        row = dict(key="cup", label="cup", center_m=[0, 0, .1], size_m=[.1, .1, .2])
        def publish(*rows):
            snapshot = self.rt.program_snapshot("offline")
            return self.rt.registry.commit(self.rt, rows, "frame", 1., snapshot)
        with self.assertRaises(ValueError):
            publish(row, row)
        self.assertEqual(self.rt.registry.snapshot(self.rt), [])
        self.assertEqual(publish(row)[0]["id"], "e:1")
        self.assertEqual(publish(dict(key="cup", op="lost"))[0]["operation"], "lost")
        self.assertEqual(publish(row)[0]["operation"], "reacquired")

    def test_failed_code(self):
        self.worker.side_effect = ValueError("no detection")
        self.assertFalse(self.api(CELL, dict(reuse=self.pid))["ok"])
        self.check_revocation()

    def test_rejected_measurement_with_waypoints(self):
        self.worker.return_value = dict(ego_updates=[], waypoints=[{"gripper": "close"}])
        self.assertFalse(self.api(CELL, dict(reuse=self.pid))["ok"])
        self.check_revocation()

    def test_missing_waypoints(self):
        self.worker.return_value = {"detections": []}
        self.assertTrue(self.api(CELL, dict(reuse=self.pid))["ok"])
        self.check_revocation()

    def test_empty_waypoints(self):
        self.worker.return_value = {"waypoints": []}
        self.assertTrue(self.api(CELL, dict(reuse=self.pid))["ok"])
        self.check_revocation()

    def test_identical_waypoints_still_revoke_prior_receipts(self):
        self.assertEqual(self.api(CELL, dict(reuse=self.pid))["program_id"], self.pid)
        self.check_revocation("open")

    def test_new_waypoints_replace_old(self):
        self.worker.return_value = dict(waypoints=[{"gripper": "close"}])
        self.assertEqual(self.api(CELL, dict(reuse=self.pid))["program_id"], self.pid)
        self.check_revocation("close")


if __name__ == "__main__":
    unittest.main()
