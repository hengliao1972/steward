"""Queue health is scoped to the logical role that the current collection needs."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import experiment96 as exp
import rpc96


class LaneHealth(unittest.TestCase):
    def test_vanished_supervisor_overrides_stale_log_unless_drained(self):
        with TemporaryDirectory() as root, chdir(root), patch.object(rpc96, "lookup", return_value={}):
            for name in ("queue", "active", "runs"):
                Path(name).mkdir()
            Path("lane-1.lock").touch()
            Path("lane-1.log").write_text("running job")
            Path("lane-2.lock").touch()
            Path("lane-2.pid").write_text("2")
            with patch.object(rpc96.telemetry, "child_alive", return_value=True):
                status = rpc96.snapshot()
                self.assertEqual(status["lanes"], {"1": "paused", "2": "waiting"})
                self.assertEqual(status["lost_lanes"], ["1"])
                Path("DRAIN").touch()
                self.assertEqual(rpc96.snapshot()["lost_lanes"], [])

    def test_stalled_pending_role_reports_error_after_grace(self):
        key = next(k for k in exp.panel if k[0] == "robotwin")
        tag = exp.basename("base", key)
        stalled = dict(lost_lanes=["1"], lanes={"1": "paused"}, pending=[tag], runs=[])
        with (patch.object(exp, "latest", return_value={"robotwin": stalled}),
              patch.object(exp, "note"), patch.object(exp, "call") as submit,
              patch.object(exp.time, "sleep"), patch.object(exp.time, "monotonic", side_effect=[0, 179, 180])):
            with self.assertRaisesRegex(RuntimeError, "no live supervisor"):
                exp.collect(1, {"base": exp.base}, [key], "check")
            submit.assert_not_called()
