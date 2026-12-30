"""Historical snapshot and exact receipt contract. No actions or RPC."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controller import joint_plan as jp
from controller import recovery

from .archive import requires_archives, root, saved
from .reach_check import scene


class Joint(unittest.TestCase):
    def test_matching(self):
        graph = dict(a={"1", "2"}, b={"1"}, c={"2", "3"})
        self.assertEqual(jp.coverage(graph, "a", "1"), 1)
        self.assertEqual(jp.coverage(graph, "a", "2"), 2)
        self.assertEqual(jp.coverage(graph, "c", "3"), 2)

    @requires_archives
    def test_snapshot_and_binding(self):
        r = scene(root / "spatial-08/layout-13", 441)
        r.status["mug-2"] = "attempted"
        r.reserved.add("hook-2")
        recovery.refresh(r)
        r.fault = r.lastFailure = None
        b = r.b
        before = {a: (b.q[a].copy(), b.tcp[a].copy()) for a in b.q}
        with tempfile.TemporaryDirectory() as tmp:
            b.out = Path(tmp)
            opts = r.summary()["pickOptions"]
            self.assertTrue(opts)
            self.assertTrue(all(x["hook"] not in r.reserved and x["carryMM"] >= 3 for x in opts))
            self.assertGreaterEqual(len(set(x["yawDeg"] for x in opts)), 2)
            self.assertTrue(all(x["yawDeg"] != -30 or x["side"] != -1 for x in opts))
            with patch("controller.joint_plan.options", side_effect=AssertionError):
                self.assertEqual(opts, r.summary()["pickOptions"])
            one = opts[0]
            target = one["pickTarget"]
            self.assertFalse(r.predict("pick", dict(target=target, arm="left"))["feasible"])
            p = dict(target=target, arm="right")
            rec = r.predict("pick", p)
            self.assertTrue(rec["feasible"])
            json.dumps(rec)
            self.assertEqual(rec["params"], p)
            a, m, g, cost = r.receipts[rec["id"]][1]
            self.assertEqual(
                (m, a, g["yaw"], g["sign"]), ("mug-3", one["arm"], one["yawDeg"], one["side"])
            )
            self.assertEqual(b.step, 441)
            for arm, (q, t) in before.items():
                np.testing.assert_array_equal(b.q[arm], q)
                np.testing.assert_array_equal(b.tcp[arm], t)
            r.holding = (m, a, g)
            r.status[m] = "held"
            r.b = saved(root / "spatial-08/layout-13", 519)
            self.assertEqual(r.summary()["selected"], one)
            self.assertTrue(r.receipt(rec["id"])["expired"])
            # The archive held a different grip. Test binding with synthetic IK
            # at the selected lift, never using it as evidence of execution.
            r.b.q[a] = jp.motion.preview(b, a, jp.motion.moves(a, g))[1]
            cmd = r.predict("hang", dict(arm=a, hook=one["hook"], target=m))
            self.assertTrue(cmd["feasible"], cmd["issues"])
            path = r.receipts[cmd["id"]][1][2]
            np.testing.assert_allclose(g["entry"], path[1][1])
            r.holding = None
            r.status[m] = "table"
            r.b.out = Path(tmp)
            with patch("controller.joint_plan.options", return_value=({}, [])):
                self.assertFalse(r.predict("pick", p)["feasible"])
