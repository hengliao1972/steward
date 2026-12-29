"""Grasp geometry and reach checks at the planning boundary."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np

from controller import joint_plan
from controller.policy import Task, candidates
from monitor_budget import arrays

from .archive import read, root, saved


class SteadyLift(TestCase):
    def test_geometry_is_opt_in_and_height_limited(self):
        b = SimpleNamespace(tcp={"left": np.eye(4)})
        task = Task(arm="left", target="rim")
        for height in (55.0, 76.0, 94.0):
            m = dict(
                center=np.array([0.0, 0.0, height]), radius=32.0, handle_dir=np.array([1.0, 0.0])
            )
            for flag in (False, True):
                b.steady_lift = flag
                plans = list(candidates(b, task, m))
                self.assertTrue(plans)
                for plan in plans:
                    pre, down, high = plan["points"]
                    self.assertAlmostEqual(
                        height - down[2], min(36, 0.48 * height) if flag else min(28, 0.4 * height)
                    )
                    self.assertAlmostEqual(np.linalg.norm(down[:2]), 30 if flag else 28)
                    np.testing.assert_allclose(pre - down, [0, 0, 90])
                    np.testing.assert_allclose(high - down, [0, 0, 114])
                    self.assertGreater(down[2], height / 2)

    @skipUnless(root and (root / "monitor-02/first/layout-09").is_dir(), "requires 09 archive")
    def test_grasp_and_onward_path_share_contact_frame(self):
        d = root / "monitor-02/first/layout-09"
        b = saved(d, 0)
        b.steady_lift = True
        p = read(d / "perception.json")
        m = arrays(p["mugs"]["mug-3"])
        hooks = {k: arrays(v) for k, v in p["hooks"].items()}
        found, _ = joint_plan.search(b, "cup", m, hooks, hooks)
        self.assertTrue(found)
        for meta, g, cost, entry in found:
            self.assertAlmostEqual(m["center"][2] - g["points"][1][2], 36.0)
            self.assertGreaterEqual(meta["carryMM"], 3)
            self.assertTrue(np.isfinite(entry).all())
