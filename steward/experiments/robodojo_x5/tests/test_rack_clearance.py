"""Separate hook selection from observed obstacles in the private simulator."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
from scipy.spatial.transform import Rotation

from controller import clearance, vision
from controller.device import world
from controller.policy import route

from .archive import read, root, saved


class RackEnvelope(TestCase):
    def setUp(self):
        self.hooks = [dict(tip=np.array([60, 0, 190]), axis=np.array([1, 0, 0.5]), length=60)]
        self.post, self.radii = clearance.shaft_samples(self.hooks)

    def test_keep_short_supported_fragment_without_promoting_to_target(self):
        surface = np.array([[1, 40, 160], [2, 42, 161], [3, 44, 162], [4, 46, 163]])
        background = np.array([[np.nan, 0, 0], [0, 34, 54], [55, 58, 178]])
        env = clearance.observed_rack(self.hooks, np.vstack([surface, background, self.post]))
        np.testing.assert_array_equal(env.points[: len(self.post)], self.post)
        residual = env.points[len(self.post) :]
        self.assertTrue(1 <= len(residual) <= len(surface))
        self.assertTrue(all(any(np.array_equal(r, x) for x in surface) for r in residual))
        self.assertEqual(len(self.hooks), 1)
        self.assertIs(clearance.rack_environment(SimpleNamespace(rack_env=env), self.hooks), env)

    def test_calibrated_housing_covers_side_without_extra_residuals(self):
        P = np.eye(4)
        P[:3, 3] = world([130, -44, 136])
        old = clearance.rack_environment(SimpleNamespace(), self.hooks)
        env = clearance.observed_rack(self.hooks, self.post)
        np.testing.assert_array_equal(old[0], env.points)
        self.assertGreaterEqual(clearance.wrist_clearance(P, old)[2], 2)
        self.assertLess(clearance.wrist_clearance(P, env)[2], 0)

    def test_crossing_detected_between_safe_endpoints(self):
        env = clearance.ObservedRack(np.array([[0, 0, 180]]), np.array([4]))
        path = []
        for y in [-120, 120]:
            P = np.eye(4)
            P[:3, 3] = world([74, y, 125])
            self.assertGreater(min(clearance.wrist_clearance(P, env)), 3)
            path.append(P)
        self.assertLess(min(clearance.swept(path, env)), 0)


@skipUnless(
    root and (root / "monitor-05/raised/layout-09").is_dir(), "requires the rack approach archive"
)
class RecordedObstructions(TestCase):
    def test_reject_both_blocked_targets_from_initial_depth_alone(self):
        d = root / "monitor-05/raised/layout-09"
        b = saved(d, 0)
        old = vision.branches(b)
        b.rack_clearance = True
        hooks = vision.branches(b)
        self.assertEqual(len(old), len(hooks))
        for a, k in zip(old, hooks, strict=True):
            np.testing.assert_array_equal(a["tip"], k["tip"])
        self.assertGreater(len(b.rack_env.points), len(clearance.shaft_samples(old)[0]))
        for start, dispatch in [(138, 18), (185, 24)]:
            snap = saved(d, start)
            t = read(d / f"dispatch-{dispatch:03}.json")["request"]["params"]["targets"][0]
            goal = t["action"]["target_pose"]
            P = np.eye(4)
            P[:3, 3] = goal[:3]
            P[:3, :3] = Rotation.from_quat(goal[3:]).as_matrix()
            route(snap, "right", snap.q["right"], P)
            snap.rack_env = b.rack_env
            self.assertLess(clearance.wrist_clearance(P, b.rack_env)[2], 0)
            with self.assertRaisesRegex(RuntimeError, "wrist near observed rack"):
                route(snap, "right", snap.q["right"], P)
