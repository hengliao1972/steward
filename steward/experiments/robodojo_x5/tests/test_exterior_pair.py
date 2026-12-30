"""Paired wrist depth at standoff. Only past and present sensor snapshots are read."""

from dataclasses import replace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from controller import hang
from controller.features3d import Sample
from controller.relations import Hand
from controller.spatial_engine import Engine, exterior_pair
from controller.spatial_state import Identity, Track
from monitor_budget import arrays

from .archive import read, root, saved


class ExteriorPair(TestCase):
    def setUp(self):
        self.hook = dict(tip=np.zeros(3), axis=np.array([1.0, 0, 0]))
        self.left = Sample("left", "slices", np.array([26.0, 1.0, 0.0]), 32, 5)
        self.right = Sample("right", "slices", np.array([27.0, 3.0, 0.0]), 33, 5)

    def pair(self, *samples):
        return exterior_pair(
            samples,
            "left",
            "right",
            Hand(np.zeros(3), np.eye(3)),
            self.hook,
            np.array([25.0, 0.0, 0.0]),
            np.zeros(3),
        )

    def test_requires_two_valid_views_away_from_tip(self):
        self.assertEqual(len(self.pair(self.left, self.right)), 2)
        self.assertFalse(self.pair(self.left))
        self.assertFalse(self.pair(self.left, self.left))
        self.assertFalse(self.pair(self.left, self.right, self.right))
        for args in [
            dict(method="rim-icp"),
            dict(view="front"),
            dict(width=42),
            dict(sigma=np.nan),
            dict(center=np.array([26, 9, 0])),
        ]:
            self.assertFalse(self.pair(self.left, replace(self.right, **args)))
        self.hook["tip"][0] = 12.0
        self.assertFalse(self.pair(self.left, self.right))

    def test_single_weak_slice_never_initializes_a_track(self):
        t = Track(
            Identity("e", "left", "m", "g", "k"), np.zeros(3), np.array([1.0, 0.0, 0.0]), self.hook
        )
        t.last = 105
        self.assertFalse(t.update([self.left]))
        with self.assertRaisesRegex(RuntimeError, "requires both wrists"):
            t.update([self.left, self.left], exterior_reacquisition=True)
        selected = t.update(self.pair(self.left, self.right), exterior_reacquisition=True)
        self.assertEqual(len(selected), 2)
        self.assertAlmostEqual(t.sigma, 5 / np.sqrt(2))
        self.assertEqual(t.direct, 105)
        self.assertIsNone(t.normal_step)

    def recorded(self, run, end, parked_at):
        d = root / "monitor-03" / run / "layout-09"
        g = next(
            r["path"]
            for r in (read(f) for f in d.glob("?" * 32 + ".json"))
            if r["receipt"]["skill"] == "pick"
        )
        g["points"] = np.array(g["points"])
        mug, hook = g["selection"]["mug"], g["selection"]["hook"]
        p = read(d / "perception.json")
        m, k = arrays(p["mugs"][mug]), arrays(p["hooks"][hook])
        b = saved(d, 0)
        b.binding = (mug, "g", hook)
        b.steady_lift = True
        e = Engine(
            b,
            "right",
            m,
            k,
            *hang.local_frame(m, g),
            None,
            lambda *a, **kw: None,
            confirm_plane=True,
        )
        for path in sorted(d.glob("step-*/spatial.json")):
            step = int(path.parent.name[5:])
            if step > end:
                break
            old = read(path)
            vars(b).update(vars(saved(d, step)))
            if step == parked_at:
                e.parked = True
            result = e.scan(old["phase"])
            yield old, result

    @skipUnless(
        root
        and all((root / "monitor-03" / run / "layout-09").is_dir() for run in ("deep", "realign")),
        "requires paired X5 wrist archives",
    )
    def test_two_recorded_exterior_recoveries(self):
        for run, end in (("deep", 153), ("realign", 147)):
            with self.subTest(run=run), patch("controller.spatial_engine.write_state"):
                for old, result in self.recorded(run, end, end):
                    self.assertEqual(result["exteriorReacquisition"], result["step"] == end)
                self.assertEqual(result["step"], end)
                self.assertEqual(result["exteriorSeed"], "track")
                self.assertEqual(old["accepted"], ["rim-icp"])
                self.assertCountEqual(result["sourceViews"], ["left", "right"])
                self.assertEqual(result["directAgeSteps"], 0)
                self.assertGreater(result["outside_mm"], 18)
                self.assertGreater(result["lateral_mm"], old["lateral_mm"] + 4)

    @skipUnless(
        root and (root / "monitor-03/dual/layout-09").is_dir(), "requires the dual wrist 09 archive"
    )
    def test_contour_recheck_precedes_the_tip_and_requires_both_wrists(self):
        with patch("controller.spatial_engine.write_state"):
            scans = list(self.recorded("dual", 163, 153))
        self.assertEqual(
            [(s["step"], s["exteriorSeed"]) for _, s in scans if s["exteriorReacquisition"]],
            [(158, "track"), (163, "contour")],
        )
        old, new = scans[-1]
        self.assertLess(old["lateral_mm"], 3)
        self.assertGreater(new["lateral_mm"], 10)
        self.assertGreater(new["outside_mm"], 18)
        self.assertCountEqual(new["sourceViews"], ["left", "right"])
        self.assertEqual(new["accepted"], ["slices", "slices"])
        self.assertEqual(new["directAgeSteps"], 0)
