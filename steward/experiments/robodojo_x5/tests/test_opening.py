"""Transport can distort a single depth slice without changing the rigid opening."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np

from controller.device import world
from controller.features3d import Sample
from controller.hang import local_frame
from controller.opening import OpeningCheck
from controller.spatial_engine import Engine
from controller.vision import branches

from .archive import read, root, saved


def reading(width, method="wrist", view="right"):
    return Sample(view, method, np.array([42.0, 0.0, 0.0]), width, 2.3)


class ConfirmWidth(TestCase):
    def setUp(self):
        tcp = np.eye(4)
        tcp[:3, 3] = world([0, 0, 0])
        self.b = SimpleNamespace(step=41, tcp={"right": tcp})
        self.t = SimpleNamespace(
            arm="right",
            last=5,
            gap=6.0,
            hook=dict(tip=np.zeros(3), axis=np.array([1, 0, 0])),
            mode="lost",
            direct=24,
        )
        self.check = OpeningCheck()
        self.check.remember(self.t, "grasp", [reading(30)])
        self.t.last = 24
        self.check.remember(self.t, "entry", [reading(15)])
        self.samples = [reading(32), reading(32, "geometry")]

    def first(self):
        self.assertIsNone(self.check.confirm(self.b, self.t, "observer", self.samples))
        self.b.step += 15

    def test_two_times_one_view_once(self):
        self.first()
        r = self.check.confirm(self.b, self.t, "observer-return", self.samples)
        self.assertEqual(r[1]["steps"], [5, 24, 41, 56])
        self.assertIs(self.samples[0], r[0])
        self.assertIsNone(self.check.confirm(self.b, self.t, "observer-return", self.samples))

    def test_no_recheck_during_insertion(self):
        self.first()
        self.assertIsNone(self.check.confirm(self.b, self.t, "at-tip", self.samples))

    def test_no_recheck_after_hand_motion_or_changed_gap(self):
        for move, gap in [(0.002, 6.0), (0, 6.6)]:
            self.first()
            self.b.tcp["right"][0, 3] = move
            self.t.gap = gap
            self.assertIsNone(self.check.confirm(self.b, self.t, "observer-return", self.samples))
            self.setUp()

    def test_disagreement_missing_or_stale(self):
        for samples in [
            [reading(32)],
            [reading(32), reading(23, "geometry")],
            self.samples + [reading(23, "contour", "front")],
            [reading(40), reading(40, "geometry")],
        ]:
            self.first()
            self.assertIsNone(self.check.confirm(self.b, self.t, "observer-return", samples))
            self.b.step = 41
        self.first()
        self.b.step += 8
        self.assertIsNone(self.check.confirm(self.b, self.t, "observer-return", self.samples))

    def test_no_recheck_near_pin(self):
        self.first()
        self.t.hook["tip"][0] = 28
        self.assertIsNone(self.check.confirm(self.b, self.t, "observer-return", self.samples))


@skipUnless(
    root and (root / "monitor-06/shield/layout-09").is_dir(), "requires the post-transport archive"
)
class OpeningReplay(TestCase):
    def test_metal_mug_needs_second_fresh_measurement(self):
        from monitor_budget import arrays

        d = root / "monitor-06/shield/layout-09"
        b = saved(d, 0)
        b.rack_clearance = b.confirm_opening = b.track_grasp = b.steady_lift = True
        branches(b)
        picks = [
            read(f) for f in d.glob("?" * 32 + ".json") if read(f)["receipt"]["skill"] == "pick"
        ]
        g = sorted(picks, key=lambda j: j["receipt"]["version"])[1]["path"]
        g["points"] = np.array(g["points"])
        s = g["selection"]
        per = read(d / "perception.json")
        m = arrays(per["mugs"][s["mug"]])
        k = arrays(per["hooks"][s["hook"]])
        prior, h = local_frame(m, g)
        b.binding = (s["mug"], "archived", s["hook"])
        with TemporaryDirectory() as td:
            b.out = Path(td)
            engine = Engine(
                b,
                s["arm"],
                m,
                k,
                prior,
                h,
                b.rack_env,
                lambda *args, **kw: None,
                confirm_plane=True,
            )
            for step in (306, 325, 340, 356):
                vars(b).update(vars(saved(d, step)))
                before = read(b.dir / "spatial.json")
                b.dir = b.out
                state = engine.scan(before["phase"])
                if step != 356:
                    self.assertNotIn("openingRecheck", state)
                    self.assertEqual(state["mode"], before["mode"])
            self.assertEqual(before["mode"], "lost")
            self.assertEqual(state["mode"], "observed")
            self.assertEqual(state["directAgeSteps"], 0)
            self.assertEqual(state["sourceViews"], ["right"])
            self.assertEqual(state["openingRecheck"]["steps"], [306, 325, 340, 356])
            self.assertAlmostEqual(state["openingMM"], 32.6, places=1)
