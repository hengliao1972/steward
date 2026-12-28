import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from controller.clearance import shaft_samples
from controller.features3d import Sample, project, remove_shaft
from controller.hang import local_frame
from controller.relations import Hand, align
from controller.spatial_engine import Engine
from controller.spatial_state import Identity, Track
from controller.witness import camera_plan

from .archive import attempts, requires_archives, root, saved


class Spatial(TestCase):
    def setUp(self):
        self.k = dict(
            tip=np.array([10.0, 0.0, 0.0]), axis=np.array([1.0, 0.0, 0.0]), length=40, radius=3.0
        )
        self.b = SimpleNamespace(
            episode="ep", step=1, gap={"left": 4}, cam={}, tcp={"left": np.eye(4)}
        )
        self.t = Track(
            Identity("ep", "left", "object", "trial", "rod"), np.zeros(3), [1, 0, 0], self.k
        )

    def sample(self, x=0, v="left"):
        return Sample(v, "geometry", np.array([x, 0.0, 0.0]), 25.0, 2.0, np.array([1.0, 0, 0]))

    def update(self, *obs):
        self.b.step += 1
        self.t.begin(self.b)
        self.t.update(obs)

    def test_fusion(self):
        self.update(
            self.sample(), self.sample(1, "right"), self.sample(30, "front"), self.sample(4)
        )
        self.assertEqual(self.t.sources, ["left", "right"])
        self.assertAlmostEqual(self.t.x[0], 0.5)
        self.assertLess(self.t.sigma, 2)

    def test_dropout(self):
        self.update(self.sample())
        self.update(self.sample(80))
        self.assertEqual(self.t.mode, "predicted")
        self.update()
        self.assertEqual(self.t.mode, "lost")
        self.update(self.sample(1))
        self.assertEqual(self.t.mode, "observed")

    def test_stale(self):
        self.update()
        with self.assertRaises(RuntimeError):
            self.t.begin(self.b)
        self.b.episode = "other"
        with self.assertRaises(RuntimeError):
            self.update()

    def test_contacts(self):
        self.update(self.sample())
        self.b.gap["left"] = 45
        with self.assertRaises(RuntimeError):
            self.update()

    def test_propagate(self):
        self.update(self.sample(4))
        self.b.tcp["left"][:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.b.tcp["left"][0, 3] = 0.1
        self.update()
        np.testing.assert_allclose(self.t.state(self.b)["centerMM"][:2], [100, 4])

    def test_pin_exclusion(self):
        p = np.array([[9.0, 0.0, 0.0], [11, 16.0, 0.0], [20, 0.0, 0.0]])
        np.testing.assert_allclose(remove_shaft(p, self.k), p[1:])

    def test_pose(self):
        rng = np.random.default_rng(4)
        for j in range(80):
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            x, c, n, t, u = rng.normal(size=(5, 3))
            out = align(Hand(x, R), c, n, t, u, 25)
            np.testing.assert_allclose(out.world(c), t + 25 * u / np.linalg.norm(u))
            self.assertAlmostEqual(abs(out.R @ n @ u) / (np.linalg.norm(u) * np.linalg.norm(n)), 1)

    @requires_archives
    def test_view(self):
        d = root / "ds08-random/layout-00"
        a, m, g, k, events = next(attempts(d))
        b = saved(d, 88)
        prior, h = local_frame(m, g)
        self.assertIsNotNone(
            camera_plan(
                b, a, k, b.tcp[a][:3, :3] @ np.cross(h, [1.0, 0.0, 0.0]), shaft_samples([k])
            )
        )
        self.assertLess(project(b, "left", k["tip"])["edgePX"], 0)

    @requires_archives
    def test_replay(self):
        d = root / "ds08-random/layout-00"
        a, m, g, k, events = next(attempts(d))
        with tempfile.TemporaryDirectory() as td:
            for step in [124, 130]:
                b = saved(d, step)
                b.binding = ("mug", "receipt", "hook")
                b.out = b.dir = Path(td)
                if step == 124:
                    engine = Engine(b, a, m, k, *local_frame(m, g), None, None)
                engine.b = b
                r = engine.scan("test", ["left"])
                self.assertEqual(r["mode"], "observed")
            self.assertLess(r["lateral_mm"], 1.0)
            self.assertGreater(r["openingMM"], 30)

    def test_constraints(self):
        from controller.relations import pin_plane, residual, widest_point

        x, y, z = np.eye(3)
        np.testing.assert_allclose(residual("point", x, y), y - x)
        np.testing.assert_allclose(residual("axis", x, y, y), -x)
        np.testing.assert_allclose(residual("plane", x, y, y), y)
        np.testing.assert_allclose(residual("inside", 3 * x, x, bounds=[1, 1, 1]), -x)
        np.testing.assert_allclose(residual("clearance", 2 * y, y, radius=3), 2 * y)
        self.assertEqual(residual("parallel", x, -x), 0)
        self.assertEqual(residual("perpendicular", x, y), 0)
        self.assertIsNone(pin_plane(x, y, z, x, 4, 20, 1)["approxMarginMM"])
        self.assertAlmostEqual(pin_plane(x, x, z, x, 4, 20, 1)["approxMarginMM"], 5)
        aperture = np.zeros((12, 12), bool)
        aperture[1:10, 3:10] = True
        self.assertEqual(widest_point(aperture, 1, 2)["pixel"], [6, 5])

    def test_reacquire(self):
        self.update(self.sample())
        self.update()
        self.update()
        self.update(self.sample(12))
        self.assertEqual(self.t.mode, "lost")
        self.update(self.sample(12), self.sample(13, "front"))
        self.assertEqual(self.t.mode, "observed")
        self.assertAlmostEqual(self.t.x[0], 12.5)

    def test_invalid_measurement(self):
        s = self.sample()
        s.sigma = 0
        self.update(s, self.sample(np.nan))
        self.assertEqual(self.t.mode, "lost")

    def test_camera_change(self):
        self.update(self.sample())
        self.b.step += 20
        self.update(self.sample(30))
        self.assertEqual(self.t.mode, "lost")

    def test_icp(self):
        from controller.features3d import register

        rng = np.random.default_rng(21)
        rim = rng.normal(0, 10, (200, 3))
        self.assertIsNone(register(rim, rim + [100, 0, 0], np.zeros(3)))
        self.assertIsNone(register(rim, rim[:4], np.zeros(3)))
        np.testing.assert_allclose(
            register(rim, rim + [1, 0, 0], np.zeros(3)), [1, 0, 0], atol=0.01
        )

    @requires_archives
    def test_occluded_tip_replay(self):
        from .check_replay import compare

        for i in [0, 21]:
            rows = compare(root / f"spatial-01/layout-{i:02}")
            self.assertTrue(
                any(len(r["sourceViews"]) == 2 and r["phase"] == "observer" for r in rows)
            )
            self.assertEqual(rows[-1]["oldMode"], "predicted")
            self.assertEqual(rows[-1]["accepted"], ["rim-icp"])
            self.assertGreater(rows[-1]["directAgeSteps"], 0)
            self.assertLessEqual(rows[-1]["directAgeSteps"], 14)

    @requires_archives
    def test_project_unproject(self):
        b = saved(root / "spatial-01/layout-00", 106)
        for v in ("left", "right", "front"):
            c = b.cloud(v)
            for y, x in np.argwhere(np.isfinite(c).all(axis=2))[::40000]:
                np.testing.assert_allclose(project(b, v, c[y, x])["uv"], [x, y], atol=0.01)

    @requires_archives
    def test_outward_cleanup(self):
        from controller.recovery import paths

        from .archive import read

        for i, step in [(0, 139), (21, 142)]:
            d = root / f"spatial-01/layout-{i:02}"
            a, m, g, k, _ = next(attempts(d))
            b = saved(d, step)
            hooks = [
                {key: np.array(z) for key, z in v.items()}
                for v in read(d / "perception.json")["hooks"].values()
            ]
            before, after, margin = paths(b, a, "unseen", g, hooks, k)
            delta = before[0][1][:3, 3] - b.tcp[a][:3, 3]
            self.assertGreaterEqual(margin, 3)
            self.assertGreater(delta @ k["axis"], 0)
            self.assertLess(np.linalg.norm(np.cross(k["axis"], delta)), 1e-6)
            self.assertEqual(before[-1][0], "lower")

    @requires_archives
    def test_trajectory_pivot(self):
        from controller.hang import adjusted, withdrawal

        from .archive import read

        d = root / "spatial-01/layout-00"
        a, m, g, k, _ = next(attempts(d))
        b = saved(d, 123)
        hooks = [
            {key: np.array(z) for key, z in v.items()}
            for v in read(d / "perception.json")["hooks"].values()
        ]
        env = shaft_samples(hooks)
        with tempfile.TemporaryDirectory() as tmp:
            b.binding = ("mug", "receipt", "hook")
            b.out = b.dir = Path(tmp)
            engine = Engine(b, a, m, k, *local_frame(m, g), env, lambda *a, **kw: None)
            r = engine.scan("entry")
            moves = []
            engine.surveyed = True  # Snapshot taken after the observer returned.
            engine.pivot(
                b.tcp[a], adjusted, lambda p: withdrawal(b, a, p, env), lambda n, T: moves.append(T)
            )
            self.assertEqual(len(moves), 1)
            T = moves[0]
            self.assertLess(
                np.linalg.norm(
                    1000 * (T[:3, 3] - b.tcp[a][:3, 3])
                    + (T[:3, :3] - b.tcp[a][:3, :3]) @ r["centerTCP"]
                ),
                0.03,
            )
            self.assertGreater(
                abs((T[:3, :3] @ engine.track.x[3:6]) @ r["axis"]), abs(r["normal"] @ r["axis"])
            )

    @requires_archives
    def test_observer_holds(self):
        from unittest.mock import patch

        from controller.hang import adjusted
        from controller.witness import check_cooperation

        from .archive import read

        d = root / "spatial-01/layout-05"
        a, m, g, k, e = list(attempts(d))[1]
        hooks = [
            {key: np.array(z) for key, z in v.items()}
            for v in read(d / "perception.json")["hooks"].values()
        ]
        env = shaft_samples(hooks)
        with tempfile.TemporaryDirectory() as tmp:
            b = saved(d, 295)
            b.binding = ("mug", "receipt", "hook")
            b.out = b.dir = Path(tmp)
            engine = Engine(b, a, m, k, *local_frame(m, g), env, lambda *a, **kw: None)
            other = engine.other
            r = engine.scan("entry")
            self.assertEqual(r["mode"], "lost")

            def advance(b, arm, name, T):
                step = {"observe-loop": 310, "observer-return": 325}[name]
                b.__dict__.update(vars(saved(d, step)))
                b.out = b.dir = Path(tmp)

            with patch("controller.witness.action", side_effect=advance):
                engine.inspect()
                self.assertIsNotNone(engine.parked)
                self.assertEqual(engine.track.sources, [other])
                center = adjusted(b.tcp[a], k, engine.track.x[:3])[0][1]
                self.assertGreater(check_cooperation(b, a, center), 220)
                engine.return_observer()
                self.assertEqual(b.step, 325)
                self.assertIsNone(engine.parked)

    @requires_archives
    def test_close_staging(self):
        from .restage_check import check_plan

        r = check_plan()
        self.assertFalse(r["executed"])
        self.assertAlmostEqual(r["estimatedOutsideMM"] + r["outwardMM"], 29)
        self.assertLess(r["lateralMotionMM"], 1e-6)
        self.assertEqual(r["rotationChange"], 0.0)

    @requires_archives
    def test_no_prediction_for_staging(self):
        from controller.recovery import AttemptFailed
        from controller.servo import restage

        from .restage_check import fixture

        b, a, k, env, z = fixture()
        b.spatial["mode"] = "predicted"
        with self.assertRaises(AttemptFailed):
            restage(b, a, k, env, z, None, None, None)

    @requires_archives
    def test_restage_needs_new_image(self):
        from dataclasses import replace

        from controller.recovery import AttemptFailed
        from controller.servo import restage

        from .restage_check import fixture

        b, a, k, env, z = fixture()

        def move(stage, P):
            b.step += 5
            b.spatial.update(step=b.step, mode="lost")

        with self.assertRaises(AttemptFailed):
            restage(
                b,
                a,
                k,
                env,
                z,
                lambda _: replace(z, step=b.step, travel=-29),
                move,
                lambda *a, **kw: None,
            )

    def test_sightline(self):
        from controller.device import world
        from controller.witness import sightline

        a = world([0, 0, 100])
        t = world([100, 0, 100])
        for y in [0, 20]:
            env = (np.array([[40, y, 100], [99, 0, 100], [200, 0, 100]]), np.array([5.0, 5.0, 5.0]))
            self.assertAlmostEqual(sightline(a, t, env), y - 5)

    @requires_archives
    def test_short_lift_has_onward_path(self):
        from .reach_check import probe

        for step, expected in [(214, ["hook-2", "hook-4"]), (427, ["hook-4"])]:
            r = probe(step)
            self.assertEqual(r["plan"]["lift"]["mm"], 86)
            choices = r["plan"]["reach"]
            self.assertEqual(choices["mug-2"]["hooks"], expected)
            self.assertFalse(set(r["reserved"]).intersection(expected))
            if step == 214:
                self.assertEqual(choices["mug-3"]["hooks"], ["hook-2"])

    @requires_archives
    def test_nominal_grasp_unchanged(self):
        from .reach_check import scene

        r = scene(root / "spatial-03/layout-00", 0)
        plan = r.predict("pick", dict(target="mug-1", arm="left"))
        self.assertTrue(plan["feasible"])
        self.assertNotIn("reach", plan["plan"])
        _, _, g, _ = r.receipts[plan["id"]][1]
        self.assertAlmostEqual(g["points"][2][2] - g["points"][1][2], 114.0)

    @requires_archives
    def test_preposition_for_blocked_wrist(self):
        from controller.hang import adjusted
        from controller.witness import staging_plan

        from .archive import read

        d = root / "spatial-04/layout-00"
        a, m, g, k, events = list(attempts(d))[1]
        hooks = [
            {key: np.array(z) for key, z in v.items()}
            for v in read(d / "perception.json")["hooks"].values()
        ]
        env = shaft_samples(hooks)
        receipt = next(
            z
            for z in (read(p) for p in d.glob("?" * 32 + ".json"))
            if z["receipt"]["version"] == 293
        )
        P = np.array(receipt["path"][1][1])
        b = saved(d, 296)
        eye, h = local_frame(m, g)
        plan = staging_plan(
            b, a, k, eye, np.cross(h, [1.0, 0.0, 0.0]), P, [Q for _, Q in adjusted(P, k, eye)], env
        )
        self.assertIsNotNone(plan)
        self.assertGreater(plan["details"]["minCooperativeMM"], 220)
        self.assertLess(np.linalg.norm(P[:3, 3] - plan["home"][:3, 3]), 0.16)
        np.testing.assert_allclose(b.tcp["left"], plan["home"])
