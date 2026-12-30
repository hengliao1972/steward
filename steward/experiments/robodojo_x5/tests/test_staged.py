"""Offline actuator and authority tests. All simulated feedback is synthetic."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from controller import ego, hang, stages, stroke
from controller.device import world
from controller.insertion import StrokeBlocked
from controller.parameters import PROPOSED, validate
from controller.servo import Reading


class AxialMove(TestCase):
    def setUp(self):
        pose = np.eye(4)
        pose[:3, 3] = world([4, 0, 0])
        self.b = SimpleNamespace(
            step=100,
            done=False,
            gap={"left": 5.0},
            tcp={"left": pose},
            binding=("mug", "grasp", "hook"),
        )
        hook = dict(axis=np.array([1.0, 0, 0]), tip=np.zeros(3))
        self.engine = SimpleNamespace(
            track=SimpleNamespace(hook=hook), env=(), read=self.read, pivot=Mock()
        )
        self.eye = np.zeros(3)
        self.start = self.read("at-tip")
        self.moves = []
        self.events = []
        self.cmd = dict(
            direction="inward", depthMM=23, preserveGrasp=True, constraints=PROPOSED.copy()
        )
        self.failed_attempts = 0
        self.obstruct = dict(lateralMM=0, rotationErrorDeg=0)

    def read(self, phase):
        b = self.b
        b.spatial = dict(
            step=b.step,
            identity={"grasp_id": "grasp"},
            mode="observed",
            sourceViews=["left"],
            sigmaMM=1,
            directAgeSteps=0,
        )
        return Reading(b.step, self.eye.copy(), -1000 * b.tcp["left"][0, 3], 0, b.gap["left"])

    def move(self, name, pose):
        self.moves.append(name)
        self.b.step += 5
        if name == "thread" and self.moves.count("thread") <= self.failed_attempts:
            raise StrokeBlocked(self.obstruct)
        self.b.tcp["left"] = pose

    def insert(self):
        with patch.object(stroke, "preview"), patch.object(stroke, "swept", return_value=[10]):
            _, report = stroke.insert(
                self.b,
                "left",
                self.engine,
                self.start,
                self.cmd,
                5,
                hang.adjusted,
                self.move,
                lambda path: path,
                lambda name, **kw: self.events.append(name),
                60,
                reference=self.b.tcp["left"],
            )
        return report

    def test_nominal_stroke_has_one_dispatch_and_no_rescan(self):
        self.engine.read = Mock(side_effect=AssertionError("unnecessary rescan"))
        self.assertEqual(self.insert()["axisDepthMM"], 23)
        self.assertEqual(self.moves, ["thread"])
        self.engine.pivot.assert_not_called()

    def test_backoff_and_replan_require_authority(self):
        self.failed_attempts = 1
        self.cmd["constraints"]["allowRotation"] = False
        self.assertEqual(self.insert()["retries"], 1)
        self.assertEqual(self.moves, ["thread", "axial-backoff", "feed", "thread"])
        self.engine.pivot.assert_not_called()
        self.assertEqual(self.events, ["obstructed", "reacquired"])

    def test_retry_bound(self):
        self.failed_attempts = 3
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            self.insert()
        self.assertEqual(self.moves.count("thread"), 3)
        self.assertEqual(self.moves.count("axial-backoff"), 2)
        self.assertEqual(self.engine.pivot.call_count, 2)

    def test_no_implicit_retry(self):
        self.failed_attempts = 1
        del self.cmd["constraints"]
        with self.assertRaisesRegex(RuntimeError, "not authorized"):
            self.insert()
        self.assertEqual(self.moves, ["thread"])

    def test_no_retreat_on_unsafe_or_stale_feedback(self):
        self.failed_attempts = 1
        self.obstruct["lateralMM"] = 9.89
        with self.assertRaisesRegex(RuntimeError, "no validated return"):
            self.insert()
        self.assertEqual(self.moves, ["thread"])
        self.obstruct["lateralMM"] = 0
        self.failed_attempts = 2
        self.engine.read = Mock(return_value=self.start)
        self.start = self.read("at-tip")
        with self.assertRaisesRegex(RuntimeError, "stale wrist"):
            self.insert()
        self.assertEqual(self.moves, ["thread", "thread"])

    def test_unknown_faults_propagate(self):
        self.move = Mock(side_effect=RuntimeError("unconfirmed dispatch"))
        with self.assertRaisesRegex(RuntimeError, "unconfirmed dispatch"):
            self.insert()
        self.move.assert_called_once()
        self.engine.pivot.assert_not_called()

    def test_invalid_motion_parameters(self):
        for changes in (
            dict(extra=True),
            dict(maxRetries=True),
            dict(maxRetries=3),
            dict(maxRetries=1, allowBackoff=False),
            dict(allowRotation=1),
            dict(maintain="free"),
            dict(maxLateralErrorMM=float("nan")),
        ):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                validate("move", dict(self.cmd, constraints=changes))
        with self.assertRaises(RuntimeError):
            validate("move", dict(self.cmd, preserveGrasp=1))
        with self.assertRaises(RuntimeError):
            validate("move", dict(self.cmd, direction="outward"))


class StageAuthority(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        b = SimpleNamespace(
            episode="episode",
            out=Path(temp.name),
            step=50,
            done=False,
            gap={"left": 5},
            state=lambda: dict(steps=50, episode_id="episode", done=False),
            observe=Mock(),
        )
        mug = dict(center=np.zeros(3), rgb=np.zeros(3))
        hook = dict(tip=np.zeros(3))
        with (
            patch.object(ego.vision, "mugs", return_value=[mug]),
            patch.object(ego.vision, "branches", return_value=[hook]),
        ):
            rt = stages.Runtime(b)
        self.rt = rt
        rt.phase = "held"
        rt.grasp_id = "grasp"
        rt.holding = ("mug-1", "left", dict(selection={"hook": "hook-1"}, entry=np.eye(4)))
        rt.bound = dict(target="mug-1", arm="left", hook="hook-1", graspId="grasp")
        self.args = rt.summary()["stageArgs"]

    def test_stale_wrong_and_out_of_order_operands(self):
        rt = self.rt
        for key, value in (
            ("target", "other"),
            ("arm", "right"),
            ("hook", "wrong"),
            ("graspId", "old"),
            ("epoch", False),
        ):
            self.assertFalse(rt.predict("observe", {**self.args, key: value})["feasible"])
        for op in ("hang", "move", "release", "retreat"):
            self.assertFalse(rt.predict(op, self.args)["feasible"])

    def test_observation_invalidates_sibling_without_changing_step(self):
        rt = self.rt
        with (
            patch.object(ego.motion, "place", return_value=([], 2)),
            patch.object(hang, "stages", return_value=iter([dict(phase="observed")])),
        ):
            first, second = [rt.predict("observe", self.args)["id"] for _ in range(2)]
            self.assertEqual(rt.execute(first)["state"], "succeeded")
            self.assertEqual(rt.b.step, 50)
            for key in (first, second):
                with self.assertRaisesRegex(RuntimeError, "invalid receipt"):
                    rt.execute(key)
        self.assertIsNone(rt.authorized)

    def test_release_is_explicit_and_separate(self):
        rt = self.rt
        rt.phase = "through"
        rt.stream = iter([dict(phase="released")])
        rt.b.binding = ("mug-1", "grasp", "hook-1")
        for value in (False, 1, "true", None):
            self.assertFalse(rt.predict("release", dict(self.args, allowRelease=value))["feasible"])
        self.assertFalse(rt.predict("release", self.args)["feasible"])
        self.assertTrue(rt.predict("release", dict(self.args, allowRelease=True))["feasible"])
        rt.authorized = "move"
        with self.assertRaisesRegex(RuntimeError, "preserve grasp"):
            rt.b.check_stage([dict(instance_id="hand.gripper.left", action={})])
        with self.assertRaisesRegex(RuntimeError, "preserve grasp"):
            rt.b.check_stage([dict(instance_id="arm.left", action={"gripper": 1})])
