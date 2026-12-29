"""Only a separate authorized request may move the observer at a paused grasp."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from controller import ego, stages
from controller.assistance import Assistance, NeedView


class Handoff(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        b = SimpleNamespace(
            step=100,
            episode="e",
            done=False,
            gap={"left": 4, "right": 80},
            out=Path(tmp.name),
            binding=("mug-1", "g", "hook-1"),
        )
        b.state = lambda: dict(episode_id="e", steps=b.step, done=False)
        with (
            patch.object(
                ego.vision, "mugs", return_value=[dict(center=np.zeros(3), rgb=np.zeros(3))]
            ),
            patch.object(ego.vision, "branches", return_value=[dict(tip=np.zeros(3))]),
        ):
            rt = stages.Runtime(b, assisted=True)
        self.rt = rt
        rt.phase = "needs_assistance"
        rt.bound = dict(target="mug-1", hook="hook-1", arm="left", graspId="g")
        rt.grasp_id = "g"
        rt.holding = ("mug-1", "left", dict(selection={"hook": "hook-1"}))
        rt.help = Assistance()
        rt.help.request = dict(id="req", observerArm="right", poseStep=100)
        rt.stream = Mock()
        rt.stream.send.return_value = dict(phase="observed")
        self.args = rt.summary()["stageArgs"]

    def test_binding_and_expiry(self):
        rt = self.rt
        self.assertIn("assist", rt.body["skills"])
        for name, value in [
            ("observerArm", "left"),
            ("requestId", "stale"),
            ("graspId", "other"),
            ("epoch", 2),
            ("allowRelease", True),
        ]:
            self.assertFalse(rt.predict("assist", dict(self.args, **{name: value}))["feasible"])
        for name in ("align", "move", "observe", "release", "retreat"):
            self.assertFalse(rt.predict(name, self.args)["feasible"])
        first, second = [rt.predict("assist", self.args)["id"] for _ in range(2)]
        rt.stream.send.assert_not_called()
        self.assertEqual(rt.execute(first)["state"], "succeeded")
        self.assertEqual(rt.summary()["nextOp"], "align")
        self.assertFalse(rt.summary()["releasePermitted"])
        for key in (first, second):
            with self.assertRaisesRegex(RuntimeError, "invalid receipt"):
                rt.execute(key)
        rt.stream.send.assert_called_once_with(self.args)

    def test_expired_pose_or_busy_observer(self):
        rt = self.rt
        key = rt.predict("assist", self.args)["id"]
        rt.b.step += 1
        self.assertTrue(rt.receipt(key)["expired"])
        self.assertFalse(rt.predict("assist", self.args)["feasible"])
        rt.b.step -= 1
        rt.b.gap["right"] = 2
        self.assertFalse(rt.predict("assist", self.args)["feasible"])

    def test_no_gripper_or_held_motion(self):
        rt = self.rt
        legal = dict(instance_id="arm.right", capability="move_eef", action={})
        with self.assertRaises(RuntimeError):
            rt.check_stage([legal])
        rt.authorized = "assist"
        rt.check_stage([legal])
        for bad in [
            dict(instance_id="arm.left"),
            dict(instance_id="hand.gripper.right"),
            dict(action={"gripper": 0}),
            dict(capability="return_home"),
        ]:
            with self.assertRaises(RuntimeError):
                rt.check_stage([dict(legal, **bad)])

    def test_failure_never_grants_motion(self):
        rt = self.rt
        rt.stream.send.side_effect = RuntimeError("no independent plane")
        with patch.object(stages.traceback, "print_exc"):
            job = rt.execute(rt.predict("assist", self.args)["id"])
        self.assertEqual(job["state"], "failed")
        self.assertIsNone(rt.summary()["nextOp"])
        self.assertFalse(rt.summary()["releasePermitted"])
        self.assertIsNone(rt.authorized)

    def test_early_request_and_safe_retreat(self):
        b = self.rt.b
        engine = SimpleNamespace(a="left", other="right", b=b, log=Mock(), parked=None)
        b.spatial = dict(
            step=b.step,
            mode="observed",
            sourceViews=["left"],
            normalAgeSteps=43,
            sigmaMM=1.5,
            lateral_mm=1,
            outside_mm=10,
        )
        help = Assistance()
        self.assertTrue(help.approach(engine, {"advanceMM": 4}))
        self.assertEqual(help.request["request"], "measure_orientation")
        with self.assertRaisesRegex(RuntimeError, "unavailable recovery pose"):
            help.prepare(engine)
        another = Assistance()
        another.blocked(
            engine,
            dict(maxRetries=2, maxLateralErrorMM=3),
            dict(lateralMM=1, plannedMM=26, advanceMM=2),
            30,
        )
        self.assertIsNone(another.request)
        b.step = 120
        b.spatial.update(step=120, outside_mm=23)
        with self.assertRaises(NeedView):
            another.backed_off(engine)
        self.assertEqual(another.request["step"], 120)

    def test_stop_on_unavailable_view(self):
        b = self.rt.b
        engine = SimpleNamespace(a="left", other="right", b=b, log=Mock(), parked=None)
        b.spatial = dict(
            step=b.step,
            mode="lost",
            sourceViews=[],
            normalAgeSteps=None,
            sigmaMM=8,
            lateral_mm=1,
            outside_mm=40,
        )
        for key, value in [("parked", True), ("parked", None)]:
            setattr(engine, key, value)
            if not value:
                b.step = 700
                b.spatial["step"] = 700
            with self.assertRaises(RuntimeError):
                Assistance().lost(engine)

    def test_observation_failure_distinguishes_grip_from_pose(self):
        from scipy.spatial.transform import Rotation

        from controller.witness import check_hold

        b = self.rt.b
        before = np.eye(4)
        b.tcp = {"left": before.copy()}
        b.tcp["left"][0, 3] = 1e-6
        b.gap["left"] = 0.81
        with self.assertRaisesRegex(RuntimeError, "grip lost"):
            check_hold(b, "left", before, 1.86)
        b.gap["left"] = 4
        with self.assertRaisesRegex(RuntimeError, "grip changed"):
            check_hold(b, "left", before, 1.86)
        check_hold(b, "left", before, 4)
        b.tcp["left"][0, 3] = 0.004
        with self.assertRaisesRegex(RuntimeError, "translated"):
            check_hold(b, "left", before, 4)
        b.tcp["left"][:3, 3] = 0
        b.tcp["left"][:3, :3] = Rotation.from_euler("z", 3, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "rotated"):
            check_hold(b, "left", before, 4)

    def test_orientation_requires_fresh_observer_participation(self):
        from controller import assistance

        b = self.rt.b
        b.q = {"left": np.zeros(6), "right": np.zeros(6)}
        b.tcp = {"left": np.eye(4), "right": np.eye(4)}
        engine = SimpleNamespace(
            a="left",
            other="right",
            b=b,
            log=Mock(),
            parked=None,
            env=None,
            track=SimpleNamespace(hook={}, x=np.zeros(7)),
        )

        def move(*args):
            b.step += 4

        def watch(*args, **kwargs):
            b.step += 12
            if args[6]("right"):
                return Mock()

        def scan(phase):
            b.spatial = dict(
                step=b.step,
                identity=dict(grasp_id=b.binding[1]),
                mode="observed",
                directAgeSteps=0,
                sourceViews=["left"],
                sigmaMM=1.4,
                lateral_mm=1.2,
                outside_mm=22,
                axisAngleDeg=20,
                normalAgeSteps=age,
                planeEvidence=dict(confirmed=views),
            )
            return b.spatial

        engine.scan = scan
        for views, age, valid in [
            (["left"], 0, False),
            (["right"], 20, False),
            (["right", "front"], 0, True),
        ]:
            aid = Assistance()
            aid.request = dict(id="req", request="measure_orientation", poseStep=b.step)
            aid.plan = (np.eye(4), dict(steps=24))
            aid.normal = aid.focus = np.array([1, 0, 0])
            with (
                patch.object(assistance.witness, "watch", side_effect=watch),
                patch.object(assistance.witness, "check_path", return_value=(np.zeros(6), 5, 1)),
                patch.object(assistance, "action", side_effect=move) as dispatch,
            ):
                if valid:
                    reading, result = aid.inspect(engine, self.args)
                    self.assertEqual(result["phase"], "observed")
                    self.assertEqual(reading.step, b.step)
                    self.assertIsNone(aid.request)
                    dispatch.assert_not_called()
                else:
                    with self.assertRaisesRegex(RuntimeError, "fresh evidence"):
                        aid.inspect(engine, self.args)
                    self.assertEqual(dispatch.call_count, 1)
                with self.assertRaisesRegex(RuntimeError, "stale observation request"):
                    aid.inspect(engine, self.args)

    def test_fault_inside_explicit_survey_issues_no_return_command(self):
        from controller import witness

        b = self.rt.b
        b.q = {"left": np.zeros(6), "right": np.zeros(6)}
        b.tcp = {"left": np.eye(4), "right": np.eye(4)}
        failure = Mock(side_effect=RuntimeError("bad feedback"))
        with patch.object(witness, "action") as action, patch.object(witness, "check_path"):
            with self.assertRaisesRegex(RuntimeError, "bad feedback"):
                witness.watch(
                    b,
                    "left",
                    {},
                    np.zeros(3),
                    (),
                    Mock(),
                    failure,
                    focus=np.zeros(3),
                    prepared=(np.eye(4), dict(steps=20)),
                )
            self.assertEqual(action.call_count, 1)
            self.assertEqual(action.call_args.args[1:3], ("right", "observe-loop"))
