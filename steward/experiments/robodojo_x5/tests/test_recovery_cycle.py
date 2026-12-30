"""Synthetic obstruction. Exercise the staged generator without XR or model calls."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from controller import assistance, hang, stroke, witness
from controller.device import world
from controller.feedback import TipStall
from controller.insertion import StrokeBlocked
from controller.parameters import PROPOSED
from controller.servo import Reading


class RecoveryCycle(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        p = np.eye(4)
        p[:3, 3] = world([29, 0, 0])
        home = p.copy()
        home[1, 3] += 0.45
        self.b = b = SimpleNamespace(
            out=Path(stack.enter_context(TemporaryDirectory())),
            step=100,
            done=False,
            gap={"left": 5.0, "right": 85.0},
            tcp={"left": p, "right": home},
            q={"right": np.zeros(6)},
            binding=("cup", "grasp", "hook"),
        )
        hook = dict(tip=np.zeros(3), axis=np.array([1.0, 0, 0]), length=70)
        eye = np.zeros(3)
        radial = np.array([0.0, 0, 1])
        self.commands = []
        self.confirm_at = 2
        self.views = 0
        self.at_tip_error = 0
        self.stall = False
        self.stale = False

        def read(phase):
            observing = phase == "observer"
            if observing:
                self.views += 1
            confirmed = observing and self.views >= self.confirm_at
            engine.track.last = b.step
            b.spatial = dict(
                phase=phase,
                graspPose={"used": True},
                step=b.step,
                identity={"grasp_id": "grasp"},
                mode="observed",
                sourceViews=["left", "right"] if observing else ["left"],
                sigmaMM=1,
                directAgeSteps=0,
                normalAgeSteps=0 if confirmed else 35,
                planeEvidence={"confirmed": ["right"] if confirmed else []},
                outside_mm=1000 * b.tcp["left"][0, 3],
                lateral_mm=self.at_tip_error if phase == "at-tip" else 0,
                axisAngleDeg=4,
            )
            return Reading(
                b.step, eye.copy(), -b.spatial["outside_mm"], b.spatial["lateral_mm"], b.gap["left"]
            )

        def scan(phase):
            read(phase)
            if self.stale and phase == "observer":
                b.spatial["step"] -= 1
            return b.spatial

        def action(body, arm, name, pose=None, grip=None):
            self.commands.append((arm, name))
            b.step += 5
            if self.stall and name == "guarded-tip":
                raise TipStall(
                    dict(
                        step=b.step,
                        fromStep=b.step - 5,
                        plannedMM=11,
                        advanceMM=-0.4,
                        positionErrorMM=11.5,
                        lateralMM=0.5,
                    )
                )
            if name == "thread" and self.commands.count(("left", "thread")) == 1:
                raise StrokeBlocked(
                    dict(lateralMM=0, rotationErrorDeg=0, plannedMM=27, advanceMM=0)
                )
            if pose is not None:
                b.tcp[arm] = pose.copy()
            if grip is not None:
                b.gap[arm] = 45

        engine = SimpleNamespace(
            b=b,
            a="left",
            other="right",
            parked=None,
            surveyed=False,
            env=(),
            track=SimpleNamespace(hook=hook, x=np.r_[eye, 1.0, 0.0, 0.0]),
            h=radial,
            read=read,
            scan=scan,
            pivot=lambda ref, *args: ref,
            log=Mock(),
        )

        self.engine = engine

        def stub(module, key, value=None):
            return stack.enter_context(patch.object(module, key, return_value=value))

        for mod in (hang, witness, assistance):
            stack.enter_context(patch.object(mod, "action", side_effect=action))
        stub(hang, "Engine", engine)
        stub(hang, "local_frame", (eye, radial))
        stub(hang, "staging_plan")
        stub(hang.carry, "staging", (p, {}))
        stub(hang, "check_cooperation", 40)
        stack.enter_context(
            patch.object(hang, "withdrawal", side_effect=lambda b, a, path, env: (path, 0, 10))
        )
        stub(stroke, "preview")
        stub(stroke, "swept", [20])
        stub(witness, "camera_plan", (home, dict(steps=15)))
        stub(witness, "check_path", (np.zeros(6), 6, 20))
        self.helper = assistance.Assistance()
        self.stream = hang.stages(
            b, "left", {}, {}, hook, [("raise", p), ("align", p)], [hook], assistance=self.helper
        )
        self.addCleanup(self.stream.close)
        self.align = dict(standoffMM=29, maxTurnDeg=5)
        self.move = dict(direction="inward", depthMM=23, constraints=PROPOSED.copy())

    def request(self):
        self.assertEqual(next(self.stream)["phase"], "observed")
        self.assertEqual(self.stream.send(self.align)["phase"], "aligned")
        pause = self.stream.send(self.move)
        self.assertEqual(pause["phase"], "needs_assistance")
        self.assertEqual(self.commands[-2:], [("left", "thread"), ("left", "axial-backoff")])
        self.assertAlmostEqual(self.b.tcp["left"][0, 3], 0.023)
        req = pause["assistance"]
        self.assertEqual(req["request"], "measure_orientation")
        self.assertEqual(req["poseStep"], self.b.step)
        return dict(requestId=req["id"], observerArm="right")

    def test_backoff_two_views_realign_then_new_stroke(self):
        cmd = self.request()
        result = self.stream.send(cmd)
        self.assertEqual(result["phase"], "observed")
        self.assertEqual(result["plane"]["confirmed"], ["right"])
        self.assertEqual(
            self.commands[-2:], [("right", "observe-loop"), ("right", "observer-baseline")]
        )
        self.assertEqual(self.stream.send(self.align)["phase"], "aligned")
        self.assertEqual(self.commands.count(("left", "thread")), 1)
        self.assertEqual(self.stream.send(self.move)["phase"], "through")
        self.assertEqual(self.commands.count(("left", "thread")), 2)
        self.assertNotIn(("left", "release"), self.commands)
        self.assertEqual(next(self.stream)["phase"], "released")

    def test_center_without_orientation_cannot_resume(self):
        self.confirm_at = 3
        cmd = self.request()
        with self.assertRaisesRegex(RuntimeError, "independent view"):
            self.stream.send(cmd)
        self.assertEqual(self.views, 2)
        self.assertEqual(self.commands.count(("left", "thread")), 1)
        self.assertNotIn(("left", "release"), self.commands)

    def test_observer_frame_must_match_the_current_step(self):
        cmd = self.request()
        self.stale = True
        with self.assertRaisesRegex(RuntimeError, "stale observer evidence"):
            self.stream.send(cmd)
        self.assertEqual(self.commands[-1], ("right", "observe-loop"))

    def test_off_axis_after_survey_requires_a_separate_outward_move(self):
        cmd = self.request()
        self.assertEqual(self.stream.send(cmd)["phase"], "observed")
        self.at_tip_error = 4.1
        paused = self.stream.send(self.align)
        self.assertEqual(paused["phase"], "awaiting_backoff")
        self.assertEqual(paused["assistance"]["request"], "backoff_realign")
        self.assertNotIn("observerArm", paused["assistance"])
        self.assertEqual(self.commands.count(("left", "thread")), 1)
        self.assertEqual(self.commands[-1], ("left", "guarded-tip"))
        recovered = self.stream.send(dict(direction="outward", depthMM=20))
        self.assertIsNone(self.helper.request)
        self.assertEqual(recovered["phase"], "observed")
        self.assertAlmostEqual(recovered["outsideMM"], 24)
        self.assertEqual(self.commands[-1], ("left", "axial-backoff"))
        self.at_tip_error = 0
        self.assertEqual(self.stream.send(self.align)["phase"], "aligned")
        self.assertEqual(self.stream.send(self.move)["phase"], "through")
        self.assertEqual(self.views, 2)
        self.assertNotIn(("left", "release"), self.commands)

    def stall_request(self):
        self.stall = True
        self.assertEqual(next(self.stream)["phase"], "observed")
        result = self.stream.send(self.align)
        self.assertEqual(result["phase"], "awaiting_backoff")
        self.assertEqual(result["assistance"]["reason"], "approach_stalled")
        self.assertEqual(result["assistance"]["request"], "backoff_realign")
        self.assertNotIn("observerArm", result["assistance"])
        self.assertEqual(self.commands[-1], ("left", "guarded-tip"))
        self.assertNotIn(("left", "thread"), self.commands)

    def test_stall_does_not_authorize_a_feed(self):
        self.stall_request()
        with self.assertRaisesRegex(RuntimeError, "only requested axial backoff"):
            self.stream.send(self.move)
        self.assertEqual(self.commands[-1], ("left", "guarded-tip"))

    def test_stall_backoff_cannot_repeat_unchanged_approach(self):
        self.stall_request()
        self.assertEqual(
            self.stream.send(dict(direction="outward", depthMM=20))["phase"], "observed"
        )
        self.assertEqual(self.commands[-1], ("left", "axial-backoff"))
        self.assertAlmostEqual(self.b.tcp["left"][0, 3], 0.035)
        self.stall = False
        with self.assertRaisesRegex(RuntimeError, "confirmed change of orientation"):
            self.stream.send(self.align)
        self.assertEqual(self.commands.count(("left", "approach-tip")), 1)
        self.assertNotIn(("left", "thread"), self.commands)
        self.assertNotIn(("left", "release"), self.commands)

    def test_realign_after_stall_requires_a_new_receipt_and_improvement(self):
        self.stall_request()
        self.assertEqual(
            self.stream.send(dict(direction="outward", depthMM=20))["phase"], "observed"
        )
        self.stall = False

        def pivot(ref, *args):
            self.commands.append(("left", "pivot"))
            self.b.step += 4
            self.b.spatial["axisAngleDeg"] = 2
            return ref

        self.engine.pivot = pivot
        self.assertEqual(self.stream.send(self.align)["phase"], "aligned")
        self.assertEqual(self.commands.count(("left", "pivot")), 1)
        self.assertEqual(self.commands.count(("left", "guarded-tip")), 2)
        self.assertLess(
            self.commands.index(("left", "axial-backoff")), self.commands.index(("left", "pivot"))
        )
        self.assertNotIn(("left", "thread"), self.commands)
        self.assertNotIn(("left", "release"), self.commands)
