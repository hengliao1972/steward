"""Causal registration of two RGB-D surveys from the same grasp."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from controller import assistance
from controller.fusion import Frame, Surface, register


class Registration(TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        s = Surface(
            10,
            np.zeros(3),
            np.eye(3),
            np.ones(3),
            24,
            0.2,
            160,
            (15, 90),
            rng.normal(size=(120, 3)) * 10,
            np.arange(120) % 2 == 0,
        )
        self.a = Frame(s, np.eye(4), np.zeros(3), 4.4, 101, 33, 5, "observer", "left")
        self.b = replace(
            self.a,
            witness=np.array([0, 0, 0.012]),
            capture=102,
            surface=replace(s, step=14, points=rng.normal(size=(120, 3)) * 10),
        )

    def test_independent_clouds_and_current_voxels_win(self):
        a, b = self.a, self.b
        p = b.surface.points.copy()
        p[:40] = a.surface.points[:40]
        points, labels, info = register(
            a, replace(b, surface=replace(b.surface, points=p)), tracking=False
        )
        self.assertEqual(info["steps"], [10, 14])
        self.assertEqual(len(labels), len(points))
        self.assertEqual(info["freshVoxels"], 120)
        self.assertLessEqual(info["historicalVoxels"], 80)
        self.assertFalse(info["moving"])

    def test_reject_reuse_slip_stale_and_near_pin(self):
        a, b = self.a, self.b
        for change in [
            dict(capture=a.capture),
            dict(witness=a.witness),
            dict(gap=5.5),
            dict(view="right"),
            dict(phase="at-tip"),
            dict(outside=19),
            dict(lateral=36),
            *(
                dict(surface=replace(b.surface, **kw))
                for kw in [
                    dict(step=25),
                    dict(step=10),
                    dict(width=12),
                    dict(rim=np.ones(3) * 3),
                    dict(center=np.ones(3) * 6),
                    dict(points=a.surface.points),
                ]
            ),
        ]:
            with self.subTest(fields=list(change)):
                self.assertIsNone(register(a, replace(b, **change), tracking=True))

    def test_complete_direct_frame_cannot_vote_in_another_stationary_survey(self):
        a = replace(self.a, surface=replace(self.a.surface, edges=(24, 90)))
        self.assertIsNone(register(a, self.b, tracking=True))

    def test_motion_requires_active_track_and_exterior_alignment(self):
        held = np.eye(4)
        held[0, 3] = 0.018
        b = replace(self.b, held=held, witness=self.a.witness)
        self.assertIsNone(register(self.a, b, tracking=True))
        for phase in ("centered", "after-pivot"):
            now = replace(b, phase=phase)
            self.assertIsNone(register(self.a, now, tracking=False))
            self.assertTrue(register(self.a, now, tracking=True)[2]["moving"])
            held[0, 3] = 0.04
            self.assertIsNone(register(self.a, now, tracking=True))
            held[0, 3] = 0.018


class SurveyBudget(TestCase):
    def test_extra_views_quoted_only_for_lost_reference_with_enough_steps(self):
        for step, enabled, reason, reference, expected in [
            (578, True, "tracking_lost", None, True),
            (579, True, "tracking_lost", None, False),
            (100, False, "tracking_lost", None, False),
            (100, True, "tracking_lost", object(), False),
            (100, True, "approach_stalled", None, False),
        ]:
            b = SimpleNamespace(
                step=step,
                tcp={"right": np.eye(4)},
                fuse_grasp=enabled,
                spatial=dict(step=step, outside_mm=30),
            )
            e = SimpleNamespace(
                b=b,
                a="right",
                parked=None,
                track=SimpleNamespace(x=np.ones(7), hook={}),
                env=None,
                h=np.ones(3),
                grasp_pose=SimpleNamespace(first=reference),
            )
            aid = assistance.Assistance()
            aid.request = dict(reason=reason, request="independent_view")
            plan = (np.eye(4), dict(steps=30))
            with patch.object(assistance.witness, "camera_plan", return_value=plan):
                quote = aid.prepare(e)["assistance"]["view"]
            self.assertEqual(quote.get("maxFrames", 2), 4 if expected else 2)
            if expected:
                self.assertEqual(quote["reservedSteps"], 66)
            self.assertEqual(plan[1], {"steps": 30})
            self.assertFalse(aid.used)

    def survey(self, *, frames=4, reserve=60, second=True, succeed=4, direct=False):
        b = SimpleNamespace(
            step=100,
            binding=("m", "g", "k"),
            done=False,
            fuse_grasp=True,
            q={"right": np.zeros(6)},
            tcp={"left": np.eye(4), "right": np.eye(4)},
            gap={"left": 4.7, "right": 80},
        )
        aid = assistance.Assistance()
        aid.request = dict(
            id="req",
            request="independent_view",
            reason="tracking_lost",
            poseStep=100,
            view=dict(maxFrames=frames, reservedSteps=reserve),
        )
        aid.plan = (np.eye(4), dict(steps=24))
        aid.normal = aid.focus = np.array([1, 0, 0])
        gp = SimpleNamespace(first=None, survey=None, pending=None, record={})
        e = SimpleNamespace(
            b=b,
            a="left",
            other="right",
            grasp_pose=gp,
            parked=None,
            log=Mock(),
            env=None,
            track=SimpleNamespace(hook={}, x=np.zeros(7)),
        )
        seen = []

        def watch(*args, **kwargs):
            b.step += 12
            if args[6]("right"):
                return Mock()

        def move(device, arm, kind, target):
            self.assertEqual((arm, kind), ("right", "observer-baseline"))
            self.assertAlmostEqual(target[2, 3] - device.tcp[arm][2, 3], 0.012)
            device.tcp[arm] = target
            device.step += 4

        def scan(phase):
            seen.append(b.step)
            hit = len(seen) == succeed
            if len(seen) == 1 and direct:
                gp.survey = SimpleNamespace(pose=SimpleNamespace(step=b.step))
            if len(seen) == 2 and second:
                gp.survey = SimpleNamespace(pose=SimpleNamespace(step=b.step))
                gp.record = {"fusion": {}}
            if len(seen) == 3 or (direct and not second and len(seen) == 2):
                gp.pending = SimpleNamespace(surface=SimpleNamespace(step=b.step, edges=(19, 140)))
            b.spatial = dict(
                step=b.step,
                identity=dict(grasp_id="g"),
                mode="observed" if hit else "lost",
                directAgeSteps=0,
                sourceViews=["right"] if hit else [],
                sigmaMM=2,
                lateral_mm=2,
                outside_mm=32,
                axisAngleDeg=5,
                normalAgeSteps=None,
                planeEvidence={},
            )
            return b.spatial

        e.scan = scan
        cmd = dict(observerArm="right", requestId="req")
        with (
            patch.object(assistance.witness, "watch", side_effect=watch),
            patch.object(assistance.witness, "check_path", return_value=(np.zeros(6), 1, 1)),
            patch.object(assistance, "action", side_effect=move),
        ):
            if succeed:
                self.assertEqual(aid.inspect(e, cmd)[1]["phase"], "observed")
            else:
                with self.assertRaisesRegex(RuntimeError, "fresh evidence"):
                    aid.inspect(e, cmd)
            with self.assertRaisesRegex(RuntimeError, "stale observation request"):
                aid.inspect(e, cmd)
        return seen

    def test_disjoint_pair_or_stop_immediately_on_success(self):
        self.assertEqual(self.survey(), [112, 116, 120, 124])
        self.assertEqual(self.survey(succeed=1), [112])
        self.assertEqual(self.survey(succeed=3), [112, 116, 120])

    def test_direct_then_sparse_gets_one_more_view_but_no_reused_reference(self):
        self.assertEqual(self.survey(direct=True, second=False, succeed=3), [112, 116, 120])
        self.assertEqual(self.survey(direct=True, second=False, succeed=None), [112, 116, 120])
        self.assertEqual(self.survey(direct=True, second=True, succeed=None), [112, 116])
        self.assertEqual(
            self.survey(direct=True, second=False, reserve=18, succeed=None), [112, 116]
        )

    def test_no_search_without_quote_candidate_or_budget(self):
        for change in [dict(frames=2), dict(second=False), dict(reserve=18)]:
            self.assertEqual(self.survey(succeed=None, **change), [112, 116])
        self.assertEqual(self.survey(succeed=None), [112, 116, 120, 124])


class Reference(TestCase):
    def test_two_nonoverlapping_pairs_establish_one_reference(self):
        from controller import grasp_pose
        from controller.device import ORIGIN

        b = SimpleNamespace(
            binding=("m", "g", "k"),
            episode="e",
            done=False,
            fuse_grasp=True,
            tcp={"right": np.eye(4), "left": np.eye(4)},
            gap={"right": 5},
        )
        b.tcp["right"][:3, 3] = ORIGIN
        mug = dict(radius=32, center=[0, 0, 82], eye=np.array([0, 45, -33]))
        t = SimpleNamespace(seen=None, hook=dict(axis=[1, 0, 0], tip=[-25, 45, 0]))
        radial = np.array([0.0, 1.0, 0.0])
        track = grasp_pose.GraspPose(b, "right", mug, np.zeros(3), radial)

        def sparse(*args, surfaces):
            # The two rails are sparse. The outer bend fixes the handle direction.
            def block(x, y, z):
                return np.array(np.meshgrid(x, y, z)).reshape(3, -1).T

            q = np.vstack(
                [
                    block([4 + i, 60 + i], range(39, 48), [-3, 3]),
                    block(range(10, 58), [57, 58], range(-3, 4)),
                ]
            ).astype(float)
            return grasp_pose.aperture(
                b.step,
                mug,
                radial,
                np.array([-20.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                0.2,
                120,
                q,
                "left",
                q[:, 2] > 0,
                surfaces=surfaces,
            )

        with patch.object(grasp_pose, "measure", side_effect=sparse):
            for i in range(4):
                b.step = t.last = 100 + 4 * i
                b.capture = 50 + i
                b.tcp["left"][2, 3] = 0.012 * i
                sample = track.update(b, "right", mug, t, "observer", "left")
                if i < 3:
                    self.assertIsNone(sample)
                    self.assertIsNone(track.first)
                if i in (1, 3):
                    self.assertEqual(track.record["fusion"]["steps"], [b.step - 4, b.step])
                    self.assertIsNone(track.pending)
                if i in (1, 2):
                    self.assertEqual(track.survey.pose.step, 104)
        self.assertEqual(sample.view, "left")
        self.assertEqual(track.reference, "survey")
        self.assertEqual(track.first.step, 104)
