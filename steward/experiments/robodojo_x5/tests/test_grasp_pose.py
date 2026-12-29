"""Offline, causal sensor and frame-transform checks for in-hand tracking."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from controller import feedback, grasp_pose, hang
from controller.spatial_engine import Engine
from monitor_budget import arrays

from .archive import read, root, saved


class RigidMotion(TestCase):
    def test_tilted_lip_and_missing_evidence(self):
        axis = Rotation.from_euler("y", 18, degrees=True).as_matrix()
        center = np.array([-14.0, -31.0, 0])
        angles = np.linspace(-0.8, 0.8, 180)
        p = center + 32 * np.c_[angles * 0, np.sin(angles), np.cos(angles)] @ axis.T
        nominal = np.array([-36.0, -31.0, 0])
        c, n, fit = grasp_pose.fit_lip(p, nominal, 32)
        np.testing.assert_allclose(c, center, atol=0.05)
        np.testing.assert_allclose(n, axis[:, 0], atol=0.005)
        self.assertLess(fit, 0.05)
        for bad in [None, p[:36], np.repeat(p[:1], 160, axis=0), p + np.nan, p + [0, 25, 0]]:
            self.assertIsNone(grasp_pose.fit_lip(bad, nominal, 32))

    def setUp(self):
        self.b = SimpleNamespace(binding=("m", "g", "k"), episode="ep", step=10, done=False)
        self.m = dict(eye=np.array([0.0, 48.0, -32.0]))
        self.t = SimpleNamespace(
            x=np.array([14.0, -30.0, 42.0, 0.0, 1.0, 0.0, 20.0]),
            P=np.diag([1.0, 2.0, 3.0, 0.02, 0.02, 0.03, 2]),
            last=10,
            seen=None,
            hook={},
        )
        self.g = grasp_pose.GraspPose(
            self.b, "right", self.m, self.t.x[:3], np.array([0.0, 0.0, 1.0])
        )
        self.first = grasp_pose.Pose(
            10,
            np.array([-20.0, -30.0, 0.0]),
            np.eye(3),
            self.t.x[:3].copy(),
            20.0,
            0.1,
            190,
            (320, 310),
        )

    def update(self, s, phase):
        with patch.object(grasp_pose, "measure", return_value=s):
            return self.g.update(self.b, "right", self.m, self.t, phase)

    def test_rigid_change_is_applied_in_hand_coordinates(self):
        self.assertIsNone(self.update(self.first, "grasp"))
        prior = self.t.x.copy()
        self.t.seen = 10
        self.b.step = self.t.last = 16
        rotation = Rotation.from_euler("y", 9, degrees=True).as_matrix()
        rim = self.first.rim + [4, 0, 0]
        eye = rim + rotation @ (prior[:3] - self.first.rim)
        sample = self.update(
            replace(self.first, step=16, rim=rim, basis=rotation, aperture=eye), "centered"
        )
        np.testing.assert_allclose(sample.center, eye)
        np.testing.assert_allclose(self.t.x[:3], eye)
        np.testing.assert_allclose(self.t.x[3:6], rotation @ prior[3:6])
        self.assertGreater(np.linalg.eigvalsh(self.t.P).min(), 0)
        self.assertAlmostEqual(self.g.record["rotationDeg"], 9)
        self.assertEqual(self.g.record["fromStep"], 10)
        self.b.step = self.t.last = 21
        self.assertIsNone(self.update(None, "approach-tip"))
        self.assertFalse(self.g.record["measured"])
        self.assertIsNone(self.g.last)

    def test_two_partial_views_count_only_if_both_contribute_to_rails(self):
        # A tilted U in the TCP frame, with the top and bottom in different cameras.
        n, d, w = Rotation.from_euler("xy", [13, -9], degrees=True).as_matrix().T
        mug = dict(self.m, radius=32, center=[0, 0, 82])
        rim = np.array([-26.0, -31.0, 0])

        def segment(heights, radii):
            points = np.array(np.meshgrid(heights, radii, np.arange(-3, 4))).reshape(3, -1)
            return points.T @ np.array([n, d, w])

        both = np.vstack(
            [segment([4, 5, 62, 63], np.arange(39, 57)), segment(np.arange(6, 62), [57, 58])]
        )

        def fit(points, labels):
            return grasp_pose.aperture(3, mug, d, rim, n, 0.1, 90, points, "left", labels)

        labels = both @ n < 32
        pose = fit(both, labels)
        self.assertEqual(pose.supplement, "left")
        # Keep the visible side of the loop. A single band cannot define its plane.
        surface = both[both @ w > 1.5]
        normal = feedback.handle_plane(surface + rim, pose, mug)
        self.assertIsNotNone(normal)
        self.assertGreater(abs(normal @ w), 0.99)
        self.assertIsNone(feedback.handle_plane(surface[surface @ n < 30] + rim, pose, mug))
        np.testing.assert_allclose(pose.basis.T @ pose.basis, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(pose.basis), 1)
        np.testing.assert_allclose(pose.aperture, rim + 33.5 * n + 45 * d, atol=0.3)
        self.assertIsNone(fit(both, np.zeros(len(both), dtype=bool)))
        self.assertIsNone(fit(both, both @ d > 56))
        self.assertIsNone(fit(both[labels], None))
        self.assertIsNone(fit(both[abs(both @ n - 33.5) > 16], None))

    def test_survey_requires_baseline_still_gripper_and_agreement(self):
        first = replace(self.first, supplement="left")
        past = grasp_pose.Survey(first, np.eye(4), np.zeros(3), 4.8)
        curr = grasp_pose.Survey(
            replace(first, step=15), np.eye(4), np.array([0.0, 0.0, 0.012]), 4.7
        )
        self.assertTrue(curr.confirms(past))
        moved = np.eye(4)
        moved[2, 3] = 0.003
        for invalid in [
            replace(curr, holding=moved),
            replace(curr, witness=np.zeros(3)),
            replace(curr, gap=2.0),
            replace(curr, pose=replace(curr.pose, step=30)),
            replace(curr, pose=replace(curr.pose, aperture=first.aperture + 5)),
            replace(curr, pose=replace(curr.pose, width=30)),
        ]:
            self.assertFalse(invalid.confirms(past))

    def test_unreferenced_pose_cannot_be_initialized_near_tip(self):
        self.b.tcp = {"left": np.eye(4), "right": np.eye(4)}
        self.b.gap = {"right": 4.8}
        self.t.hook = dict(axis=[1, 0, 0], tip=self.first.aperture - [5, 0, 0])
        self.update(None, "grasp")
        for step in (12, 16):
            self.b.tcp["left"][2, 3] += 0.012
            self.b.step = self.t.last = step
            self.assertIsNone(
                self.update(replace(self.first, step=step, supplement="left"), "observer")
            )
            self.assertIsNone(self.g.first)

    def test_near_tip_needs_current_accepted_pose(self):
        state = dict(
            step=10, directAgeSteps=0, graspPose={"used": True}, lateral_mm=0.5, outside_mm=4.0
        )
        self.b.spatial = state
        self.b.gap = {"right": 4.8}
        self.t.mode = "observed"
        self.t.sources = ["right"]
        self.t.sigma = 2.1
        self.g.active = True
        e = SimpleNamespace(
            b=self.b,
            a="right",
            track=self.t,
            grasp_pose=self.g,
            needs_survey=lambda *args: False,
            log=lambda *args, **kwargs: None,
        )
        for phase in ("approach-tip", "at-tip"):
            self.assertEqual(Engine.read(e, phase).step, 10)
            for invalid in [dict(step=9), dict(directAgeSteps=1), dict(graspPose={"used": False})]:
                with (
                    patch.dict(state, invalid),
                    self.assertRaisesRegex(RuntimeError, "fresh grasp pose"),
                ):
                    Engine.read(e, phase)

    def test_invalid_identity_and_nonphysical_jump(self):
        self.update(self.first, "grasp")
        self.t.seen = 10
        self.b.step = self.t.last = 15
        with self.assertRaisesRegex(RuntimeError, "unresolved jump"):
            self.update(replace(self.first, step=15, rim=self.first.rim + [20.0, 0, 0]), "centered")
        self.b.binding = ("m", "new", "k")
        with self.assertRaisesRegex(RuntimeError, "unbound"):
            self.update(self.first, "entry")

    def test_no_initial_reference_does_not_arm_compensation(self):
        self.update(None, "grasp")
        self.b.step = self.t.last = 42
        self.assertIsNone(self.update(replace(self.first, step=42), "entry"))
        self.assertFalse(self.g.active)


class WristArchives(TestCase):
    def replay(self, d, index=0, *, fuse=False):
        picks = sorted(
            (
                r
                for r in (read(f) for f in d.glob("?" * 32 + ".json"))
                if r["receipt"]["skill"] == "pick"
            ),
            key=lambda r: r["receipt"]["version"],
        )
        g = picks[index]["path"]
        g["points"] = np.array(g["points"])
        mug, k, arm = (g["selection"][key] for key in ("mug", "hook", "arm"))
        b = saved(d, 0)
        b.steady_lift = b.track_grasp = True
        b.fuse_grasp = fuse
        b.binding = (mug, "current", k)
        p = read(d / "perception.json")
        m = arrays(p["mugs"][mug])
        e = Engine(
            b,
            arm,
            m,
            arrays(p["hooks"][k]),
            *hang.local_frame(m, g),
            None,
            lambda *args, **kwargs: None,
            confirm_plane=True,
        )
        scans = {}
        with patch("controller.spatial_engine.write_state"):
            for path in sorted(d.glob("step-*/spatial.json")):
                previous = read(path)
                if previous["identity"]["object_id"] != mug:
                    continue
                vars(b).update(vars(saved(d, previous["step"])))
                b.capture = previous.get("captureNS")
                s = e.scan(previous["phase"])
                scans[b.step] = s
        return scans

    @skipUnless(root and (root / "monitor-06/width/layout-09").is_dir(), "requires sparse surveys")
    def test_fused_surveys_count_as_one_and_cannot_resume_motion(self):
        d = root / "monitor-06/width/layout-09"
        states = self.replay(d, fuse=True)
        a, b = (states[i]["graspPose"] for i in (155, 159))
        self.assertFalse(a["measured"])
        self.assertTrue(b["measured"])
        self.assertEqual(b["fusion"]["steps"], [155, 159])
        self.assertEqual(b["fusion"]["edges"], [a["currentEdges"], b["currentEdges"]])
        self.assertLess(max(a["currentEdges"][0], b["currentEdges"][0]), 24)
        self.assertGreaterEqual(b["edgeCounts"][0], 24)
        self.assertLess(b["edgeCounts"][0], a["currentEdges"][0] + b["currentEdges"][0])
        self.assertFalse(b["used"])
        self.assertEqual(states[159]["mode"], "lost")
        self.assertFalse(states[159]["sourceViews"])
        self.assertFalse(self.replay(d)[159]["graspPose"]["measured"])

    @skipUnless(root and (root / "monitor-07/live/layout-09").is_dir(), "requires moving survey")
    def test_first_motion_can_use_the_survey_that_activated_tracking(self):
        d = root / "monitor-07/live/layout-09"
        measure = grasp_pose.measure

        def sparse(b, arm, m, k, nominal, radial, supplement, *, surfaces):
            if b.step != 129:
                return measure(b, arm, m, k, nominal, radial, supplement, surfaces=surfaces)
            # Remove alternating upper-edge returns in memory. Keep the actual
            # wrist poses and the unmodified preceding observation.
            samples = []
            measure(b, arm, m, k, nominal, radial, supplement, surfaces=samples)
            s = samples[0]
            axial, reach, _ = (s.points @ s.basis).T
            mid = np.mean(np.percentile(axial, [1, 99]))
            rails = (reach >= m["radius"] + 6) & (reach <= m["radius"] + 6 + s.width / 2)
            keep = np.ones(len(axial), dtype=bool)
            keep[np.flatnonzero(rails & (axial < mid))[::2]] = False
            return grasp_pose.aperture(
                b.step,
                m,
                radial,
                s.rim,
                s.basis[:, 0],
                s.fit,
                s.arc,
                s.points[keep],
                supplement,
                s.observer[keep],
                surfaces=surfaces,
            )

        with patch.object(grasp_pose, "measure", side_effect=sparse):
            state = self.replay(d, fuse=True)[129]
        p = state["graspPose"]
        self.assertTrue(p["used"])
        self.assertTrue(p["fusion"]["moving"])
        self.assertEqual(p["fusion"]["steps"], [121, 129])
        self.assertLess(p["currentEdges"][0], 24)
        self.assertGreaterEqual(min(p["edgeCounts"]), 24)
        reference = read(d / "step-0129/spatial.json")
        self.assertLess(np.linalg.norm(np.subtract(state["centerTCP"], reference["centerTCP"])), 1)

    @skipUnless(root and (root / "monitor-07/repeat/layout-09").is_dir(), "requires partial view")
    def test_sparse_second_frame_does_not_confirm_the_first_by_reuse(self):
        states = self.replay(root / "monitor-07/repeat/layout-09", fuse=True)
        first, second = (states[step]["graspPose"] for step in (154, 158))
        self.assertTrue(first["measured"])
        self.assertFalse(first["used"])
        self.assertLess(min(second["currentEdges"]), 24)
        self.assertNotIn("fusion", second)
        self.assertFalse(second["used"])
        self.assertEqual(states[158]["mode"], "lost")

    @skipUnless(root and (root / "monitor-07/confirm/layout-09").is_dir(), "requires extra view")
    def test_fusion_requests_a_view_and_the_new_contour_recovers_tracking(self):
        d = root / "monitor-07/confirm/layout-09"
        states = self.replay(d, fuse=True)
        p = states[157]["graspPose"]
        self.assertEqual(p["fusion"]["steps"], [153, 157])
        self.assertTrue(p["measured"])
        self.assertFalse(p["used"])
        self.assertEqual(states[157]["mode"], "lost")
        self.assertEqual(states[161]["accepted"], ["contour"])
        self.assertEqual(states[161]["sourceViews"], ["left"])
        self.assertEqual(states[161]["directAgeSteps"], 0)
        self.assertFalse(states[161]["graspPose"]["used"])
        self.assertEqual(states[187]["mode"], "lost")
        self.assertNotIn("fusion", states[187]["graspPose"])

    @skipUnless(root and (root / "monitor-03/dual/layout-09").is_dir(), "requires a slipping grasp")
    def test_sees_drift_before_tip_without_using_rejected_measurements(self):
        states = self.replay(root / "monitor-03/dual/layout-09")
        self.assertFalse(states[73]["graspPose"]["active"])
        for step in [163, 169, 175]:
            s = states[step]
            self.assertEqual(s["directAgeSteps"], 0)
            self.assertTrue(s["graspPose"]["used"])
            self.assertGreater(s["lateral_mm"], 8)
            self.assertEqual(s["sourceViews"].count("right"), 1)
        self.assertGreater(states[163]["outside_mm"], 20)
        self.assertGreater(states[175]["graspPose"]["shiftMM"], 16)
        self.assertGreater(states[175]["graspPose"]["rotationDeg"], 14)

    @skipUnless(root and (root / "isa-02-fix/layout-05").is_dir(), "requires stable 05")
    def test_stable_and_unobservable_grasps_retain_old_path(self):
        for i in range(3):
            readings = self.replay(root / "isa-02-fix/layout-05", i)
            self.assertFalse(any(s["graspPose"]["active"] for s in readings.values()))
            self.assertTrue(readings)

    @skipUnless(root and (root / "monitor-04/pose/layout-09").is_dir(), "requires cropped wrist")
    def test_cropped_wrist_reacquired_as_one_measurement(self):
        state = self.replay(root / "monitor-04/pose/layout-09")
        self.assertEqual(state[75]["graspPose"]["views"], ["right", "front"])
        self.assertFalse(state[99]["graspPose"]["measured"])
        self.assertEqual(state[99]["mode"], "lost")
        for step in [115, 146, 150]:
            s = state[step]
            p = s["graspPose"]
            self.assertEqual(p["views"], ["right", "left"])
            self.assertTrue(p["used"])
            self.assertEqual(s["accepted"], ["rim-handle"])
            self.assertEqual(s["directAgeSteps"], 0)
            self.assertGreater(s["lateral_mm"], 8)
            self.assertLess(s["lateral_mm"], 16)
            self.assertEqual(s["sourceViews"], ["left"])
        self.assertFalse(state[130]["graspPose"]["used"])

    @skipUnless(
        root and (root / "monitor-04/fusion/layout-09").is_dir(), "requires observer baseline"
    )
    def test_fresh_reference_only_from_repeated_exterior_surveys(self):
        states = self.replay(root / "monitor-04/fusion/layout-09")
        for step in [76, 100, 116, 131, 147]:
            self.assertFalse(states[step]["graspPose"]["active"])
        self.assertTrue(states[116]["graspPose"]["measured"])
        s = states[151]
        p = s["graspPose"]
        self.assertEqual((p["reference"], p["referenceStep"]), ("survey", 147))
        self.assertGreater(p["baselineMM"], 10)
        self.assertLess(p["shiftMM"], 1)
        self.assertEqual(s["directAgeSteps"], 0)
        self.assertEqual(s["accepted"], ["rim-handle"])
        self.assertTrue(p["used"])
        self.assertGreater(s["outside_mm"], 18)
        self.assertGreater(s["lateral_mm"], 10)

    @skipUnless(root and (root / "monitor-04/survey/layout-09").is_dir(), "requires 09 survey")
    def test_confirm_only_across_distinct_observer_views(self):
        states = self.replay(root / "monitor-04/survey/layout-09")
        for step in (116, 147, 157, 164):
            self.assertFalse(states[step]["planeEvidence"].get("confirmed"))
        s = states[151]
        self.assertEqual(s["planeEvidence"]["confirmed"], ["left"])
        self.assertEqual(s["planeEvidence"]["basis"], "observer-baseline")
        self.assertGreater(s["outside_mm"], 20)
        self.assertTrue(s["graspPose"]["used"])
        self.assertEqual(s["sourceViews"], ["left"])

    @skipUnless(
        root and (root / "monitor-04/survey/layout-09").is_dir(), "requires actual stalled motion"
    )
    def test_stall_feedback_matches_snapshot_and_preserves_legacy_stop(self):
        import json

        d = root / "monitor-04/survey/layout-09"
        before = saved(d, 170)
        b = saved(d, 181)
        b.state = lambda: dict(
            steps=b.step,
            done=False,
            task="hang_mugs_random",
            episode_id=b.episode,
            physics_steps=read(b.dir / "sensors.json")["arms"]["arm.right"]["simulation_step"],
        )
        dispatch = read(d / "dispatch-021.json")
        cmd = dispatch["request"]["params"]["targets"][0]["action"]["target_pose"]
        goal = np.eye(4)
        goal[:3, 3] = cmd[:3]
        goal[:3, :3] = Rotation.from_quat(cmd[3:]).as_matrix()
        reply = json.loads(dispatch["response"]["result"]["content"][0]["text"])
        args = b, "right", reply, 170, before.tcp["right"], before.gap["right"], goal
        with self.assertRaisesRegex(RuntimeError, "unexpected motion"):
            feedback.partial_tip(*args)
        b.track_grasp = True
        with self.assertRaises(feedback.TipStall) as trapped:
            feedback.partial_tip(*args)
        self.assertLess(trapped.exception.report["advanceMM"], 0)
        self.assertAlmostEqual(trapped.exception.report["positionErrorMM"], 12.15, places=2)
        b.gap["right"] -= 1.1
        with self.assertRaisesRegex(RuntimeError, "unexpected motion"):
            feedback.partial_tip(*args)
        b.gap["right"] += 1.1
        b.step += 1
        with self.assertRaisesRegex(RuntimeError, "not a completed"):
            feedback.partial_tip(*args)
