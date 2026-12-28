"""Offline sensor/receipt regressions. No command is transmitted."""

import json
import unittest

import numpy as np

from controller import carry, lift
from controller.clearance import shaft_samples
from controller.recovery import paths

from .archive import read, requires_archives, root, saved
from .lifts import samples


class Replay(unittest.TestCase):
    @requires_archives
    def test_wall_motion(self):
        count = 0
        for d in sorted((root / "spatial-06").glob("layout-??")):
            for a, m, obs in samples(d):
                count += 1
                origin = obs[0].tcp[a][:3, 3]
                frames = [lift.capture(b, a, m, origin) for b in obs]
                self.assertTrue(lift.follows(frames), (d, obs[0].step))
                for step in (2, 3):
                    # Real lift kinematics, stationary cloud or loss after a good lift.
                    b = obs[step]
                    cloud = b.cloud
                    b.cloud = obs[0].cloud
                    try:
                        bad = lift.capture(b, a, m, origin)
                    finally:
                        b.cloud = cloud
                    invalid = frames.copy()
                    invalid[step] = bad
                    self.assertFalse(lift.follows(invalid))
        self.assertEqual(count, 9)

    @requires_archives
    def test_replay_carries(self):
        seen = 0
        for n in ["04", "13", "02"]:
            d = root / "spatial-06" / ("layout-" + n)
            per = read(d / "perception.json")
            hooks = {
                name: {k: np.array(x) for k, x in z.items()} for name, z in per["hooks"].items()
            }
            env = shaft_samples(hooks.values())
            for r in sorted(
                map(read, d.glob("?" * 32 + ".json")), key=lambda r: r["receipt"]["version"]
            ):
                if r["receipt"]["skill"] == "pick":
                    g = r["path"]
                    g["points"] = np.array(g["points"])
                    continue
                p = r["receipt"]["params"]
                a = p["arm"]
                k = hooks[p["hook"]]
                m = {k: np.array(x) for k, x in per["mugs"][p["target"]].items()}
                s = min(
                    int(f.name[-4:])
                    for f in d.glob("step-*")
                    if int(f.name[-4:]) > r["receipt"]["version"]
                )
                b = saved(d, s)
                P = np.array(r["path"][1][1])
                Q, report = carry.staging(b, a, m, g, k, P, env)
                self.assertGreaterEqual(report["screenedMM"], 3)
                if (n, s) not in [("13", 507), ("02", 402)]:
                    continue
                self.assertGreater(report["offsetMM"], 0)
                self.assertGreater(report["screenedMM"], report["directMM"])
                seen += 1
                idx = read(d / "policy-end.json")["firstDispatch"] - 1
                response = read(d / f"dispatch-{idx:03}.json")["response"]
                reply = json.loads(response["result"]["content"][0]["text"])
                t = read(d / "policy-end.json")["policySteps"]
                cur = saved(d, t)
                f = read(cur.dir / "sensors.json")["arms"]["arm." + a]
                cur.state = lambda: dict(
                    done=False,
                    task="hang_mugs_random",
                    steps=t,
                    episode_id=cur.episode,
                    physics_steps=f["simulation_step"],
                )
                failed = carry.miss(cur, a, reply, s, P)
                self.assertGreater(failed.report["positionErrorMM"], 1.0)
                self.assertEqual(
                    carry.decide(failed.report, b.gap[a], cur.gap[a], dict(mode="lost")), "return"
                )
                before, after, margin = paths(cur, a, "unseen", g, list(hooks.values()), k)
                self.assertEqual([name for name, _ in before], ["retreat", "carry-back", "lower"])
                self.assertGreaterEqual(margin, 3)
                with self.assertRaises(RuntimeError):
                    carry.miss(cur, a, reply, s + 1, P)
                with self.assertRaises(RuntimeError):
                    carry.miss(cur, a, dict(reply, terminal=False), s, P)
        self.assertEqual(seen, 2)

    def test_replan_needs_new_support(self):
        fresh = dict(mode="observed", directAgeSteps=0, sigmaMM=2, outside_mm=25, lateral_mm=5)
        self.assertEqual(carry.decide({}, 5, 5.1, fresh), "replan")
        for bad in [
            dict(mode="predicted"),
            dict(outside_mm=10),
            dict(directAgeSteps=1),
            dict(sigmaMM=5),
        ]:
            self.assertEqual(carry.decide({}, 5, 5.1, dict(fresh, **bad)), "return")
        self.assertEqual(carry.decide({}, 5, 12, fresh), "return")


class DepthBridge(unittest.TestCase):
    def test_require_current_bidirectional_evidence(self):
        from unittest.mock import patch

        from controller.features3d import corroborate

        cloud = np.random.default_rng(16).normal(0, 10, (300, 3))
        now = cloud + [0.5, 0.0, 0.0]
        center = np.zeros(3)

        def replay(points=now, **args):
            state = dict(age=18, gap_change=0.3, travel=42.0, rotation=0.05, phase="at-tip")
            state.update(args)
            return corroborate(cloud, points, center, **state)

        np.testing.assert_allclose(replay(), [0.5, 0.0, 0.0], atol=0.02)
        self.assertIsNone(replay(cloud[:5]))
        self.assertIsNone(replay(cloud + [6.0, 0.0, 0.0]))
        for bad in [
            dict(age=21),
            dict(phase="entry"),
            dict(phase="observer-return"),
            dict(gap_change=1.0),
            dict(rotation=3.0),
            dict(travel=60.0),
        ]:
            self.assertIsNone(replay(**bad))
        with patch(
            "controller.features3d.register",
            side_effect=[np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
        ):
            self.assertIsNone(replay())

    @requires_archives
    def test_lost_frames(self):
        from .check_replay import compare

        d = root / "spatial-07/layout-13"
        values = {r["step"]: r for r in compare(d)}
        for t in [133, 353]:
            r = values[t]
            self.assertNotEqual(r["oldMode"], "observed")
            self.assertEqual(r["mode"], "observed")
            self.assertEqual(r["accepted"], ["rim-icp"])
            self.assertLess(r["twoWayCandidates"][0]["shiftMM"], 2.0)
            self.assertGreater(r["directAgeSteps"], 14)
        self.assertFalse(values[590]["twoWayCandidates"])


class ObstacleMask(unittest.TestCase):
    @requires_archives
    def test_crossbar_is_not_a_static_obstacle(self):
        from .paths import plans

        d = root / "spatial-07/layout-02"
        b, p, a, m, g, k, P, env = list(plans(d))[-1]
        self.assertEqual(b.step, 476)
        point = np.array([275.4, -20.5, 251.6])
        static = carry.rack_region(b, a, k)
        self.assertTrue(len(static) > 0)
        self.assertGreater(np.linalg.norm(static - point, axis=1).min(), 1)
        Q, report = carry.staging(b, a, m, g, k, P, env)
        self.assertGreaterEqual(report["screenedMM"], 6)
        self.assertGreater(report["offsetMM"], 0)
        # Obstacle at the carried rim on the new path, well away from the initial rail.
        from controller.motion import pose

        initial = pose(g["points"][1], g["yaw"])
        local = initial[:3, :3].T @ (m["center"] - g["points"][1])
        from controller.device import mm

        obstacle = np.array(mm(Q[:3, 3])) + Q[:3, :3] @ (local + [12, 0, 0])
        b.cloud = lambda view: np.array([point, obstacle]).reshape(1, 2, 3)
        np.testing.assert_allclose(carry.rack_region(b, a, k), [obstacle])
        self.assertLess(carry.margin(b, a, [Q], m, g, k, env)[0], 0)
