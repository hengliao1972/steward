"""Keyless, command-checked replay of separate X5 instructions from RGB-D archives."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from controller import stages

from .archive import read, root, saved


class RecordedStages(TestCase):
    @skipUnless(
        root and (root / "isa-02-fix/layout-05").is_dir(), "requires the X5 staged 05 archive"
    )
    def test_continuous_05(self):
        self.replay(root / "isa-02-fix/layout-05", 3)

    @skipUnless(root and (root / "isa-02/layout-21").is_dir(), "requires the X5 staged 21 archive")
    def test_continuous_21(self):
        self.replay(root / "isa-02/layout-21", 3)

    @skipUnless(
        root and (root / "isa-02-repeat/layout-09").is_dir(), "requires the X5 staged 09 archive"
    )
    def test_excess_sideways_motion_stops_09(self):
        self.replay(root / "isa-02-repeat/layout-09", 1, blocked=True)

    @skipUnless(root and (root / "isa-02-repeat/layout-09").is_dir(), "requires partial 09")
    def test_assisted_partial_approach(self):
        self.replay(root / "isa-02-repeat/layout-09", 1, assisted=True)

    @skipUnless(root and (root / "isa-02-fix/layout-05").is_dir(), "requires continuous 05")
    def test_delegated_entry_authorizes_only_recorded_camera_motion(self):
        self.replay(root / "isa-02-fix/layout-05", 3, delegate_entry=True)

    @skipUnless(
        root and (root / "monitor-03/deep/layout-09").is_dir(), "requires the assisted 09 archive"
    )
    def test_reacquired_grasp_requests_backoff_before_off_axis_move(self):
        self.replay(root / "monitor-03/deep/layout-09", 1, assisted=True, realign=True)

    @skipUnless(root and (root / "isa-02-fix/layout-05").is_dir(), "requires 05")
    def test_grasp_tracking_preserves_05_commands(self):
        self.replay(root / "isa-02-fix/layout-05", 3, track_grasp=True)

    @skipUnless(root and (root / "isa-02/layout-21").is_dir(), "requires 21")
    def test_grasp_tracking_preserves_21_commands(self):
        self.replay(root / "isa-02/layout-21", 3, track_grasp=True)

    @skipUnless(root and (root / "monitor-05/early/layout-09").is_dir(), "requires early pivot")
    def test_outer_stall_replays_pivot_and_requests_only_withdrawal(self):
        self.replay(
            root / "monitor-05/early/layout-09",
            1,
            assisted=True,
            track_grasp=True,
            outer_stall=True,
        )

    @skipUnless(
        root and (root / "monitor-05/retry/layout-09").is_dir(), "requires verified withdrawal"
    )
    def test_reposition_quote_requires_an_independent_assist(self):
        self.replay(
            root / "monitor-05/retry/layout-09",
            1,
            assisted=True,
            track_grasp=True,
            reposition="quote",
        )

    @skipUnless(
        root and (root / "monitor-05/raised/layout-09/policy-end.json").is_file(),
        "requires the assisted pivot archive",
    )
    def test_second_stall_ends_recovery_after_observer_move_and_pivot(self):
        self.replay(
            root / "monitor-05/raised/layout-09",
            1,
            assisted=True,
            track_grasp=True,
            reposition="execute",
        )

    @skipUnless(root and (root / "isa-02-fix/layout-05").is_dir(), "requires 05")
    def test_rack_guard_preserves_05_commands(self):
        self.replay(root / "isa-02-fix/layout-05", 3, track_grasp=True, rack_clearance=True)

    @skipUnless(root and (root / "isa-02/layout-21").is_dir(), "requires 21")
    def test_rack_guard_preserves_21_commands(self):
        self.replay(root / "isa-02/layout-21", 3, track_grasp=True, rack_clearance=True)

    @skipUnless(root and (root / "isa-02-fix/layout-05").is_dir(), "requires 05")
    def test_fusion_preserves_05_commands(self):
        self.replay(root / "isa-02-fix/layout-05", 3, fuse_grasp=True, rack_clearance=True)

    @skipUnless(root and (root / "isa-02/layout-21").is_dir(), "requires 21")
    def test_fusion_preserves_21_commands(self):
        self.replay(root / "isa-02/layout-21", 3, fuse_grasp=True, rack_clearance=True)

    def replay(
        self,
        d,
        count,
        blocked=False,
        assisted=False,
        delegate_entry=False,
        realign=False,
        track_grasp=False,
        outer_stall=False,
        reposition=None,
        rack_clearance=False,
        fuse_grasp=False,
    ):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        b = saved(d, 0)
        b.track_grasp = track_grasp or fuse_grasp
        b.fuse_grasp = fuse_grasp
        b.rack_clearance = rack_clearance
        b.steady_lift = outer_stall or reposition is not None
        b.out = Path(temp.name)
        b.state = lambda: dict(
            steps=b.step,
            done=b.done,
            episode_id=b.episode,
            task="hang_mugs_random",
            physics_steps=b.step * 10,
        )
        b.writes = 2
        b.pending = False
        steps = iter(sorted(int(f.name[5:]) for f in d.glob("step-*") if f.name != "step-0000"))

        def send(targets):
            b.check_stage(targets)
            self.assertFalse(b.pending)
            snap = read(d / f"dispatch-{b.writes + 1:03}.json")
            expected = snap["request"]["params"]["targets"]
            self.assertEqual(len(targets), len(expected))
            for actual, recorded in zip(targets, expected, strict=True):
                self.assertEqual(actual["instance_id"], recorded["instance_id"])
                self.assertEqual(actual["capability"], recorded["capability"])
                self.assertEqual(actual["action"].keys(), recorded["action"].keys())
                for key, value in actual["action"].items():
                    if isinstance(value, list):
                        np.testing.assert_allclose(
                            value, recorded["action"][key], rtol=0, atol=1e-7
                        )
                    else:
                        self.assertEqual(value, recorded["action"][key])
            b.writes += 1
            b.pending = True
            return json.loads(snap["response"]["result"]["content"][0]["text"])

        def observe():
            frame = saved(d, next(steps) if b.pending else b.step)
            frame.grip = {
                a: v["command"]
                for a, v in read(frame.dir / "sensors.json")["state"].items()
                if a in ("left", "right")
            }
            frame.dir = b.out
            vars(b).update(vars(frame))
            b.pending = False

        b.send, b.observe = send, observe
        observe()
        rt = stages.Runtime(b, assisted=assisted, delegate_entry=delegate_entry)
        surveys = 0
        recorded = iter(
            e["result"]
            for e in map(json.loads, (d / "events.jsonl").read_text().splitlines())
            if e["path"].endswith("/skill/run")
        )
        jobs = [read(f) for f in d.glob("?" * 32 + ".json")]
        picks = sorted(
            [j for j in jobs if j["receipt"]["skill"] == "pick"],
            key=lambda j: j["receipt"]["version"],
        )
        self.assertEqual(len(picks), count)
        for pick in picks:
            # Hold the recorded choice fixed. Recompute the complete approach and stroke.
            g = pick["path"]
            for k in ("points", "entry"):
                g[k] = np.array(g[k])
            choice = g["selection"]
            target, arm = choice["pickTarget"], choice["arm"]
            with patch.object(
                rt,
                "catalog",
                return_value={target: (arm, choice["mug"], g, choice["estimatedSteps"])},
            ):
                for op in ("pick", "observe", "align", "move", "release", "retreat"):
                    state = rt.summary()
                    self.assertEqual(state["nextOp"], op)
                    args = dict(target=target, arm=arm) if op == "pick" else state["stageArgs"]
                    if op == "release":
                        self.assertTrue(state["releasePermitted"])
                        args["allowRelease"] = True
                    receipt = rt.predict(op, args)
                    self.assertTrue(receipt["feasible"], receipt["issues"])
                    before = b.writes
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        job = rt.execute(receipt["id"])
                    if reposition and op == "align":
                        stall = 149 if reposition == "execute" else 147
                        self.assertEqual(b.step, stall)
                        self.assertEqual(job["state"], "stopped", job)
                        state = rt.summary()
                        self.assertEqual(state["assistance"]["reason"], "approach_stalled")
                        self.assertEqual(state["nextOp"], "move")
                        receipt = rt.predict("move", state["stageArgs"])
                        self.assertTrue(receipt["feasible"])
                        with redirect_stdout(StringIO()):
                            moved = rt.execute(receipt["id"])
                        self.assertEqual(moved["state"], "stopped", moved)
                        self.assertTrue(rt.backed)
                        self.assertEqual(b.step, stall + 6)
                        state = rt.summary()
                        self.assertFalse(state["releasePermitted"])
                        self.assertEqual(state["nextOp"], "assist")
                        request = state["assistance"]
                        self.assertEqual(request["request"], "measure_orientation")
                        self.assertTrue(request["view"]["reposition"])
                        self.assertGreaterEqual(min(request["view"]["railClearanceMM"]), 2)
                        self.assertFalse(rt.help.used)
                        receipt = rt.predict("assist", state["stageArgs"])
                        self.assertTrue(receipt["feasible"])
                        self.assertEqual(b.step, stall + 6)
                        self.assertEqual(b.writes, 19)
                        if reposition == "quote":
                            return
                        with redirect_stdout(StringIO()):
                            view = rt.execute(receipt["id"])
                        self.assertEqual(view["state"], "succeeded", view)
                        self.assertTrue(rt.help.used)
                        self.assertEqual(b.step, 174)
                        state = rt.summary()
                        self.assertEqual(state["nextOp"], "align")
                        receipt = rt.predict("align", state["stageArgs"])
                        self.assertTrue(receipt["feasible"])
                        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                            retry = rt.execute(receipt["id"])
                        self.assertEqual(retry["state"], "failed")
                        self.assertIn("stalled before tip", retry["message"])
                        self.assertEqual(b.step, 196)
                        self.assertEqual(b.writes + 1, read(d / "policy-end.json")["firstDispatch"])
                        state = rt.summary()
                        self.assertTrue(state["stopped"])
                        self.assertFalse(state["releasePermitted"])
                        self.assertIsNone(state["nextOp"])
                        return
                    if outer_stall and op == "align":
                        self.assertEqual(job["state"], "stopped", job)
                        self.assertEqual(b.step, 145)
                        self.assertEqual(b.writes + 1, read(d / "policy-end.json")["firstDispatch"])
                        s = rt.summary()
                        self.assertEqual(s["phase"], "awaiting_backoff")
                        self.assertEqual(s["nextOp"], "move")
                        self.assertFalse(s["releasePermitted"])
                        req = s["assistance"]
                        self.assertEqual(req["reason"], "approach_stalled")
                        self.assertTrue(req["approachFeedback"]["outer"])
                        self.assertAlmostEqual(req["approachFeedback"]["advanceMM"], 4.84, places=2)
                        self.assertGreater(req["outsideMM"], 20)
                        args = s["stageArgs"]
                        self.assertEqual((args["direction"], args["depthMM"]), ("outward", 20))
                        self.assertTrue(rt.predict("move", args)["feasible"])
                        self.assertFalse(
                            rt.predict("move", dict(args, direction="inward"))["feasible"]
                        )
                        return
                    if realign and op == "align":
                        self.assertEqual(job["state"], "stopped", job)
                        s = rt.summary()
                        self.assertEqual(s["assistance"]["reason"], "tracking_lost")
                        self.assertEqual(s["nextOp"], "assist")
                        for stage, expected_stage in [
                            ("assist", "succeeded"),
                            ("align", "stopped"),
                        ]:
                            s = rt.summary()
                            self.assertEqual(s["nextOp"], stage)
                            r = rt.predict(stage, s["stageArgs"])
                            self.assertTrue(r["feasible"], r)
                            with redirect_stdout(StringIO()):
                                job = rt.execute(r["id"])
                            self.assertEqual(job["state"], expected_stage, job)
                        self.assertEqual(b.step, 170)
                        s = rt.summary()
                        self.assertEqual(s["assistance"]["request"], "backoff_realign")
                        self.assertTrue(rt.help.used)
                        self.assertEqual(s["nextOp"], "move")
                        self.assertFalse(s["releasePermitted"])
                        self.assertEqual(s["stageArgs"]["direction"], "outward")
                        self.assertTrue(rt.predict("move", s["stageArgs"])["feasible"])
                        self.assertFalse(
                            rt.predict("move", dict(s["stageArgs"], direction="inward"))["feasible"]
                        )
                        self.assertEqual(b.writes + 1, read(d / "policy-end.json")["firstDispatch"])
                        return
                    if assisted and op == "align":
                        self.assertEqual(job["state"], "stopped", job)
                        self.assertEqual(b.step, 162)
                        state = rt.summary()
                        self.assertFalse(state["stopped"])
                        self.assertEqual(state["nextOp"], "move")
                        self.assertEqual(state["assistance"]["request"], "measure_orientation")
                        self.assertEqual(state["stageArgs"]["direction"], "outward")
                        self.assertFalse(state["releasePermitted"])
                        self.assertFalse(
                            rt.predict("move", dict(state["stageArgs"], direction="inward"))[
                                "feasible"
                            ]
                        )
                        self.assertTrue(rt.predict("move", state["stageArgs"])["feasible"])
                        return
                    if delegate_entry and op == "align" and job["state"] == "stopped":
                        s = rt.summary()
                        self.assertEqual(s["assistance"]["reason"], "observer_permission")
                        self.assertEqual(s["nextOp"], "assist")
                        self.assertFalse(rt.predict("align", args)["feasible"])
                        self.assertNotEqual(s["stageArgs"]["arm"], s["stageArgs"]["observerArm"])
                        for stage in ("assist", "align"):
                            s = rt.summary()
                            self.assertEqual(s["nextOp"], stage)
                            r = rt.predict(stage, s["stageArgs"])
                            self.assertTrue(r["feasible"], r)
                            with redirect_stdout(StringIO()):
                                job = rt.execute(r["id"])
                            self.assertEqual(job["state"], "succeeded", job)
                        surveys += 1
                    expected = next(recorded)
                    self.assertEqual(
                        (op, job["state"]), (expected["skill"], expected["state"]), job
                    )
                    if op == "observe":
                        self.assertEqual(before, b.writes)
                    if op == "move":
                        self.assertEqual(b.writes - before, 1, job)
                        if blocked:
                            self.assertEqual(job["state"], "failed")
                            self.assertIn("insertion outside recovery limits", job["message"])
                            self.assertIsNone(rt.summary()["nextOp"])
                            break
                    # In both three-cup archives XR failed the final home tolerance
                    # when RoboDojo terminated. Preserve the recorded failure.
                    if op == "retreat" and pick is picks[-1]:
                        self.assertEqual(job["state"], "failed")
                        self.assertEqual(job["message"], expected["message"])
                        self.assertIn("did not reach requested tolerance", job["message"])
                        self.assertTrue(rt.stopped)
                    else:
                        self.assertEqual(job["state"], "succeeded", job)
        if delegate_entry:
            self.assertEqual(surveys, 3)
        self.assertIsNone(next(recorded, None))
        self.assertEqual(b.writes + 1, read(d / "policy-end.json")["firstDispatch"])
        self.assertEqual(b.step, read(d / "policy-end.json")["policySteps"])
