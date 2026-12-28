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

    def replay(self, d, count, blocked=False):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        b = saved(d, 0)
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
        rt = stages.Runtime(b)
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
        self.assertIsNone(next(recorded, None))
        self.assertEqual(b.writes + 1, read(d / "policy-end.json")["firstDispatch"])
        self.assertEqual(b.step, read(d / "policy-end.json")["policySteps"])
