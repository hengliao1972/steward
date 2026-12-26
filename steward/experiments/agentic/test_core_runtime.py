"""Test opt-in core decisions through real Lite motion and measurement paths, offline."""
import json
import unittest
from unittest.mock import Mock, call, patch

from lite import test_lite_integration as sim
from lite import test_lite_motion as motion
from steward.ego import lite_motion


class TestCoreRuntime(unittest.TestCase):
    def setUp(self):
        clock = patch.object(lite_motion, "call")
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.rules = Mock()
        self.rules.estimate.return_value = .35
        self.rules.plan.return_value = 7
        self.rules.execute.return_value = 3

    def runtime(self):
        fixture = sim.TestLiteIntegration()
        self.addCleanup(fixture.doCleanups)
        rt = fixture.runtime()
        rt.core_rules = self.rules
        return rt

    def motion(self, body="libero-mounted-panda"):
        lm = motion.setup(body)
        lm.rt.core_rules = self.rules
        return lm

    def test_estimate_is_conservative_without_changing_identity(self):
        rt = self.runtime()
        row = dict(key="part", label="object", size_m=[.08, .05, .07],
                   center_m=[.4, .02, .08], confidence=.7)
        sample = dict(stamp=.5, camera=rt._primary_camera)
        first, = rt.corrections.commit([row], "f1", .5, sample)
        self.rules.estimate.assert_called_once_with(.7, .02, .05)
        self.assertEqual(first["confidence"], .35)
        self.assertEqual(first["size_m"], row["size_m"])
        second, = rt.corrections.commit([dict(row, sigma_m=.01)], "f2", .5, sample)
        self.rules.estimate.assert_called_with(.7, .01, .05)
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(second["frame"], "f2")
        self.assertEqual(second["center_m"], row["center_m"])
        obj = rt.objects[first["id"]]
        self.assertEqual(obj.confidence, .35)
        self.assertEqual(obj.categories[obj.category], .35)
        logs = [json.loads(line) for line in (rt.out_dir / "core.jsonl").read_text().splitlines()]
        self.assertEqual([(x["function"], x["before"], x["after"]) for x in logs],
                         [("estimate", .7, .35)] * 2)

    def test_bad_estimate_aborts_whole_transaction(self):
        rt = self.runtime()
        row = dict(key="part", label="object", size_m=[.08, .05, .07], center_m=[.4, .02, .08])
        sample = dict(stamp=.5, camera=rt._primary_camera)
        for invalid in (.51, -.1, True, float("nan"), ValueError("rejected")):
            with self.subTest(value=invalid):
                self.rules.estimate.side_effect = [.1, invalid]
                with self.assertRaises(ValueError):
                    rt.corrections.commit([row, dict(row, key="part2")], "f1", .5, sample)
                self.assertEqual(rt.corrections.snapshot(), [])
                self.assertEqual(rt.corrections.revision, 0)
                self.assertFalse(rt.objects)

    def test_planned_ticks_are_visible_and_explicit_ticks_win(self):
        rt = self.runtime()
        self.assertIn("default chosen by the planner", rt.summary()["motionAPI"])
        rt.core_rules = None
        self.assertIn("default 8", rt.summary()["motionAPI"])
        lm = self.motion("robocasa-panda-omron")
        wps = [dict(base=[0., .1, 0.]), dict(joints={"lift": .8}, gripper="open"),
               dict(gripper="close", ticks=100)]
        rec = lm.predict(dict(waypoints=wps))
        self.assertTrue(rec["feasible"])
        self.assertEqual(self.rules.plan.call_args_list, [
            call(False, True, False, 3), call(True, False, True, 3)])
        self.assertEqual([p["ticks"] for p in rec["plan"]["commands"]], [7, 7, 100])
        self.assertEqual(rec["plan"]["ticks"], 114)
        self.assertEqual(rec["plan"]["waypoints"], wps)
        self.assertEqual(lm.rt.hooks.event.call_args.args[1]["plan"], rec["plan"])
        lm.rt.audit.assert_any_call("core", function="plan", before=8, after=7)

    def test_ordinary_validation_precedes_timing(self):
        lm = self.motion()
        rec = lm.predict(dict(waypoints=[dict(gripper="open"), dict(gripper="open", ticks=101)]))
        self.assertFalse(rec["feasible"])
        self.rules.plan.assert_not_called()
        lm.rt.hooks.event.assert_not_called()
        lm.rt.link.command.assert_not_called()

    def test_timing_error_blocks_plan_or_first_command(self):
        for function, invalid in (("plan", 17), ("plan", False), ("plan", ValueError("bad plan")),
                                  ("execute", 5), ("execute", 0), ("execute", True),
                                  ("execute", ValueError("bad interval"))):
            with self.subTest(fn=function, invalid=invalid):
                lm = self.motion()
                getattr(self.rules, function).side_effect = [invalid]
                if function == "plan":
                    with self.assertRaises(ValueError):
                        lm.atomic("gripper", dict(action="open"))
                else:
                    job = lm.atomic("gripper", dict(action="open", ticks=9))
                    self.assertEqual(job["state"], "failed")
                    self.assertEqual(job["postcondition"]["ticks"], 0)
                lm.rt.link.command.assert_not_called()
                self.clock.assert_not_called()

    def test_chunking_keeps_one_command_and_total_time(self):
        lm = self.motion()
        job = lm.atomic("move_tcp_delta", dict(dx=.01))
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["postcondition"]["ticks"], 7)
        self.rules.plan.assert_called_once_with(False, False, True, 1)
        self.assertEqual(self.rules.execute.call_args_list, [
            call(remaining, False, False, True) for remaining in (7, 4, 1)])
        self.assertEqual([round(c.args[2]["seconds"] * 20) for c in self.clock.call_args_list],
                         [3, 3, 1])
        lm.rt.link.command.assert_called_once()
        lm.rt.audit.assert_any_call("core", function="execute", before=1, after=1)
        self.assertEqual([c.args[0] for c in lm.rt.hooks.event.call_args_list],
                         ["on_plan", "on_motion", "on_motion", "on_motion"])

    def test_veto_and_stop_remain_authoritative(self):
        lm = self.motion()
        lm.rt.hooks.event.side_effect = [{}, {}, dict(action="pause", reason="inspect")]
        job = lm.atomic("gripper", dict(action="close", ticks=10))
        self.rules.plan.assert_not_called()
        self.rules.execute.assert_called_once_with(10, True, False, False)
        self.assertEqual(job["state"], "stopped")
        self.assertEqual(job["postcondition"]["ticks"], 3)
        lm.rt.link.command.assert_called_once()
        lm = self.motion()
        self.rules.execute.side_effect = lambda *_: lm.rt._stop_event.set() or 1
        job = lm.atomic("gripper", dict(action="close"))
        self.assertEqual(job["state"], "stopped")
        lm.rt.link.command.assert_not_called()

    def test_dual_arm_timing_is_fixed(self):
        for group in ("robotwin", "robodojo"):
            with self.subTest(group=group):
                # A gripper-only command needs no model-specific kinematics.
                lm = self.motion("robotwin-aloha-agilex")
                lm.rt.robot.group = group
                job = lm.atomic("gripper", dict(action="open", arm="R"))
                self.assertEqual(job["state"], "succeeded")
                self.assertEqual(job["postcondition"]["ticks"], 1)
                self.rules.plan.assert_not_called()
                self.rules.execute.assert_not_called()
                lm.rt.link.command.assert_called_once_with({"gripper": {"R": "open"}})
                self.clock.assert_not_called()
