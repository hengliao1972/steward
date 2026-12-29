"""Chronological, offline checks for advisory requests. No simulator."""

from dataclasses import replace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from controller import witness
from controller.monitor import ExecutionMonitor, Limits, Sample, Status
from monitor_replay import classify, replay

from .archive import root


class MonitorTests(TestCase):
    def test_loss_resets_on_observation(self):
        monitor = ExecutionMonitor()
        sample = Sample(1, 200, observed=False)
        self.assertEqual(monitor.assess(sample).status, Status.LOCAL_RECOVERY)
        self.assertEqual(monitor.assess(Sample(2, 199, observed=True)).status, Status.CONTINUE)
        self.assertEqual(monitor.assess(replace(sample, step=3)).status, Status.LOCAL_RECOVERY)
        self.assertEqual(monitor.assess(replace(sample, step=4)).request, "independent_view")
        with self.assertRaises(ValueError):
            monitor.assess(replace(sample, step=4))

    def test_view_grace_is_bounded(self):
        monitor = ExecutionMonitor()
        x = Sample(1, 200, observed=False, pending_view=True)
        monitor.assess(x)
        self.assertEqual(monitor.assess(replace(x, step=2)).status, Status.LOCAL_RECOVERY)
        self.assertEqual(monitor.assess(replace(x, step=3)).reason, "tracking_lost")
        self.assertEqual(
            ExecutionMonitor().assess(replace(x, last_view=True)).reason, "tracking_lost"
        )

    def test_one_bad_width_and_one_uncorroborated_jump(self):
        monitor = ExecutionMonitor()
        self.assertEqual(
            monitor.assess(Sample(1, 50, observed=False, scale_ratio=0.4)).reason, "scale_conflict"
        )
        jump = Sample(2, 49, observed=True, innovation_mm=2.5, sources=1)
        self.assertEqual(monitor.assess(jump).reason, "center_jump")
        self.assertEqual(monitor.assess(replace(jump, step=3, sources=2)).status, Status.CONTINUE)

    def test_retries_require_permission_and_progress(self):
        x = Sample(11, 280, recoverable=True, requested_mm=4, advanced_mm=-0.2, goal_error_mm=33)
        self.assertEqual(ExecutionMonitor().assess(x).reason, "unreached")
        monitor = ExecutionMonitor(Limits(retries=2))
        self.assertEqual(monitor.assess(x).status, Status.LOCAL_RECOVERY)
        self.assertEqual(
            monitor.assess(Sample(22, 269, at_retry_pose=True, orientation_confirmed=True)).status,
            Status.CONTINUE,
        )
        self.assertEqual(
            monitor.assess(replace(x, step=33, goal_error_mm=32)).reason, "no_progress"
        )
        self.assertEqual(
            ExecutionMonitor(Limits(retries=2)).assess(replace(x, recoverable=False)).reason,
            "unreached",
        )

    def test_entry_check_does_not_override_a_stroke_limit(self):
        x = Sample(11, 200, observed=True, recoverable=True, lateral_mm=4.1, entry_limit_mm=3)
        self.assertEqual(ExecutionMonitor().assess(x).request, "backoff_realign")
        self.assertEqual(
            ExecutionMonitor().assess(replace(x, lateral_mm=3)).status, Status.CONTINUE
        )
        for kwargs in [
            dict(grip_ok=False),
            dict(observed=False),
            dict(recoverable=False),
            dict(lateral_mm=None),
            dict(entry_limit_mm=float("nan")),
        ]:
            self.assertEqual(
                ExecutionMonitor().assess(replace(x, **kwargs)).status, Status.SAFETY_STOP
            )
        self.assertEqual(
            ExecutionMonitor(Limits(max_lateral_mm=3)).assess(x).status, Status.SAFETY_STOP
        )

    def test_risk_precedes_request(self):
        x = Sample(1, 100, required_steps=150, observed=False, last_view=True)
        for kwargs in [
            dict(safe=False),
            dict(grip_ok=False),
            dict(sigma_mm=float("nan")),
            dict(lateral_mm=3.1),
            dict(sources=-1),
        ]:
            decision = ExecutionMonitor(Limits(max_lateral_mm=3)).assess(replace(x, **kwargs))
            self.assertEqual(decision.status, Status.SAFETY_STOP)
            self.assertIsNone(decision.request)

    def test_budget_has_same_strict_boundary_as_planner(self):
        plan = object()
        with patch.object(witness, "staging_candidate", return_value=(plan, 226)):
            for step, permitted in [(573, True), (574, False), (577, False)]:
                b = type("Board", (), {"step": step})()
                r = witness.staging_plan(b, *([None] * 7))
                self.assertIs(r, plan if permitted else None)
                d = ExecutionMonitor().assess(Sample(step, 800 - step, required_steps=226))
                self.assertEqual(
                    d.status, Status.CONTINUE if permitted else Status.NEEDS_ASSISTANCE
                )

    def test_one_first_alert_per_receipt(self):
        rows = [
            dict(status=s, sample=dict(step=i))
            for i, s in enumerate(
                (Status.LOCAL_RECOVERY, Status.NEEDS_ASSISTANCE, Status.SAFETY_STOP)
            )
        ]
        self.assertEqual(classify(rows, True, 5), ("early", 4))
        self.assertEqual(classify(rows, False, 5), ("false_alarm", 4))
        self.assertEqual(classify(rows[:1], True, 5), ("missed", None))
        self.assertEqual(classify(rows[:2], True, 1), ("same_step", 0))

    def test_single_sample_without_lookahead(self):
        monitor = ExecutionMonitor(Limits(retries=1))
        a = monitor.assess(Sample(173, 627, missed=True, recoverable=True))
        self.assertEqual(a.status, Status.LOCAL_RECOVERY)
        b = monitor.assess(Sample(193, 607, at_retry_pose=True, orientation_confirmed=False))
        self.assertEqual(b.request, "measure_orientation")


class RecordedMonitorTests(TestCase):
    @skipUnless(root and (root / "isa-03-repeat/layout-09").is_dir(), "requires repeated 09")
    def test_orientation_before_second_contact(self):
        episode = replay(root / "isa-03-repeat/layout-09")
        move = episode["actions"][-1]
        self.assertEqual(move["lead"], 68)
        alert = move["alert"]
        self.assertEqual(alert["sample"]["step"], 193)
        self.assertEqual(alert["normalAgeSteps"], 74)
        self.assertEqual(alert["request"], "measure_orientation")
        self.assertEqual(alert["episode"], episode["episode"])
        self.assertNotIn("score", alert)
        self.assertNotIn("failed", alert)

    @skipUnless(root and (root / "isa-02/layout-21").is_dir(), "requires continuous 21")
    def test_spare_view_prevents_false_alarm(self):
        calls = replay(root / "isa-02/layout-21")["actions"]
        self.assertTrue(all(c["alert"] is None for c in calls))
        self.assertEqual(calls[2]["baselineLabel"], "false_alarm")
        self.assertEqual(calls[2]["baselineLead"], 32)
        self.assertEqual(calls[2]["samples"][-1]["status"], Status.CONTINUE)
        self.assertLess(calls[1]["samples"][-1]["sample"]["lateral_mm"], 1)

    @skipUnless(root and (root / "isa-03/layout-21").is_dir(), "requires segmented 21")
    def test_pose_cost_recomputed(self):
        action = replay(root / "isa-03/layout-21")["actions"][-1]
        x = action["alert"]["sample"]
        self.assertEqual((x["step"], x["required_steps"], x["remaining"]), (577, 226, 223))
        self.assertEqual(action["alert"]["reason"], "budget")
