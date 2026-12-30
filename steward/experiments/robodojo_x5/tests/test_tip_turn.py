"""Exercise the staging loop across the last unobstructed view."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from controller import hang, servo
from controller.monitor import ExecutionMonitor, Sample, Status


class ExteriorTurn(TestCase):
    def simulate(self, *, direct=0, confirmed=True, used=True):
        # At a 55 mm standoff the first capped translation is insufficient to
        # center. The opposite camera can see both rails only after that move.
        hook = {"tip": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0])}
        tcp = np.eye(4)
        tcp[:3, 3] = [0.055, 0.012, 0.765]
        b = SimpleNamespace(step=115, tcp={"right": tcp}, gap={"right": 4.7}, done=False)
        events = []

        def read(phase):
            p = b.tcp["right"][:3, 3]
            b.spatial = dict(
                normalAgeSteps=0,
                directAgeSteps=direct,
                graspPose={"used": used},
                planeEvidence={"confirmed": ["left"] if confirmed and b.step == 121 else []},
            )
            return servo.Reading(b.step, np.zeros(3), -1000 * p[0], abs(1000 * p[1]), 4.7)

        def move(phase, target):
            b.step += 6
            b.tcp["right"] = target.copy()
            events.append((phase, b.step))

        def correct(z):
            if b.spatial["planeEvidence"]["confirmed"]:
                events.append(("turn", b.step))
                b.step += 5
                return read("after-pivot")
            return z

        result, _ = servo.approach(
            b,
            "right",
            hook,
            None,
            read,
            move,
            lambda path: None,
            lambda eye: hang.adjusted(tcp, hook, eye),
            lambda *args: None,
            read("entry"),
            correct=correct,
        )
        self.assertAlmostEqual(result.travel, -4.0)
        return events

    def test_turn_when_visible_before_final_center(self):
        self.assertEqual(self.simulate()[:3], [("center", 121), ("turn", 121), ("center", 132)])
        for args in [dict(direct=1), dict(confirmed=False), dict(used=False)]:
            self.assertNotIn("turn", [phase for phase, _ in self.simulate(**args)])

    def test_stall_is_not_an_insertion_shortfall_or_permission(self):
        def evaluate(**extra):
            values = dict(
                step=180,
                remaining=620,
                final_approach=True,
                missed=True,
                recoverable=True,
                requested_mm=12,
                advanced_mm=0,
                grip_ok=True,
                observed=True,
                sources=1,
                sigma_mm=1.5,
            )
            return ExecutionMonitor().assess(Sample(**dict(values, **extra)))

        decision = evaluate()
        self.assertEqual(decision.request, "backoff_realign")
        self.assertEqual(decision.reason, "approach_stalled")
        for bad in [
            dict(sources=0),
            dict(advanced_mm=9),
            dict(sigma_mm=5),
            dict(recoverable=False),
            dict(grip_ok=False),
            dict(observed=False),
        ]:
            self.assertEqual(evaluate(**bad).status, Status.SAFETY_STOP)
