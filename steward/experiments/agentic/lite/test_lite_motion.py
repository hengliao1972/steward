"""Exercise LiteMotion on public body profiles with a fake clock and robot port."""
import math
import threading
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from steward.ego.lite_port_motion import Rig, xyzq, pose
from steward.ego import lite_motion as m


def setup(body="libero-mounted-panda"):
    rig = Rig(body)
    j = rig.arm.get("home", {k: sum(v)/2 for k, v in rig.arm["limits"].items()}).copy()
    if body.startswith("robocasa"):
        j.update(lift=1.1, reach=.25, wrist_yaw=0., wrist_pitch=.2, wrist_roll=-.3)
    odom = dict(x=0., y=0., yaw=math.pi/2 if body.startswith("robocasa") else 0.)
    state = dict(joints=j, odometry=odom, stamp=.5)
    for key in rig.tips:
        dest = {"tcp": "tcp", "tcp_L": "tcp_left", "tcp_R": "tcp_right"}[key]
        state[dest] = xyzq(rig.tip(key, j, odom))
    robot = NS(group=body.split("-")[0], state=lambda: deepcopy(state),
               id={"joints":list(j)},rig=rig)
    binding = NS(serial=threading.RLock(), generation=0, local=threading.local(), _require=Mock())
    def invalidate():
        with binding.serial:
            binding.generation += 1
    binding.invalidate_receipts=invalidate
    runtime = NS(robot=robot, binding=binding, _stop_event=threading.Event(),
                 audit=Mock(), after_motion=Mock(), _check_control=Mock(), trial_clock=None,
                 programs={}, hooks=NS(revision=1,event=Mock(return_value={}),active=True),
                 corrections=NS(revision=0, snapshot=lambda:[]),
                 link=NS(command=Mock(return_value={"ok":True}),url="test"))
    return m.LiteMotion(runtime)


class TestLite(unittest.TestCase):
    def setUp(self):
        clock=patch.object(m, "call")
        self.addCleanup(clock.stop)
        self.ticks=clock.start()

    def test_bridge_commands_and_limits(self):
        from experiments.agentic.hooks import port_motion

        for body, wp, ticks in (
            ("libero-mounted-panda", {"tcp": [.4, .01, .1], "ticks": 20}, 20),
            ("robotwin-aloha-agilex", {"gripper_right": "close"}, 1),
            ("robocasa-panda-omron", {"base": [0., .1, .2]}, 8),
        ):
            with self.subTest(body=body):
                lm = setup(body)
                commands = port_motion.prepare(lm.rt.robot, [wp], [])
                rec = lm.predict({"waypoints": [wp]})
                self.assertEqual(rec["plan"]["commands"], commands)
                self.assertEqual(rec["plan"]["ticks"], ticks)
                invalid = [dict(wp, ticks=101)]
                with self.assertRaises(ValueError) as err:
                    port_motion.prepare(lm.rt.robot, invalid, [])
                self.assertEqual(lm.predict({"waypoints": invalid})["issues"], [str(err.exception)])

    def test_program_receipt(self):
        lm=setup()
        lm.rt.programs["prog"]=dict(generation=0, version=1, frame="f1",
            waypoints=[dict(tcp=[.4,.01,.1],ticks=10),dict(gripper="close")])
        token=lm.predict(dict(program_id="prog"))["id"]
        before=lm.predict(dict(waypoints=[dict(gripper="open")]))["id"]
        job=lm.wait(lm.run(token)["id"])
        self.assertEqual(job["state"],"succeeded")
        self.assertEqual(lm.rt.link.command.call_count,2)
        self.assertEqual(self.ticks.call_count,5)
        self.assertEqual(lm.rt.hooks.event.call_count,7)  # two plans and five checks
        self.assertEqual(lm.rt.after_motion.call_count,1)
        self.assertTrue(lm.receipt(before)["expired"])
        for bad in (token,before):
            with self.assertRaises(ValueError):lm.run(bad)
        self.assertFalse(lm.predict(dict(program_id="prog"))["feasible"])
        self.assertFalse(lm.busy())

    def test_plan_veto_and_pause(self):
        lm=setup()
        lm.rt.hooks.event.return_value={"reject":"no"}
        rec=lm.predict({"waypoints":[{"gripper":"open"}]})
        self.assertFalse(rec["feasible"])
        with self.assertRaises(ValueError): lm.run(rec["id"])
        with self.assertRaisesRegex(ValueError,"veto"):lm.atomic("gripper",dict(action="close"))
        lm.rt.hooks.event.side_effect=[{},dict(action="pause",reason="stop")]
        job=lm.atomic("gripper",dict(action="open",owner="hello"))
        self.assertEqual(job["state"],"stopped")
        self.assertEqual(job["postcondition"]["commands"],0)
        lm.rt.link.command.assert_not_called()
        self.ticks.assert_not_called()
        lm.rt._check_control.assert_called_with("hello")

    def test_midway(self):
        lm=setup()
        lm.rt.hooks.event.side_effect=[{},{},dict(action="request_agent",reason="check")]
        job=lm.atomic("move_tcp_delta",dict(dx=.02,ticks=23))
        self.assertEqual(job["state"],"stopped")
        self.assertEqual(job["postcondition"]["ticks"],4)
        self.ticks.assert_called_once()
        c=np.array(lm.rt.link.command.call_args[0][0]["tcp"])
        before=pose(lm.rt.robot.state()["tcp"])
        before[0,3]+=.02
        np.testing.assert_allclose(c,before,atol=1e-9)

    def test_late_and_stale(self):
        lm=setup()
        for mutate in (lambda rec:rec.update(expiresAt=0),
                       lambda rec:setattr(lm.rt.hooks,"revision",2),
                       lambda rec:setattr(lm.rt.corrections,"revision",1)):
            rid=lm.predict(dict(waypoints=[dict(gripper="open")]))["id"]
            mutate(lm.receipts[rid])
            with self.assertRaises(ValueError):lm.run(rid)
        lm.rt.link.command.assert_not_called()

    def test_mobile(self):
        lm=setup("robocasa-panda-omron")
        for verb,body in [("base_delta",dict(dyaw=.53)),("base_delta",dict(dx=.15,dy=.15)),
                          ("move_tcp_delta",dict(dx=.04)),("move_tcp_delta",dict(dz=.14)),
                          ("move_tcp_delta",dict(dz=float("nan"))),("gripper",dict(action="release"))]:
            with self.assertRaises(ValueError):lm.atomic(verb,body)
        lm.rt.link.command.assert_not_called()
        j=lm.atomic("move_tcp_delta",dict(dy=.04,dz=-.02,dyaw=.13))
        self.assertEqual(j["state"],"succeeded")
        target=lm.rt.link.command.call_args[0][0]["joints"]
        self.assertAlmostEqual(target["reach"],.29)
        self.assertAlmostEqual(target["lift"],1.08)
        self.assertEqual(target["wrist_pitch"],.2)
        self.assertEqual(target["wrist_roll"],-.3)
        self.assertEqual(target["wrist_yaw"],.13)
        j=lm.atomic("base_delta",dict(dy=.13,dyaw=.33))
        self.assertEqual(j["state"],"succeeded")
        self.assertEqual(lm.rt.link.command.call_args[0][0],dict(base=[0.,.13,math.pi/2+.33]))

    def test_robotwin(self):
        lm=setup("robotwin-aloha-agilex")
        with self.assertRaises(ValueError):lm.atomic("gripper",dict(action="open"))
        with self.assertRaises(ValueError):lm.atomic("base_delta",dict(dx=.10))
        job=lm.atomic("gripper",dict(action="close",arm="L"))
        self.assertEqual(job["state"],"succeeded")
        self.assertEqual(lm.rt.link.command.call_args[0][0],dict(gripper={"L":"close"}))
        job=lm.atomic("move_tcp_delta",dict(dx=.003,arm="R"))
        self.assertEqual(job["state"],"succeeded")
        self.assertEqual(len(lm.rt.link.command.call_args[0][0]["joints"]),6)
        self.ticks.assert_not_called()


if __name__=='__main__':
    unittest.main()
