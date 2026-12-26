"""Exercise LiteMotion on public body profiles with a fake clock and robot port."""
import math
import threading
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from steward.ego.lite_port_motion import Rig, base_pose, rigid, rotation, xyzq, pose
from steward.ego import lite_motion as m


def setup(body="libero-mounted-panda", move_on_command=True):
    rig = Rig(body)
    j = rig.arm.get("home", {k: sum(v)/2 for k, v in rig.arm["limits"].items()}).copy()
    if body.startswith("robocasa"):
        j.update(lift=1.1, reach=.25, wrist_yaw=0., wrist_pitch=.2, wrist_roll=-.3)
    odom = dict(x=0., y=0., yaw=math.pi/2 if body.startswith("robocasa") else 0.)
    state = dict(joints=j, odometry=odom, stamp=.5)
    for key in rig.tips:
        dest = {"tcp": "tcp", "tcp_L": "tcp_left", "tcp_R": "tcp_right"}[key]
        state[dest] = xyzq(rig.tip(key, j, odom))
    def _cmd_side_effect(cmd):
        if move_on_command and isinstance(cmd, dict):
            if "base" in cmd:
                bx, by, byaw = cmd["base"]
                state["odometry"].update(x=float(bx), y=float(by), yaw=float(byaw))
            if "tcp" in cmd:
                if isinstance(cmd["tcp"], dict):
                    t_local = rigid(cmd["tcp"]["position"], rotation(cmd["tcp"]["orientation"]))
                    m_tcp = base_pose(state["odometry"]) @ t_local if cmd["tcp"].get("frame") == "base" else t_local
                else:
                    m_tcp = np.asarray(cmd["tcp"], float)
                state["tcp"] = xyzq(m_tcp)
            if "joints" in cmd and isinstance(cmd["joints"], dict):
                state["joints"].update({k: float(v) for k, v in cmd["joints"].items()})
        return {"ok": True}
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
                 link=NS(command=Mock(side_effect=_cmd_side_effect),url="test"))
    return m.LiteMotion(runtime)


class TestLite(unittest.TestCase):
    def setUp(self):
        clock=patch.object(m, "call")
        self.addCleanup(clock.stop)
        self.ticks=clock.start()

    def test_program_receipt(self):
        lm=setup()
        lm.rt.programs["prog"]=dict(generation=0, version=1, frame="f1",
            waypoints=[dict(tcp=[.4,.01,.1],ticks=10),dict(gripper="close")])
        rec=lm.predict(dict(program_id="prog"))
        token=rec["id"]
        self.assertEqual(rec["plan"]["commands"][0]["ticks"],10)
        self.assertEqual(rec["plan"]["commands"][0]["budget_source"],"explicit")
        self.assertEqual(rec["plan"]["commands"][1]["ticks"],25)
        self.assertEqual(rec["plan"]["commands"][1]["budget_source"],"auto")
        before=lm.predict(dict(waypoints=[dict(gripper="open")]))["id"]
        job=lm.wait(lm.run(token)["id"])
        self.assertEqual(job["state"],"succeeded")
        self.assertEqual(lm.rt.link.command.call_count,2)
        # TCP arrives on first chunk (1 wait) + 25 auto gripper ticks -> 7 chunks => 8 wait calls
        self.assertEqual(self.ticks.call_count,8)
        self.assertEqual(lm.rt.hooks.event.call_count,10)  # two plans and eight motion checks
        self.assertEqual(len(job["postcondition"]["waypoint_budgets"]),2)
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
        lm=setup(move_on_command=False)
        lm.rt.hooks.event.side_effect=[{},{},dict(action="request_agent",reason="check")]
        job=lm.atomic("move_tcp_delta",dict(dx=.02,ticks=23))
        self.assertEqual(job["state"],"stopped")
        self.assertEqual(job["postcondition"]["ticks"],4)
        self.ticks.assert_called_once()
        c=np.array(lm.rt.link.command.call_args[0][0]["tcp"])
        before=pose(lm.rt.robot.state()["tcp"])
        before[0,3]+=.02
        np.testing.assert_allclose(c,before,atol=1e-9)

    def test_stationary_robocasa_port_times_out_and_holds(self):
        # strict_arrival fails, sends hold:all, and aborts remaining waypoints.
        lm=setup("robocasa-panda-omron", move_on_command=False)
        rec=lm.predict(dict(waypoints=[dict(base=[0.5, 0.0, math.pi/2], ticks=8, mode="strict_arrival"), dict(gripper="close")]))
        job=lm.wait(lm.run(rec["id"])["id"])
        self.assertEqual(job["state"], "failed")
        self.assertIn("waypoint 0 timeout", job["log"])
        cmds = [c[0][0] for c in lm.rt.link.command.call_args_list]
        self.assertFalse(any("gripper" in c for c in cmds))
        self.assertIn({"hold": "all"}, cmds)

        # Default arrival logs timeout telemetry and continues remaining waypoints (matching Bridge).
        lm2=setup("robocasa-panda-omron", move_on_command=False)
        rec2=lm2.predict(dict(waypoints=[dict(base=[0.5, 0.0, math.pi/2], ticks=8), dict(gripper="close")]))
        job2=lm2.wait(lm2.run(rec2["id"])["id"])
        self.assertEqual(job2["state"], "succeeded")
        self.assertIn("waypoint 0 timeout", job2["log"])
        cmds2 = [c[0][0] for c in lm2.rt.link.command.call_args_list]
        self.assertTrue(any("gripper" in c for c in cmds2))
        self.assertEqual(cmds2[-1], {"hold": "all"})

        # Pause/interruption on RoboCasa must also release latched targets via hold:all.
        lm3=setup("robocasa-panda-omron", move_on_command=False)
        lm3.rt.hooks.event.side_effect=[{}, {}, dict(action="pause", reason="stop")]
        rec3=lm3.predict(dict(waypoints=[dict(base=[0.5, 0.0, math.pi/2], ticks=16)]))
        job3=lm3.wait(lm3.run(rec3["id"])["id"])
        self.assertEqual(job3["state"], "stopped")
        self.assertEqual(lm3.rt.link.command.call_args_list[-1][0][0], {"hold": "all"})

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
        for verb,body in [("base_delta",dict(dyaw=3.20)),("base_delta",dict(dx=1.20,dy=1.20)),
                          ("move_tcp_delta",dict(dz=.14)),("move_tcp_delta",dict(dyaw=.53)),
                          ("move_tcp_delta",dict(dz=float("nan"))),("gripper",dict(action="release"))]:
            with self.assertRaises(ValueError):lm.atomic(verb,body)
        lm.rt.link.command.assert_not_called()
        # Full 3D lateral + diagonal move_tcp_delta is now supported on RoboCasa via move_tcp.
        j=lm.atomic("move_tcp_delta",dict(dx=.04,dy=.04,dz=-.02,dyaw=.13))
        self.assertEqual(j["state"],"succeeded")
        self.assertEqual(j["postcondition"]["failure_reason"],"ok")
        motion_cmds=[c[0][0] for c in lm.rt.link.command.call_args_list]
        tcp_cmd=motion_cmds[0]["tcp"]
        self.assertEqual(tcp_cmd["action"],"move_tcp")
        self.assertEqual(tcp_cmd["frame"],"base")
        self.assertEqual(motion_cmds[-1],{"hold":"all"})
        lm.rt.link.command.reset_mock()
        # Single-call 180-deg base turn + 0.45 m translation is supported
        j=lm.atomic("base_delta",dict(dy=.45,dyaw=3.14))
        self.assertEqual(j["state"],"succeeded")
        self.assertEqual(lm.rt.link.command.call_args_list[0][0][0],dict(base=[0.,.45,math.pi/2+3.14]))
        self.assertEqual(lm.rt.link.command.call_args_list[-1][0][0],{"hold":"all"})

    def test_robodojo_gripper_runs_one_synchronous_action(self):
        lm = setup("robodojo-arx-x5")
        with self.assertRaises(ValueError):
            lm.atomic("gripper", dict(action="close", arm="L", ticks=3))
        job = lm.atomic("gripper", dict(action="close", arm="L"))
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["postcondition"]["ticks"], 1)
        lm.rt.link.command.assert_called_once_with({"gripper": {"L": "close"}})
        self.ticks.assert_not_called()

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
        self.assertEqual(job["postcondition"]["waypoint_budgets"][0]["budget_source"],"synchronous")
        self.assertEqual(job["postcondition"]["waypoint_budgets"][0]["ticks"],1)
        self.ticks.assert_not_called()

    def test_auto_and_explicit_tick_budgets_in_lite_motion(self):
        lm=setup("robocasa-panda-omron")
        # Initial odom is (0, 0, pi/2). Move 0.5 m in +Y, then 1.5 m further in +Y, then explicit 12 ticks.
        rec=lm.predict(dict(waypoints=[
            dict(base=[0.0, 0.5, math.pi/2]),
            dict(base=[0.0, 2.0, math.pi/2]),
            dict(base=[0.0, 2.5, math.pi/2], ticks=12),
        ]))
        self.assertTrue(rec["feasible"])
        cmds=rec["plan"]["commands"]
        self.assertEqual([c["ticks"] for c in cmds], [46, 120, 12])
        self.assertEqual([c["budget_source"] for c in cmds], ["auto", "auto", "explicit"])
        self.assertTrue(rec["plan"]["budget_clamped"])

        # Long move clamps at 120 auto ticks and reports budget_clamped=True
        rec_long=lm.predict(dict(waypoints=[dict(base=[0.0, 6.0, math.pi/2])]))
        self.assertTrue(rec_long["feasible"])
        self.assertEqual(rec_long["plan"]["commands"][0]["ticks"], 120)
        self.assertTrue(rec_long["plan"]["commands"][0]["budget_clamped"])
        self.assertTrue(rec_long["plan"]["budget_clamped"])

        # Explicit ticks up to 400 are allowed; 401 is rejected
        rec_400=lm.predict(dict(waypoints=[dict(base=[0.0, 0.2, math.pi/2], ticks=400)]))
        self.assertTrue(rec_400["feasible"])
        self.assertEqual(rec_400["plan"]["commands"][0]["ticks"], 400)
        self.assertEqual(rec_400["plan"]["commands"][0]["budget_source"], "explicit")
        rec_401=lm.predict(dict(waypoints=[dict(base=[0.0, 0.2, math.pi/2], ticks=401)]))
        self.assertFalse(rec_401["feasible"])

    def test_robocasa_se3_tcp_mode_and_keep_arm_in_lite_motion(self):
        lm=setup("robocasa-panda-omron")
        # Initial odom is (0, 0, pi/2); local +X is +Y, local +Y (left) is -X.
        # Lateral + diagonal 3D TCP targets with arbitrary orientation, contact mode, keep_arm, and dwell.
        q_tilt=[math.cos(0.3), math.sin(0.3), 0.0, 0.0]
        rec=lm.predict(dict(waypoints=[
            dict(tcp=dict(p=[-0.25, 0.55, 1.05], q=q_tilt)),
            dict(tcp=[-0.25, 0.65, 1.05], mode="contact"),
            dict(gripper="close", keep_arm=True),
            dict(tcp=[-0.25, 0.65, 0.95], mode="dwell", ticks=16),
        ]))
        self.assertTrue(rec["feasible"], rec.get("issues"))
        cmds=rec["plan"]["commands"]
        self.assertEqual([c["mode"] for c in cmds], ["arrival", "contact", "arrival", "dwell"])
        self.assertEqual(cmds[0]["command"]["tcp"]["action"], "move_tcp")
        self.assertEqual(cmds[0]["command"]["tcp"]["frame"], "base")
        np.testing.assert_allclose(cmds[0]["command"]["tcp"]["position"], [0.55, 0.25, 1.05], atol=1e-9)
        self.assertTrue(cmds[2]["command"].get("keep_arm"))
        self.assertEqual(cmds[3]["ticks"], 16)
        self.assertEqual(cmds[3]["budget_source"], "explicit")

        # Out-of-reach 3D TCP returns structured constraints and invalid mode is marked infeasible
        rec_far=lm.predict(dict(waypoints=[dict(tcp=[0.0, 1.8, 1.0])]))
        self.assertFalse(rec_far["feasible"])
        self.assertTrue(rec_far["constraints"])
        self.assertEqual(rec_far["constraints"][0]["waypoint_index"], 0)
        self.assertEqual(rec_far["constraints"][0]["name"], "horizontal_reach_m")
        self.assertGreater(rec_far["constraints"][0]["excess"], 0.0)
        self.assertIn("base=", rec_far["constraints"][0]["suggestion"])
        rec_bad_mode=lm.predict(dict(waypoints=[dict(gripper="open", mode="slam")]))
        self.assertFalse(rec_bad_mode["feasible"])

    def test_optional_plugin_in_universal_lite_only(self):
        lm = setup("robocasa-panda-omron")
        rt = lm.rt
        rt.require_plugin = False
        rt.hooks.active = False
        # Without custom plugin installed, LiteMotion predict and run succeed
        rec = lm.predict(dict(waypoints=[dict(gripper="open")]))
        self.assertTrue(rec["feasible"])
        self.assertEqual(rec["constraints"], [])
        job = lm.run(rec["id"])
        done = lm.wait(job["id"], 10.)
        self.assertEqual(done["state"], "succeeded")
        # With require_plugin=True (default for UniversalPlus), inactive plugin still fails
        rt.require_plugin = True
        rec_req = lm.predict(dict(waypoints=[dict(gripper="open")]))
        self.assertFalse(rec_req["feasible"])
        self.assertIn("inactive", rec_req["issues"][0].lower())

    def test_robocasa_gripper_early_exit_and_stall_protection(self):
        # 1. Combined tcp + gripper exits early on arrival (4 ticks, NOT 60 ticks!)
        lm = setup("robocasa-panda-omron")
        wp = dict(tcp=lm.rt.robot.state()["tcp"], gripper="open", ticks=60)
        rec = lm.predict(dict(waypoints=[wp]))
        job = lm.wait(lm.run(rec["id"])["id"], 10.)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["postcondition"]["ticks"], 4)
        self.assertEqual(job["log"], ["waypoint 0 arrived"])

        # 2. Stationary/blocked base triggers stall early-exit in 20 ticks (NOT 100 ticks!)
        lm2 = setup("robocasa-panda-omron")
        lm2.rt.link.command.side_effect = None
        lm2.rt.link.command.return_value = {"ok": True}
        # Default arrival mode preserves full tick budget (never false-aborts slow LIBERO OSC pushes)
        rec2_def = lm2.predict(dict(waypoints=[dict(base=[0.0, 0.5, math.pi / 2], ticks=24)]))
        job2_def = lm2.wait(lm2.run(rec2_def["id"])["id"], 10.)
        self.assertEqual(job2_def["state"], "succeeded")
        self.assertEqual(job2_def["postcondition"]["ticks"], 24)
        self.assertEqual(job2_def["postcondition"]["failure_reason"], "partial_progress")

        # Explicit abort_on_stall=True (or mode='strict_arrival') aborts stalled motion at 20 ticks
        rec2 = lm2.predict(dict(waypoints=[dict(base=[0.0, 0.5, math.pi / 2], ticks=100, abort_on_stall=True)]))
        job2 = lm2.wait(lm2.run(rec2["id"])["id"], 10.)
        self.assertEqual(job2["state"], "failed")
        self.assertEqual(job2["postcondition"]["failure_reason"], "stalled")
        self.assertEqual(job2["postcondition"]["ticks"], 20)
        self.assertEqual(job2["log"], ["waypoint 0 stalled"])

        # 3. Contact mode does NOT stall-abort or gripper-early-exit even when at target/stationary
        rec3 = lm2.predict(dict(waypoints=[dict(base=[0.0, 0.5, math.pi / 2], gripper="close", mode="contact", ticks=24)]))
        job3 = lm2.wait(lm2.run(rec3["id"])["id"], 10.)
        self.assertEqual(job3["state"], "succeeded")
        self.assertEqual(job3["postcondition"]["ticks"], 24)

        # 4. Steady slow motion (+3mm/chunk = +9mm over 12-tick window) does NOT false-stall
        from unittest.mock import patch
        import copy as _copy
        from steward.ego import lite_motion as _lm_mod
        lm3 = setup("robocasa-panda-omron")
        lm3.rt.link.command.side_effect = None
        lm3.rt.link.command.return_value = {"ok": True}
        st3 = lm3.rt.robot.state()
        def _step_slow(*_a, **_kw):
            st3["odometry"]["y"] += 0.003
        lm3.rt.robot.state = lambda: _copy.deepcopy(st3)
        with patch.object(_lm_mod, "call", side_effect=_step_slow):
            rec4 = lm3.predict(dict(waypoints=[dict(base=[0.0, 0.5, math.pi / 2], ticks=28)]))
            job4 = lm3.wait(lm3.run(rec4["id"])["id"], 10.)
        self.assertNotEqual(job4["postcondition"]["failure_reason"], "stalled")
        self.assertEqual(job4["postcondition"]["ticks"], 28)

    def test_orient_from_vectors_and_stop_on_contact_n(self):
        from steward.ego.lite_port_motion import orient_from_vectors
        from unittest.mock import patch
        import copy as _copy
        import sys
        from pathlib import Path
        hooks_dir = str(Path(__file__).resolve().parents[1] / "hooks")
        if hooks_dir not in sys.path:
            sys.path.insert(0, hooks_dir)
        from geometry_helpers import orient_tcp
        from steward.ego import lite_motion as _lm_mod

        # 1. Matches PandaOmron TOOL_DOWN when approach=[0,0,-1], jaw_axis=[0,1,0] (local +X is PandaOmron finger slide axis!)
        r_down = orient_from_vectors([0, 0, -1], [0, 1, 0], group="robocasa")
        np.testing.assert_allclose(r_down, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(r_down)), 1.0, places=9)

        # 2. Bar-straddle (approach=[0,0,-1], jaw_axis=[0,1,0]) & horizontal grasp (approach=[1,0,0], jaw_axis=[0,1,0])
        r_bar = orient_from_vectors([0, 0, -1], [0, 1, 0], group="robocasa")
        np.testing.assert_allclose(r_bar[:, 2], [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(r_bar[:, 0], [0, 1, 0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(r_bar)), 1.0, places=9)
        r_horiz = orient_from_vectors([1, 0, 0], [0, 1, 0], group="robocasa")
        np.testing.assert_allclose(r_horiz[:, 2], [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(r_horiz[:, 0], [0, 1, 0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(r_horiz)), 1.0, places=9)
        # 180-deg symmetric minimum-roll selection respects ref_rot
        r_flip = orient_from_vectors([1, 0, 0], [0, 1, 0], group="robocasa", ref_rot=orient_from_vectors([1, 0, 0], [0, -1, 0], group="robocasa"))
        np.testing.assert_allclose(r_flip[:, 0], [0, -1, 0], atol=1e-9)

        # orient_tcp matches orient_from_vectors
        q_bar = orient_tcp([0, 0, -1], [0, 1, 0])
        from steward.ego.lite_port_motion import rotation
        np.testing.assert_allclose(rotation(q_bar), r_bar, atol=1e-5)

        # Parallel vectors raise ValueError
        with self.assertRaises(ValueError):
            orient_from_vectors([0, 0, -1], [0, 0, 1])

        # 3. Waypoint with semantic approach+jaw_axis & stop_on_contact_n stops cleanly on force threshold
        # Capability-based gate: rejected when port lacks ee_contact telemetry, accepted on ANY port reporting ee_contact
        lm_no_ft = setup("libero-mounted-panda")
        rec_no_ft = lm_no_ft.predict(dict(waypoints=[dict(tcp=dict(p=[0.1, 0.0, 0.3]), mode="contact", stop_on_contact_n=3.0, ticks=20)]))
        self.assertFalse(rec_no_ft["feasible"])

        lm = setup("robocasa-panda-omron")
        lm.rt.link.command.side_effect = None
        lm.rt.link.command.return_value = {"ok": True}
        st = lm.rt.robot.state()
        st["ee_contact"] = {
            "net_force_n": 0.0, "net_force_xyz": [0.0, 0.0, 0.0], "grip_force_n": 0.0,
            "in_contact": False, "left_finger_contact": False, "right_finger_contact": False, "finger_contact_both": False,
        }
        call_n = {"n": 0}
        def _step_contact(*_a, **_kw):
            call_n["n"] += 1
            f = 5.2 if call_n["n"] >= 2 else 0.1
            st["ee_contact"] = {
                "net_force_n": f,
                "net_force_xyz": [0.0, 0.0, f],
                "grip_force_n": 2.0,
                "in_contact": f >= 0.5,
                "left_finger_contact": f >= 0.5,
                "right_finger_contact": f >= 0.5,
                "finger_contact_both": f >= 0.5,
            }
        lm.rt.robot.state = lambda: _copy.deepcopy(st)
        with patch.object(_lm_mod, "call", side_effect=_step_contact):
            rec = lm.predict(dict(waypoints=[dict(
                tcp=dict(p=[-0.1, 0.55, 1.0], approach=[0, 0, -1], jaw_axis=[0, 1, 0]),
                mode="contact",
                stop_on_contact_n=3.0,
                ticks=40,
            )]))
            self.assertTrue(rec["feasible"], rec.get("issues"))
            job = lm.wait(lm.run(rec["id"])["id"], 10.)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["postcondition"]["ticks"], 8)
        cs = job["postcondition"]["contact_summary"]
        self.assertTrue(cs["stopped_on_contact"])
        self.assertAlmostEqual(cs["peak_net_force_n"], 5.2, places=3)
        self.assertTrue(cs["finger_contact_both"])

    def test_phase3_grasp_gate_plateau_and_spatial_helpers(self):
        import copy as _copy
        import json as _json
        import sys as _sys
        import tempfile as _tf
        from pathlib import Path as _Path
        import steward.ego.lite_motion as _lm_mod

        # 1. require_hold grasp-gate aborts remaining waypoints when holding & contact are False
        lm = setup("robocasa-panda-omron")
        lm.rt.link.command.side_effect = None
        lm.rt.link.command.return_value = {"ok": True}
        st = lm.rt.robot.state()
        st["grippers"] = {"gripper": {"state": "closed", "holding": False}}
        st["ee_contact"] = {"net_force_n": 0.0, "in_contact": False, "finger_contact_both": False}
        lm.rt.robot.state = lambda: _copy.deepcopy(st)
        with patch.object(_lm_mod, "call"):
            rec = lm.predict(dict(waypoints=[
                dict(gripper="close", require_hold=True, ticks=8),
                dict(tcp=dict(p=[-0.1, 0.55, 1.15], approach=[0, 0, -1]), ticks=20),
            ]))
            self.assertTrue(rec["feasible"], rec.get("issues"))
            job = lm.wait(lm.run(rec["id"])["id"], 10.)
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["postcondition"]["failure_reason"], "grasp_missed")
        self.assertEqual(job["postcondition"]["commands"], 1)
        self.assertFalse(job["postcondition"]["grasp_summary"]["holding_any"])

        # 2. Non-destructive plateau early-exit in default arrival mode finishes waypoint without failing
        lm2 = setup("libero-mounted-panda")
        lm2.rt.link.command.side_effect = None
        lm2.rt.link.command.return_value = {"ok": True}
        with patch.object(_lm_mod, "call"):
            rec2 = lm2.predict(dict(waypoints=[
                dict(tcp=[0.55, 0.0, 0.95], ticks=80),
                dict(gripper="open", ticks=8),
            ]))
            self.assertTrue(rec2["feasible"], rec2.get("issues"))
            job2 = lm2.wait(lm2.run(rec2["id"])["id"], 10.)
        self.assertEqual(job2["state"], "succeeded")
        self.assertEqual(job2["postcondition"]["commands"], 2)
        self.assertLess(job2["postcondition"]["ticks"], 60)
        self.assertTrue(any(r.get("reason") == "settled_plateau" for r in job2["postcondition"]["waypoint_residuals"]))

        # 3. summarize_cameras exposes _native_objects + _program_tracks (list schema) + check_placement_3d verifies containment
        hooks_dir = str(_Path(__file__).resolve().parents[1] / "hooks")
        if hooks_dir not in _sys.path:
            _sys.path.insert(0, hooks_dir)
        from geometry_helpers import summarize_cameras, check_placement_3d
        with _tf.TemporaryDirectory() as td:
            p = _Path(td)
            np.savez(
                p / "f0.npz",
                depth_mm=np.full((4, 4), 1000, dtype=np.uint16),
                K=np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]]),
                T_odom_camera=np.eye(4),
                camera=np.array("front"),
                robot_json=np.array(_json.dumps({"odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}})),
                native_objects_json=np.array(_json.dumps([
                    {"id": "e:1", "category": "fridge", "position": [2.0, 0.5, 1.0], "sizeM": [0.8, 0.8, 1.6], "lastSeenAgoS": 1.0}
                ])),
                program_tracks_json=np.array(_json.dumps([{"id": "bowl_1", "category": "bowl", "position": [0.5, 0.1, 0.8], "state": "measured"}])),
            )
            s = summarize_cameras(p)
            self.assertIn("_native_objects", s)
            self.assertEqual(s["_native_objects"][0]["category"], "fridge")
            self.assertIn("suggested_base", s["_native_objects"][0]["reach"])
            self.assertIn("_program_tracks", s)
            self.assertEqual(s["_program_tracks"][0]["id"], "bowl_1")
        ok_res = check_placement_3d(
            {"bbox_min": [0.45, 0.05, 0.80], "bbox_max": [0.55, 0.15, 0.88]},
            {"bbox_min": [0.35, -0.05, 0.78], "bbox_max": [0.65, 0.25, 0.81]},
        )
        self.assertTrue(ok_res["placed_ok"])
        bad_res = check_placement_3d(
            {"bbox_min": [0.90, 0.90, 0.80], "bbox_max": [0.95, 0.95, 0.88]},
            {"bbox_min": [0.35, -0.05, 0.78], "bbox_max": [0.65, 0.25, 0.81]},
        )
        self.assertFalse(bad_res["placed_ok"])


if __name__=='__main__':
    unittest.main()
