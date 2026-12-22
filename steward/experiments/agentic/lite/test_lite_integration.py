"""Offline integration checks. The only robot port in these tests is a fake."""
import os
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from steward.ego import lite_motion
from steward.ego import server
from steward.ego.lite_port_motion import Rig
from steward.ego.universal_lite import UniversalLiteRuntime
from steward.net import HttpError


class FakePort:
    url = "invalid://offline-test"

    def __init__(self, body):
        self.body = body
        rig = Rig(body)
        self.commands = []
        self.j = rig.arm.get("home", {k: sum(v)/2 for k, v in rig.arm["limits"].items()}).copy()
        if body.startswith("robocasa"):
            self.j.update(lift=1.1, reach=.25, wrist_yaw=0., wrist_pitch=.2, wrist_roll=-.3)

    def identity(self):
        return dict(embodiment=self.body, robotId="offline", joints=list(self.j),
                    action="RoboTwin" if self.body.startswith("robotwin") else "mock",
                    aliases={"L_joint1": "fl_joint1", "R_joint1": "fr_joint1"})

    def sensors(self):
        return dict(joints=deepcopy(self.j), odometry=dict(x=0., y=0., yaw=0.), stamp=.5,
                    gripper=dict(state="open", holding=False), grippers={}, cameras=[])

    proprioception = sensors

    def command(self, cmd):
        self.commands.append(deepcopy(cmd))
        return {"ok": True}


class TestLiteIntegration(unittest.TestCase):
    def runtime(self, body="libero-mounted-panda", *, legacy=False):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch.object(lite_motion, "call", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        with patch.dict(os.environ, {"STEWARD_LITE_LEGACY_SKILLS": "1" if legacy else "0"}):
            rt = UniversalLiteRuntime(FakePort(body), body=body, out_dir=Path(folder.name))
        self.addCleanup(rt.stop)
        rt._read_proprio()
        self.events = []
        self.pause = True
        rt.cells.sam_cells = 1
        rt.hooks.worker = SimpleNamespace(hooks=["on_estimate","on_plan","on_motion"], close=lambda: None)
        def event(phase, params, execution=None):
            self.events.append((phase, rt.binding.local.skill))
            if phase == "on_motion" and self.pause:
                return dict(action="pause", reason="offline guard")
            return {}
        rt.hooks.event = event
        return rt

    def test_twin_joint_receipt(self):
        rt = self.runtime("robotwin-aloha-agilex")
        j = rt.robot.state()["joints"]
        rec = rt.predict("move_arms", {"waypoints": [{"joints": {"L_joint1": j["fl_joint1"]}}]})
        self.assertTrue(rec["feasible"], rec)
        self.assertEqual(self.events, [("on_plan", "move_arms")])
        job = rt.wait(rt.run(rec["id"])["id"], 3)
        self.assertEqual(job["state"], "stopped", job)
        self.assertEqual(rt.link.commands, [])

    def test_atomic_one_guard(self):
        rt = self.runtime()
        job = rt.actuate_gripper({"action": "open"})
        self.assertEqual(job["state"], "stopped", job)
        self.assertEqual(len(self.events), 2, self.events)
        self.assertEqual(rt.link.commands, [])

    def test_program_requests_stay_out_of_world_replay(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                rt = self.runtime(legacy=legacy)
                with patch.object(server, "JsonServer", side_effect=lambda handlers, **kw: handlers):
                    routes = server.ego_api(rt)
                with (patch.object(rt, "apply") as record,
                      patch.object(rt.cells, "run", return_value={"ok": True})):
                    self.assertTrue(routes["POST", "/ego/perception/python"]({}, {"source": "result = {}"})["ok"])
                    self.assertIn("api", routes["POST", "/ego/estimator/plugin"]({}, {"action": "inspect"}))
                    record.assert_not_called()

    def test_explicit_only(self):
        rt = self.runtime("robocasa-panda-omron")
        with patch.object(server, "JsonServer", side_effect=lambda handlers, **kw: handlers):
            routes = server.ego_api(rt, robot_identity=rt.link.identity())
        ident = routes["GET", "/ego/identity"]({}, {})
        self.assertEqual(ident["skills"], ["move_arms"])
        prefix = "/instance/" + ident["instance"]
        for path in ("/ego/observe", "/ego/explore", "/ego/query", "/ego/match-face", "/clock/sleep"):
            for method in ("GET", "POST"):
                self.assertNotIn((method, path), routes)
                self.assertNotIn((method, prefix + path), routes)
        rt.receipts["old"] = {"id": "old", "skill": "navigate", "feasible": True}
        for func, args in ((rt.predict, ("pick", {})), (rt.run, ("old",)), (rt.receipt, ("old",)),
                           (rt.observe, ()), (rt.explore, ()), (rt.job, ("old",)), (rt.wait, ("old",)),
                           (rt.binding.predict, ("pick", {})), (rt.binding.run, ("old",))):
            with self.assertRaisesRegex(ValueError, "disabled"):
                func(*args)
        for path, args in (("/ego/predict", {"skill": "navigate"}), ("/skill/run", {"receipt": "old"})):
            with self.assertRaises(HttpError) as caught:
                routes["POST", prefix + path]({}, args)
            self.assertEqual(caught.exception.status, 409)
        rec = routes["POST", "/ego/predict"]({}, dict(skill="move_arms", params=dict(waypoints=[dict(gripper="open")])))
        job = routes["POST", "/skill/run"]({}, dict(receipt=rec["id"]))
        self.assertEqual(rt.wait(job["id"], 3)["state"], "stopped")
        self.assertEqual(rt.link.commands, [])
        rt._ego_api_url = "http://localhost"
        self.assertNotIn("atomicApi", rt.summary())
        self.assertNotIn("navigate", rt.summary()["motionAPI"].lower())
        self.assertNotIn("native geometric plan", rt.hooks.manage({"action": "inspect"})["api"])

    def test_inspect_help(self):
        rt = self.runtime(legacy=True)
        inspect = rt.plus_routes()["POST", "/ego/estimator/plugin"]
        api = inspect({}, {"action": "inspect"})["api"]
        self.assertIn("Native manipulation cannot drive the base.", api)
        self.assertIn("ego_base_delta", api)
        self.assertIn("explicit base waypoints", api)
        self.assertNotIn("A mobile base can move inside manipulation skills.", api)
        for callback in ("on_estimate", "on_plan", "on_motion"):
            self.assertIn(callback, api)

    def test_http_native_and_lite_ids(self):
        rt = self.runtime("robocasa-panda-omron", legacy=True)
        with patch.object(server, "JsonServer", side_effect=lambda handlers, **kw: handlers):
            routes = server.ego_api(rt)
        def post(path, **body):
            return routes["POST", path]({}, body)
        def get(path, **query):
            return routes["GET", path](query, {})
        rec = post("/ego/predict", skill="navigate", params=dict(x=.1, y=0.))
        self.assertTrue(rec["feasible"], rec)
        planned = post("/ego/predict", skill="move_arms", params=dict(waypoints=[dict(gripper="open")]))
        self.assertTrue(planned["feasible"], planned)
        native = post("/skill/run", receipt=rec["id"])
        first = post("/skill/wait", job=native["id"], timeoutS=3)
        self.assertEqual(first["state"], "stopped", first)
        self.assertTrue(get("/ego/receipt", id=planned["id"])["expired"])
        with self.assertRaises(HttpError) as caught:
            post("/skill/run", receipt=planned["id"])
        self.assertEqual(caught.exception.status, 409)
        for path, params in (("/ego/base-delta", dict(dx=.05, dy=0., dyaw=0.)),
                             ("/ego/move-tcp-delta", dict(dx=0.,dy=0.,dz=.01)),
                             ("/ego/gripper", dict(action="open"))):
            job = post(path, **params)
            self.assertEqual(job["state"], "stopped", job)
            self.assertEqual(get("/skill/status", job=job["id"])["receipt"], job["receipt"])
            self.assertNotEqual(job["id"], first["id"])
            self.assertEqual(get("/ego/summary")["currentSkill"]["id"], job["id"])
        self.assertEqual(get("/skill/status", job=first["id"])["state"], "stopped")
        self.assertEqual(len(self.events), 9, self.events)
        self.assertEqual(rt.link.commands, [])

    def test_implicit_base_motion_returns_to_agent(self):
        rt = self.runtime("robocasa-panda-omron", legacy=True)
        self.pause = False
        with patch.object(rt, "_execute_explore", side_effect=lambda job: rt._send_cmd({"base":[0.,0.,.2]})):
            job = rt.wait(rt.explore()["id"], 3)
        self.assertEqual(job["state"], "stopped", job)
        self.assertEqual(job["postcondition"]["plugin"]["action"], "request_agent")
        self.assertEqual(rt.link.commands, [])

    def program_receipt(self, rt):
        sample = dict(ok=True, program_id="py1", frame_id="frame1",
                      result={"waypoints": [{"gripper": "open"}]})
        with patch.object(rt.cells.python, "run", return_value=sample):
            reply = rt.cells.run({"source": "result = {}"})
        self.assertTrue(reply["canPlanWaypoints"])
        rec = rt.predict("move_arms", dict(program_id="py1"))
        self.assertTrue(rec["feasible"], rec)
        self.assertEqual(rec["plan"]["programFrame"], "frame1")
        self.assertEqual(rec["plan"]["waypointVersion"], reply["waypointVersion"])
        self.assertFalse(rt.receipt(rec["id"])["expired"])
        return rec

    def test_program_waypoints_expire_across_actions(self):
        rt = self.runtime()
        rec = self.program_receipt(rt)
        job = rt.wait(rt.run(rec["id"])["id"], 3)
        self.assertEqual(job["state"], "stopped", job)
        self.assertFalse(rt.predict("move_arms", dict(program_id="py1"))["feasible"])
        self.assertEqual(rt.link.commands, [])

    def test_reuse_revokes_old_receipt_in_same_generation(self):
        outcomes = {
            "capture_error": RuntimeError("offline sensor unavailable"),
            "code_failed": dict(ok=False, error="program failed"),
            "commit_rejected": dict(ok=False, error="bad measurement",
                                    result={"waypoints": [{"gripper": "close"}]}),
            "no_waypoints": dict(ok=True, result={"feature_count": 0}),
            "empty_waypoints": dict(ok=True, result={"waypoints": []}),
            "new_waypoints": dict(ok=True, result={"waypoints": [{"gripper": "close"}]}),
            "same_waypoints": dict(ok=True, result={"waypoints": [{"gripper": "open"}]}),
        }
        for name, result in outcomes.items():
            with self.subTest(outcome=name):
                rt = self.runtime()
                old = self.program_receipt(rt)
                other = rt.predict("move_arms", dict(waypoints=[{"gripper": "open"}]))
                generation = rt.binding.generation
                fresh = name in ("new_waypoints", "same_waypoints")
                with patch.object(rt.cells.python, "run") as run:
                    if isinstance(result, Exception):
                        run.side_effect = result
                        with self.assertRaisesRegex(RuntimeError, "offline sensor"):
                            rt.cells.run({"reuse": "py1"})
                    else:
                        run.return_value = dict(result, frame_id="frame2", reused_program_id="py1")
                        if result["ok"]:
                            run.return_value["program_id"] = "py1"
                        reply = rt.cells.run({"reuse": "py1"})
                        self.assertEqual(bool(reply.get("canPlanWaypoints")), fresh)
                self.assertEqual(rt.binding.generation, generation)
                self.assertFalse(rt.receipt(other["id"])["expired"])
                self.assertTrue(rt.receipt(old["id"])["expired"])
                with self.assertRaises(ValueError):
                    rt.run(old["id"])
                current = rt.predict("move_arms", dict(program_id="py1"))
                self.assertEqual(current["feasible"], fresh, current)
                if fresh:
                    plan = current["plan"]
                    self.assertEqual(plan["programFrame"], "frame2")
                    self.assertEqual(plan["waypointVersion"], reply["waypointVersion"])
                    self.assertNotEqual(plan["waypointVersion"], old["plan"]["waypointVersion"])
                    self.assertEqual(plan["waypoints"], result["result"]["waypoints"])
                    self.assertFalse(rt.receipt(current["id"])["expired"])
                self.assertEqual(rt.link.commands, [])

    def test_shared_motion_lock(self):
        rt = self.runtime()
        pause, resume = threading.Event(), threading.Event()
        event = rt.hooks.event
        def blocked(phase, *args, **kwargs):
            if phase == "on_motion":
                pause.set()
                resume.wait(3)
            return event(phase, *args, **kwargs)
        rt.hooks.event = blocked
        rec = rt.predict("move_arms", dict(waypoints=[dict(gripper="open")]))
        job = rt.run(rec["id"])
        try:
            self.assertTrue(pause.wait(2))
            for func in (lambda: rt.predict("look_around", {}),
                         lambda: rt.actuate_gripper({"action": "open"}),
                         lambda: rt.cells.run({}),
                         lambda: rt.hooks.manage({"action": "remove"})):
                with self.assertRaises(ValueError):
                    func()
        finally:
            resume.set()
        self.assertEqual(rt.wait(job["id"], 3)["state"], "stopped")
        self.assertFalse(rt.binding.busy())
        self.assertEqual(rt.link.commands, [])

    def test_native_pick(self):
        rt = self.runtime(legacy=True)
        rows = [dict(key="part", label="object", center_m=[.5,0.,.08], size_m=[.05,.05,.10])]
        rt.corrections.commit(rows, "obs_1", .5, dict(stamp=.5, camera=rt._primary_camera))
        tid = rt.corrections.snapshot()[0]["id"]
        rec = rt.predict("pick", {"target": tid})
        self.assertTrue(rec["feasible"] and rec["withinRiskLimit"], rec)
        self.assertEqual(self.events, [("on_plan", "pick")])
        job = rt.wait(rt.run(rec["id"])["id"], 3)
        self.assertEqual(job["state"], "stopped", job)
        self.assertFalse(job["postcondition"]["taskVerified"])
        self.assertIn(("on_motion", "pick"), self.events)
        self.assertEqual(rt.link.commands, [])


if __name__ == "__main__":
    unittest.main()
