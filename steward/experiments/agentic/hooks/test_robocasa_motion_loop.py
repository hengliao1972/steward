"""Unit tests for RoboCasa motion loop closed-loop execution, hold/cancel semantics, and base_planner sandbox exposure."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE / "src"), str(HERE)]
os.environ.setdefault("STEWARD_SOURCE", str(TREE))
if "steward" in sys.modules:
    _pkg_src = str(TREE / "src" / "steward")
    _mod = sys.modules["steward"]
    if hasattr(_mod, "__path__") and _pkg_src not in list(_mod.__path__):
        _mod.__path__.append(_pkg_src)

# Load bridge.py directly as a module (matching test_freshness.py).
_bridge_spec = importlib.util.spec_from_file_location("bridge_motion_under_test", HERE / "bridge.py")
bridge = importlib.util.module_from_spec(_bridge_spec)
_bridge_spec.loader.exec_module(bridge)


def _load_robocasa_port_module():
    """Import robocasa_port.py cleanly with a minimal mujoco stub if mujoco is absent."""
    rc_path = TREE / "benchmarks" / "robocasa" / "robocasa_port.py"
    rc_dir = str(rc_path.parent)
    if rc_dir not in sys.path:
        sys.path.insert(0, rc_dir)
    injected_mujoco = False
    if "mujoco" not in sys.modules:
        stub = types.ModuleType("mujoco")

        def _quat2mat(out, q):
            w, x, y, z = [float(v) for v in q]
            out[:] = [
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            ]

        stub.mju_quat2Mat = _quat2mat
        stub.mju_mat2Quat = lambda out, m: out.__setitem__(slice(None), [1.0, 0.0, 0.0, 0.0])
        sys.modules["mujoco"] = stub
        injected_mujoco = True
    try:
        spec = importlib.util.spec_from_file_location("robocasa_port_under_test", rc_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if injected_mujoco:
            sys.modules.pop("mujoco", None)


robocasa_port = _load_robocasa_port_module()


def _make_fake_panda_port():
    """Construct a lightweight RoboCasaPort instance (PandaOmron) without launching MuJoCo."""
    port = robocasa_port.RoboCasaPort.__new__(robocasa_port.RoboCasaPort)
    port.is_gr1 = False
    port.arm_sides = ("right",)
    port.arm_goal = None
    port.arm_goals = {"right": None}
    port.base_goal = None
    port.arm_cmd = {}
    port.closed = False
    port.grip_steps = robocasa_port.GRIP_SETTLE_STEPS
    port.gap_prev = 0.08
    port._cur_gap = 0.08
    port.dt = 0.05
    port.shift = 0.1
    port.tool_offset = 0.21
    port.lateral = 0.0
    port.floor_z = 0.0
    port.tool_down = robocasa_port.TOOL_DOWN.copy()
    port.base_scale = np.ones(3)
    port.arm_scales = {"right": np.ones(6)}
    port.arm_ctrls = {"right": SimpleNamespace(goal_pos=None, goal_ori=None)}
    port.arm_origins = {"right": 0}
    port.sites = {"right": 0}
    port.site = 0
    port.d = SimpleNamespace(
        time=0.0,
        site_xpos=np.array([[0.31, 0.0, 0.90]], dtype=float),
        site_xmat=np.array([robocasa_port.TOOL_DOWN.flatten()], dtype=float),
    )
    port._base_xyz = [0.0, 0.0, 0.0]
    port.step_trace = []

    port._base_frame = lambda: (
        np.array([port._base_xyz[0] + port.shift * math.cos(port._base_xyz[2]),
                  port._base_xyz[1] + port.shift * math.sin(port._base_xyz[2]), 0.0]),
        robocasa_port._rot_z(port._base_xyz[2]),
    )
    port._tcp_base_frame = lambda: (
        np.array([port._base_xyz[0], port._base_xyz[1], 0.0]),
        robocasa_port._rot_z(port._base_xyz[2]),
    )
    port.base_pose = lambda: tuple(port._base_xyz)
    port.virtual_joints = lambda: {"lift": 0.90, "reach": 0.10, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0}
    port._gap = lambda: port._cur_gap

    def _fake_wait_until(until, seconds, wall_timeout):
        base_act = port._base_action()
        base_mode = 1.0 if np.any(base_act != 0.0) else -1.0
        arm_act = port._arm_action("right", port.arm_goal, base_mode)
        port.step_trace.append({
            "t": port.d.time,
            "base_goal": port.base_goal,
            "arm_goal_is_none": port.arm_goal is None,
            "base_action": base_act.tolist(),
            "arm_action": arm_act.tolist(),
        })
        port.d.time += float(seconds)
        port.grip_steps += 1
        # Simulate fingers closing and settling after 5 steps.
        port.gap_prev = port._cur_gap
        if port.closed and port.grip_steps <= 4:
            port._cur_gap = max(0.0, port._cur_gap - 0.02)
        return port.d.time

    port.wait_until = _fake_wait_until
    return port


class _SimPortServer:
    """In-memory mock of a RoboCasa/LIBERO HTTP robot port driven by Bridge.execute()."""

    def __init__(self, base_step_m=0.05, arm_step_m=0.05, blocked=False, startup_delay_steps=0,
                 finger_step_m=0.04, fail_hold=None, horizon_steps=None, initial_steps=0):
        self.odom = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.joints = {"lift": 0.90, "reach": 0.20, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0}
        self.tcp = {"p": [0.3, 0.0, 0.9], "q": [1.0, 0.0, 0.0, 0.0]}
        self.grippers = {"gripper": {"state": "open", "holding": False, "fingerQpos": [0.04, -0.04]}}
        self.base_goal = None
        self.arm_goal = None
        self.tcp_goal = None
        self.grip_target = None
        self.base_step_m = base_step_m
        self.arm_step_m = arm_step_m
        self.finger_step_m = finger_step_m
        self.blocked = blocked
        self.startup_delay_steps = startup_delay_steps
        self.fail_hold = fail_hold
        self.horizon_steps = horizon_steps
        self.steps = initial_steps
        self.done_flag = False
        self.wait_steps = []
        self._cmd_steps = 0
        self.commands = []
        self.stamp = 0.0

    def _step_fields(self):
        if self.horizon_steps is None and not self.done_flag:
            return {}
        out = {"steps": self.steps, "done": bool(self.done_flag or (self.horizon_steps is not None and self.steps >= self.horizon_steps))}
        if self.horizon_steps is not None:
            out["horizon_steps"] = self.horizon_steps
            out["remaining_steps"] = max(0, self.horizon_steps - self.steps)
        return out

    def state(self):
        out = {
            "stamp": self.stamp,
            "odometry": dict(self.odom),
            "joints": dict(self.joints),
            "tcp": {"p": list(self.tcp["p"]), "q": list(self.tcp["q"])},
            "grippers": {"gripper": {
                "state": self.grippers["gripper"]["state"],
                "holding": self.grippers["gripper"]["holding"],
                "fingerQpos": list(self.grippers["gripper"]["fingerQpos"]),
            }},
        }
        out.update(self._step_fields())
        return out

    def handle_public(self, port, path, obj=None, raw=False):
        if path == "/command":
            self.commands.append(dict(obj))
            if "hold" in obj or "cancel" in obj:
                if callable(self.fail_hold):
                    res = self.fail_hold(obj)
                    if res is not None:
                        return res
                elif isinstance(self.fail_hold, Exception):
                    raise self.fail_hold
                elif isinstance(self.fail_hold, dict):
                    return dict(self.fail_hold)
                scope = obj.get("hold", obj.get("cancel"))
                if scope in (True, "all", "base"):
                    self.base_goal = None
                if scope in (True, "all", "arm"):
                    self.arm_goal = None
                    self.tcp_goal = None
                return {"ok": True, "t": self.stamp, "held": scope}
            self._cmd_steps = 0
            has_base = "base" in obj
            has_arm = "joints" in obj
            has_tcp = "tcp" in obj
            if not has_base:
                self.base_goal = None
            if not has_arm:
                self.arm_goal = None
            if not has_tcp:
                self.tcp_goal = None
            if has_base:
                self.base_goal = tuple(float(v) for v in obj["base"])
            if has_arm:
                self.arm_goal = dict(obj["joints"])
            if has_tcp:
                if isinstance(obj["tcp"], dict) and "position" in obj["tcp"]:
                    t_base = bridge.base_pose(self.odom)
                    p_b = np.asarray(obj["tcp"]["position"], float)
                    self.tcp_goal = (t_base[:3, 3] + t_base[:3, :3] @ p_b).tolist()
                else:
                    t = np.asarray(obj["tcp"], float)
                    self.tcp_goal = t[:3, 3].tolist()
            if "gripper" in obj:
                g = obj["gripper"]
                self.grippers["gripper"]["state"] = "closed" if g == "close" else "open"
                self.grip_target = 0.0 if g == "close" else 0.04
                if self.finger_step_m >= 0.04:
                    self.grippers["gripper"]["fingerQpos"] = [self.grip_target, -self.grip_target]
            return {"ok": True, "t": self.stamp, **self._step_fields()}
        if path == "/clock/wait":
            secs = float((obj or {}).get("seconds", 0.0))
            steps = max(1, int(round(secs / 0.05)))
            self.wait_steps.append(steps)
            for _ in range(steps):
                self.step_once()
            return {"t": self.stamp, **self._step_fields()}
        raise AssertionError(f"Unexpected public path: {path}")

    def step_once(self):
        self.stamp += 0.05
        self.steps += 1
        self._cmd_steps += 1
        if self.blocked:
            return
        if self._cmd_steps <= self.startup_delay_steps:
            return
        if self.base_goal is not None:
            gx, gy, gyaw = self.base_goal
            dx, dy = gx - self.odom["x"], gy - self.odom["y"]
            dist = math.hypot(dx, dy)
            if dist <= self.base_step_m:
                self.odom["x"], self.odom["y"] = gx, gy
            else:
                self.odom["x"] += dx / dist * self.base_step_m
                self.odom["y"] += dy / dist * self.base_step_m
            dyaw = bridge._wrap_pi(gyaw - self.odom["yaw"])
            if abs(dyaw) <= 0.1:
                self.odom["yaw"] = gyaw
            else:
                self.odom["yaw"] = bridge._wrap_pi(self.odom["yaw"] + math.copysign(0.1, dyaw))
        if self.arm_goal is not None:
            for k, target in self.arm_goal.items():
                cur = self.joints.get(k, 0.0)
                diff = float(target) - cur
                if abs(diff) <= self.arm_step_m:
                    self.joints[k] = float(target)
                else:
                    self.joints[k] = cur + math.copysign(self.arm_step_m, diff)
        if self.tcp_goal is not None:
            cur = np.asarray(self.tcp["p"], float)
            tgt = np.asarray(self.tcp_goal, float)
            diff = tgt - cur
            dist = float(np.linalg.norm(diff))
            if dist <= self.arm_step_m:
                self.tcp["p"] = tgt.tolist()
            else:
                self.tcp["p"] = (cur + diff / dist * self.arm_step_m).tolist()
        if self.grip_target is not None:
            q0, q1 = self.grippers["gripper"]["fingerQpos"]
            for idx, (cur_q, tgt_q) in enumerate(((q0, self.grip_target), (q1, -self.grip_target))):
                d = tgt_q - cur_q
                if abs(d) <= self.finger_step_m:
                    new_q = tgt_q
                else:
                    new_q = cur_q + math.copysign(self.finger_step_m, d)
                self.grippers["gripper"]["fingerQpos"][idx] = new_q


class TestRoboCasaPortTargetSemantics(unittest.TestCase):
    """Tests for RoboCasaPort stale target carryover prevention and hold/cancel semantics."""

    def test_stale_target_carryover_prevented_across_actions(self):
        port = _make_fake_panda_port()
        # 1. Start an unfinished base target, then switch to a pure arm planar command.
        port.command({"base": [2.0, 1.0, 0.5]})
        self.assertIsNotNone(port.base_goal)
        self.assertIsNone(port.arm_goal)

        port.command({"joints": {"lift": 1.05, "reach": 0.35}})
        self.assertIsNone(port.base_goal, "pure arm command must clear stale base_goal")
        self.assertIsNotNone(port.arm_goal)
        np.testing.assert_allclose(port._base_action(), np.zeros(3))

        # 2. Switch from unfinished arm target to a pure base move.
        port.command({"base": [1.2, -0.4, 0.2]})
        self.assertIsNone(port.arm_goal, "pure base command must clear stale arm_goal")
        self.assertEqual(port.arm_cmd, {}, "pure base command must clear stale arm_cmd")
        self.assertEqual(port.base_goal, (1.2, -0.4, 0.2))
        np.testing.assert_allclose(port._arm_action("right", port.arm_goal, 1.0), np.zeros(6))

        # 3. Switch from unfinished base target to absolute TCP command.
        port.command({"tcp": {"action": "move_tcp", "frame": "base", "position": [0.4, 0.0, 0.9], "orientation": [1.0, 0.0, 0.0, 0.0]}})
        self.assertIsNone(port.base_goal, "tcp command must clear stale base_goal")
        self.assertIsNotNone(port.arm_goal)

    def test_explicit_hold_and_cancel_commands(self):
        port = _make_fake_panda_port()
        port.command({"base": [1.0, 0.0, 0.0], "joints": {"lift": 1.0}})
        self.assertIsNotNone(port.base_goal)
        self.assertIsNotNone(port.arm_goal)

        # Hold arm only.
        out = port.command({"hold": "arm"})
        self.assertTrue(out["ok"])
        self.assertEqual(out["held"], "arm")
        self.assertIsNone(port.arm_goal)
        self.assertEqual(port.arm_cmd, {})
        self.assertIsNotNone(port.base_goal)

        # Cancel all clears remaining base_goal.
        out = port.command({"cancel": True})
        self.assertTrue(out["ok"])
        self.assertEqual(out["held"], "all")
        self.assertIsNone(port.base_goal)
        self.assertIsNone(port.arm_goal)

        # Backward-compatible tcpHold still clears arm_goal.
        port.command({"joints": {"lift": 1.1}})
        out = port.command({"tcpHold": True})
        self.assertTrue(out["ok"])
        self.assertIsNone(port.arm_goal)

    def test_gripper_extra_settle_steps_do_not_continue_unfinished_arm_or_base_target(self):
        port = _make_fake_panda_port()
        # Establish both an unfinished base target AND an unfinished arm target.
        port.command({"base": [3.0, 2.0, 1.0], "joints": {"lift": 1.3, "reach": 0.55}})
        self.assertIsNotNone(port.base_goal)
        self.assertIsNotNone(port.arm_goal)
        port.step_trace.clear()

        # Pure gripper close triggers internal settle steps (up to GRIP_SETTLE_STEPS = 20).
        out = port.command({"gripper": "close"})
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(len(port.step_trace), 3, "gripper close should run internal settle steps")
        for step in port.step_trace:
            self.assertIsNone(step["base_goal"], "unfinished base_goal must not persist during gripper settle")
            self.assertTrue(step["arm_goal_is_none"], "unfinished arm_goal must not persist during gripper settle")
            np.testing.assert_allclose(step["base_action"], np.zeros(3))
            np.testing.assert_allclose(step["arm_action"], np.zeros(6))

    def test_gr1_whole_body_hold_and_joint_only_clears_base_goal(self):
        port = robocasa_port.RoboCasaPort.__new__(robocasa_port.RoboCasaPort)
        port.is_gr1 = True
        port.arm_sides = ("right", "left")
        port.arm_goals = {
            "right": (np.array([0.4, -0.2, 1.0]), np.eye(3)),
            "left": (np.array([0.4, 0.2, 1.0]), np.eye(3)),
        }
        port.base_goal = (1.5, 0.5, 0.3)
        port.torso_joints = ["robot0_waist_pitch", "robot0_waist_yaw"]
        port.head_joints = ["robot0_head_pitch"]
        port.arm_joint_names = {"right": ["robot0_right_shoulder_pitch"], "left": ["robot0_left_shoulder_pitch"]}
        port.jnt_qadr = {
            "robot0_waist_pitch": 0,
            "robot0_waist_yaw": 1,
            "robot0_head_pitch": 2,
            "robot0_right_shoulder_pitch": 3,
            "robot0_left_shoulder_pitch": 4,
        }
        port.jnt_lim = {k: (-1.5, 1.5) for k in port.jnt_qadr}
        port.d = SimpleNamespace(
            time=0.0,
            qpos=np.array([0.12, -0.05, 0.22, 0.0, 0.0], dtype=float),
            site_xpos=np.zeros((2, 3), dtype=float),
            site_xmat=np.tile(np.eye(3).flatten(), (2, 1)),
        )
        port.sites = {"right": 0, "left": 1}
        port.torso_goal = np.array([0.65, 0.40], dtype=float)
        port.head_goal = np.array([-0.50], dtype=float)
        port.closed_sides = {"right": False, "left": False}
        port.grip_steps_side = {"right": robocasa_port.GRIP_SETTLE_STEPS, "left": robocasa_port.GRIP_SETTLE_STEPS}
        port.grip_prev_side = {"right": 0.0, "left": 0.0}
        port.floor_z = 0.0
        port._base_frame = lambda: (np.zeros(3), np.eye(3))
        port.base_pose = lambda: (0.0, 0.0, 0.0)
        port._fk_gr1_site = lambda side, overrides: (np.array([0.5, 0.0, 1.0]), np.eye(3))
        port._finger_sum = lambda side: 0.0
        port._gr1_finger_settled = lambda side: True
        port.wait_until = lambda until, seconds, wall_timeout: 0.0

        # 1. GR1 joint-only arm command must clear stale base_goal.
        out = port.command({"joints": {"robot0_right_shoulder_pitch": 0.3}})
        self.assertTrue(out["ok"])
        self.assertIsNone(port.base_goal, "GR1 joint-only command must clear stale base_goal")

        # 2. hold: all must clear base_goal, arm_goals, AND snap torso_goal & head_goal to current qpos.
        port.base_goal = (2.0, 1.0, 0.0)
        port.torso_goal = np.array([0.70, 0.30], dtype=float)
        port.head_goal = np.array([-0.40], dtype=float)
        out = port.command({"hold": "all"})
        self.assertTrue(out["ok"])
        self.assertEqual(out["held"], "all")
        self.assertIsNone(port.base_goal)
        self.assertEqual(port.arm_goals, {"right": None, "left": None})
        np.testing.assert_allclose(port.torso_goal, [0.12, -0.05])
        np.testing.assert_allclose(port.head_goal, [0.22])
        self.assertFalse(port._moving(), "GR1 must not report moving after hold: all")

        # 3. Scoped hold: torso / head only snaps that subsystem.
        port.torso_goal = np.array([0.50, 0.10], dtype=float)
        port.head_goal = np.array([-0.30], dtype=float)
        port.command({"hold": "torso"})
        np.testing.assert_allclose(port.torso_goal, [0.12, -0.05])
        np.testing.assert_allclose(port.head_goal, [-0.30])
        port.command({"hold": "head"})
        np.testing.assert_allclose(port.head_goal, [0.22])


class TestBridgeMotionLoop(unittest.TestCase):
    """Tests for Bridge.execute() closed-loop arrival/settle/stall/timeout/cancel behavior."""

    def _make_bridge(self, sim, group="robocasa", hook_fn=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rig = SimpleNamespace(
            arm={"tool_offset": 0.21, "tcp": {"tool_down": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]}},
        )
        robot = SimpleNamespace(
            port=12345,
            group=group,
            episode="ep-test",
            current_camera="cam",
            intrinsics={},
            last=sim.state(),
            tracks={},
            rig=rig,
            state=sim.state,
        )
        self.enterContext(patch.object(bridge, "public", side_effect=sim.handle_public))
        with patch.object(bridge, "Robot", return_value=robot), patch.object(bridge.Segmenter, "from_files"):
            rt = bridge.Bridge(directory.name, 12345, group)
        rt.hooks = SimpleNamespace(
            active=True,
            revision=1,
            event=(hook_fn if hook_fn is not None else (lambda *args: {})),
        )
        rt.sam_cells = 1
        return rt

    def _run_plan(self, rt, commands):
        job = dict(id="job-1", receipt="rcpt-1", skill="move_arms", log=[], timing=[], message="", state="running")
        plan = dict(waypoints=[c["command"] for c in commands], commands=commands, ticks=sum(c["ticks"] for c in commands))
        rt.execute(job, plan)
        snap = rt.program_snapshot("ep-test")
        last_motion = json.loads(str(snap["last_motion_json"]))
        return job, last_motion

    def test_ticks_exhausted_before_arrival_reports_timeout_and_stops_sequence(self):
        # In strict_arrival mode, ticks exhausted before arrival fails and stops sequence.
        sim = _SimPortServer(base_step_m=0.02)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8, "mode": "strict_arrival"},
            {"command": {"gripper": "close"}, "ticks": 4},
        ]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "failed")
        self.assertEqual(last_motion["state"], "failed")
        self.assertEqual(last_motion["stop_reason"], "timeout")
        self.assertFalse(last_motion["arrived"])
        self.assertIsNotNone(last_motion["residual"])
        self.assertGreater(last_motion["residual"]["base_pos_m"], 0.5)
        self.assertFalse(last_motion["residual"]["at_target"])
        # Must NOT blindly advance to waypoint 1 (gripper close).
        self.assertEqual(len(last_motion["waypoints"]), 1)
        self.assertEqual(last_motion["waypoints"][0]["stop_reason"], "timeout")
        self.assertFalse(any("gripper" in c for c in sim.commands))

    def test_default_arrival_continues_remaining_waypoints_with_timeout_telemetry(self):
        # Default arrival records timeout telemetry on wp 0 but continues to wp 1 (non-destructive).
        sim = _SimPortServer(base_step_m=0.02)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8},
            {"command": {"gripper": "close"}, "ticks": 4},
        ]
        job, last_motion = self._run_plan(rt, commands)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(len(last_motion["waypoints"]), 2)
        self.assertEqual(last_motion["waypoints"][0]["stop_reason"], "timeout")
        self.assertTrue(any("gripper" in c for c in sim.commands))
        # Must cancel active targets on timeout.
        self.assertEqual(sim.commands[-1], {"hold": "all"})
        self.assertIsNone(sim.base_goal)
        # Must expose suggested_next_ticks and remaining_residual on waypoint 0 for 1-step recovery.
        wp0 = last_motion["waypoints"][0]
        self.assertIsInstance(wp0["suggested_next_ticks"], int)
        self.assertGreater(wp0["suggested_next_ticks"], 8)
        self.assertLessEqual(wp0["suggested_next_ticks"], 400)
        self.assertIsInstance(wp0["remaining_residual"], dict)
        self.assertGreater(wp0["remaining_residual"]["base_pos_m"], 0.5)
        self.assertAlmostEqual(wp0["remaining_residual"]["base_dx_m"], 0.84, places=3)

    def test_timeout_recovery_fields_cleared_on_subsequent_waypoint(self):
        # Timeout -> settled must clear top-level remaining_residual / suggested_next_ticks while preserving wp0 telemetry.
        sim = _SimPortServer(base_step_m=0.02)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8},
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 100},
        ]
        job, last_motion = self._run_plan(rt, commands)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "settled")
        self.assertIsNone(last_motion["remaining_residual"])
        self.assertIsNone(last_motion["suggested_next_ticks"])
        self.assertIsNone(job["remaining_residual"])
        self.assertIsNone(job["suggested_next_ticks"])
        self.assertIsNotNone(last_motion["waypoints"][0]["remaining_residual"])
        self.assertIsNotNone(last_motion["waypoints"][0]["suggested_next_ticks"])

        # Timeout -> strict stall must also clear stale recovery fields from waypoint 0.
        sim2 = _SimPortServer(base_step_m=0.02, blocked=True)
        rt2 = self._make_bridge(sim2, group="robocasa")
        commands2 = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8},
            {"command": {"base": [5.0, 0.0, 0.0]}, "ticks": 60, "mode": "strict_arrival"},
        ]
        job2, last_motion2 = self._run_plan(rt2, commands2)
        self.assertEqual(job2["state"], "failed")
        self.assertEqual(last_motion2["stop_reason"], "stalled")
        self.assertIsNone(last_motion2["remaining_residual"])
        self.assertIsNone(last_motion2["suggested_next_ticks"])

        # Timeout -> horizon_exhausted must clear stale recovery fields from waypoint 0.
        sim3 = _SimPortServer(base_step_m=0.02, horizon_steps=10)
        rt3 = self._make_bridge(sim3, group="robocasa")
        commands3 = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8},
            {"command": {"base": [2.0, 0.0, 0.0]}, "ticks": 20},
        ]
        job3, last_motion3 = self._run_plan(rt3, commands3)
        self.assertEqual(job3["state"], "stopped")
        self.assertEqual(last_motion3["stop_reason"], "horizon_exhausted")
        self.assertIsNone(last_motion3["remaining_residual"])
        self.assertIsNone(last_motion3["suggested_next_ticks"])

        # Timeout -> hook pause/cancel must clear stale recovery fields from waypoint 0.
        sim4 = _SimPortServer(base_step_m=0.02)
        rt4 = self._make_bridge(sim4, group="robocasa")
        rt4.hooks.event = lambda kind, params, event: {"action": "pause"} if kind == "on_motion" and event.get("waypoint") == 1 else {}
        commands4 = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 8},
            {"command": {"gripper": "close"}, "ticks": 8},
        ]
        job4, last_motion4 = self._run_plan(rt4, commands4)
        self.assertEqual(job4["state"], "stopped")
        self.assertEqual(last_motion4["stop_reason"], "cancelled")
        self.assertIsNone(last_motion4["remaining_residual"])
        self.assertIsNone(last_motion4["suggested_next_ticks"])

    def test_timeout_suggested_next_ticks_capped_at_400_for_large_residual(self):
        # Huge 20 m target with 8 ticks -> remaining ~19.84 m, suggested_next_ticks must cap at 400.
        sim = _SimPortServer(base_step_m=0.02)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [20.0, 0.0, 0.0]}, "ticks": 8}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(last_motion["stop_reason"], "timeout")
        self.assertEqual(last_motion["suggested_next_ticks"], 400)
        self.assertEqual(job["suggested_next_ticks"], 400)

    def test_predict_preserves_lateral_alignment_error_diagnostics_in_receipt(self):
        sim = _SimPortServer()
        rt = TestBridgeMotionLoop._make_bridge(self, sim, group="robocasa")
        # 1. With full 3D TCP enabled, lateral target [0.6, 0.15, 0.9] within arm reach is accepted as move_tcp.
        ok_receipt = rt.predict({
            "skill": "move_arms",
            "params": {"waypoints": [{"tcp": [0.6, 0.15, 0.9]}]},
        })
        self.assertTrue(ok_receipt["feasible"], ok_receipt["issues"])
        cmd0 = ok_receipt["plan"]["commands"][0]["command"]
        self.assertEqual(cmd0["tcp"]["action"], "move_tcp")
        self.assertEqual(cmd0["tcp"]["frame"], "base")
        np.testing.assert_allclose(cmd0["tcp"]["position"], [0.6, 0.15, 0.9], atol=1e-6)

        # 2. If prepare raises LateralAlignmentError, predict still preserves diagnostics in receipt.
        diag_payload = {
            "within_tolerance": False,
            "lateral_offset_mm": 150.0,
            "suggested_base_shift_m": [0.0, 0.15],
            "suggested_base_yaw_rad": 0.24,
        }
        with patch.object(bridge, "prepare", side_effect=bridge.LateralAlignmentError("off forward axis", diag_payload)):
            receipt = rt.predict({
                "skill": "move_arms",
                "params": {"waypoints": [{"tcp": [0.6, 0.15, 0.9]}]},
            })
        self.assertFalse(receipt["feasible"])
        self.assertTrue(receipt["issues"])
        self.assertIn("diagnostics", receipt)
        diag = receipt["diagnostics"]
        self.assertIsInstance(diag, dict)
        self.assertEqual(diag["error_type"], "LateralAlignmentError")
        self.assertFalse(diag["within_tolerance"])
        self.assertAlmostEqual(diag["lateral_offset_mm"], 150.0, places=1)
        self.assertIn("suggested_base_shift_m", diag)
        self.assertIn("suggested_base_yaw_rad", diag)

    def test_base_arrival_tolerances_consistent_with_port_deadband_and_lateral_limit(self):
        self.assertEqual(bridge.BASE_POS_TOL_M, 0.008)
        self.assertEqual(bridge.BASE_YAW_TOL_RAD, 0.011)
        # Must stay looser than robocasa_port deadband (5 mm / 0.01 rad) to avoid stalls,
        # while keeping lateral TCP error at 0.85 m reach below the 10 mm lateral limit.
        self.assertGreater(bridge.BASE_POS_TOL_M, 0.005)
        self.assertGreater(bridge.BASE_YAW_TOL_RAD, 0.010)
        self.assertLess(0.85 * bridge.BASE_YAW_TOL_RAD, 0.010)

    def test_stalled_motion_exits_early_and_cancels_target(self):
        sim = _SimPortServer(blocked=True)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 60, "mode": "strict_arrival"}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "failed")
        self.assertEqual(last_motion["stop_reason"], "stalled")
        self.assertFalse(last_motion["arrived"])
        # Waits STALL_GRACE_TICKS (20) + STALL_MAX_WINDOWS * 4 (16) = 36 ticks, still exiting before 60.
        self.assertEqual(last_motion["waypoints"][0]["ticks_used"], 36)
        self.assertEqual(sim.commands[-1], {"hold": "all"})
        self.assertEqual(last_motion["cancel_status"], "ok")
        self.assertIsNone(sim.base_goal)

    def test_delayed_startup_does_not_false_stall_and_converges(self):
        # Motion does not start responding until tick 14 (within 20-tick startup grace), then converges.
        sim = _SimPortServer(base_step_m=0.05, startup_delay_steps=14)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.50, 0.0, 0.0]}, "ticks": 100}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "settled")
        self.assertTrue(last_motion["arrived"])
        self.assertLessEqual(last_motion["residual"]["base_pos_m"], bridge.BASE_POS_TOL_M)
        self.assertLess(last_motion["waypoints"][0]["ticks_used"], 100)

    def test_slow_convergence_does_not_false_stall(self):
        # Slow steady motion (0.005 m/step = 0.02 m per 4-tick window) over 40 ticks -> arrives cleanly.
        sim = _SimPortServer(base_step_m=0.005)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.18, 0.0, 0.0]}, "ticks": 60}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "settled")
        self.assertTrue(last_motion["arrived"])

    def test_combined_tcp_and_gripper_waits_for_fingers_to_settle(self):
        # TCP is already at [0.3, 0.0, 0.9], but gripper takes 12 steps (0.04 / 0.0035) to finish closing.
        sim = _SimPortServer(arm_step_m=0.05, finger_step_m=0.0035)
        rt = self._make_bridge(sim, group="libero")
        tcp_mat = np.eye(4)
        tcp_mat[:3, 3] = [0.3, 0.0, 0.9]
        commands = [{"command": {"tcp": tcp_mat.tolist(), "gripper": "close"}, "ticks": 32}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "settled")
        self.assertTrue(last_motion["residual"]["gripper_settled"])
        # Must NOT exit early at tick 8 while fingers are still moving (closing finishes around tick 12).
        self.assertGreaterEqual(last_motion["waypoints"][0]["ticks_used"], 16)
        self.assertAlmostEqual(sim.grippers["gripper"]["fingerQpos"][0], 0.0, places=4)

    def test_moving_gripper_only_at_budget_exhaustion_reports_timeout(self):
        # Gripper closes slowly (0.002 m/step): after 8 ticks it has only moved 0.016 m and is STILL moving.
        sim = _SimPortServer(finger_step_m=0.002)
        rt = self._make_bridge(sim, group="libero")
        commands = [{"command": {"gripper": "close"}, "ticks": 8, "mode": "strict_arrival"}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "failed")
        self.assertEqual(last_motion["stop_reason"], "timeout")
        self.assertFalse(last_motion["arrived"])
        self.assertFalse(last_motion["residual"]["at_target"])
        self.assertFalse(last_motion["residual"]["gripper_settled"])

    def test_continuous_multi_waypoint_job_skips_mid_sequence_hold_and_holds_at_end(self):
        # Continuous multi-waypoint job must NOT send hold: all between waypoints, only once at job end.
        sim = _SimPortServer(base_step_m=0.10)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [0.10, 0.0, 0.0]}, "ticks": 12},
            {"command": {"gripper": "close"}, "ticks": 8},
        ]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(len(last_motion["waypoints"]), 2)
        hold_indices = [idx for idx, c in enumerate(sim.commands) if "hold" in c]
        self.assertEqual(hold_indices, [len(sim.commands) - 1], "hold: all must only be sent once at job completion")
        self.assertEqual(sim.commands[0], {"base": [0.10, 0.0, 0.0]})
        self.assertEqual(sim.commands[1], {"gripper": "close"})
        self.assertEqual(sim.commands[2], {"hold": "all"})

    def test_final_hold_failure_records_failed_cancel_status(self):
        sim = _SimPortServer(base_step_m=0.10, fail_hold=ValueError("hold refused"))
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [0.10, 0.0, 0.0]}, "ticks": 12},
            {"command": {"gripper": "close"}, "ticks": 8},
        ]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["cancel_status"], "failed")
        self.assertIn("hold refused", job["cancel_error"])
        self.assertEqual(last_motion["cancel_status"], "failed")
        self.assertIn("hold refused", last_motion["cancel_error"])
        self.assertEqual(len(last_motion["waypoints"]), 2)

    def test_contact_mode_continues_through_resistance_without_stall_or_abort(self):
        # Blocked contact push (resistance) must NOT stall-cancel or abort subsequent waypoints.
        sim = _SimPortServer(blocked=True)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"joints": {"reach": 0.45}}, "ticks": 48, "mode": "contact"},
            {"command": {"gripper": "open"}, "ticks": 8, "mode": "dwell"},
        ]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(len(last_motion["waypoints"]), 2)
        wp0, wp1 = last_motion["waypoints"]
        self.assertEqual(wp0["mode"], "contact")
        self.assertEqual(wp0["stop_reason"], "contact_elapsed")
        self.assertEqual(wp0["ticks_used"], 48, "contact mode must not stall-kill at tick 36")
        self.assertFalse(wp0["arrived"])
        self.assertGreater(wp0["residual"]["tcp_pos_m"], 0.2)
        self.assertEqual(wp1["mode"], "dwell")
        self.assertEqual(wp1["stop_reason"], "dwell_complete")
        self.assertEqual(wp1["ticks_used"], 8)
        # No mid-sequence hold between contact and dwell waypoints.
        hold_indices = [idx for idx, c in enumerate(sim.commands) if "hold" in c]
        self.assertEqual(hold_indices, [len(sim.commands) - 1])

    def test_dwell_mode_runs_full_requested_ticks_without_early_settled_exit(self):
        # Already at target [0.0, 0.0, 0.0]; arrival mode would exit early at tick 8,
        # but dwell mode must run all 20 requested ticks and report dwell_complete.
        sim = _SimPortServer(base_step_m=0.05)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.0, 0.0, 0.0]}, "ticks": 20, "mode": "dwell"}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "dwell_complete")
        self.assertEqual(last_motion["waypoints"][0]["mode"], "dwell")
        self.assertEqual(last_motion["waypoints"][0]["ticks_used"], 20)
        self.assertEqual(last_motion["waypoints"][0]["ticks_budget"], 20)
        self.assertTrue(last_motion["residual"]["at_target"])

    def test_robocasa_se3_dict_tcp_residual_measurement(self):
        # 1. Transform base-frame SE(3) dict to odometry using state['odometry'] at yaw = +pi/2.
        yaw = math.pi / 2.0
        q_base_z90 = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        cmd = {
            "tcp": {
                "action": "move_tcp",
                "frame": "base",
                "position": [0.5, 0.1, 0.9],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
        }
        # Base at (1.0, 2.0, yaw=pi/2): Rz(pi/2) @ [0.5, 0.1, 0.9] = [-0.1, 0.5, 0.9] -> odom (0.9, 2.5, 0.9)
        state_at = {
            "odometry": {"x": 1.0, "y": 2.0, "yaw": yaw},
            "tcp": {"p": [0.9, 2.5, 0.9], "q": q_base_z90},
        }
        res_at = bridge._measure_residual(cmd, state_at)
        self.assertTrue(res_at["at_target"])
        self.assertAlmostEqual(res_at["tcp_pos_m"], 0.0, places=6)
        self.assertAlmostEqual(res_at["tcp_rot_rad"], 0.0, places=6)

        # Displaced by 0.05 m in odometry -> residual 0.05 m, at_target=False.
        state_off = {
            "odometry": {"x": 1.0, "y": 2.0, "yaw": yaw},
            "tcp": {"p": [0.95, 2.5, 0.9], "q": q_base_z90},
        }
        res_off = bridge._measure_residual(cmd, state_off)
        self.assertFalse(res_off["at_target"])
        self.assertAlmostEqual(res_off["tcp_pos_m"], 0.05, places=6)
        self.assertAlmostEqual(res_off["tcp_rot_rad"], 0.0, places=6)

        # 2. Direct tcpInBase comparison when present.
        state_in_base = {
            "odometry": {"x": 1.0, "y": 2.0, "yaw": yaw},
            "tcpInBase": {"p": [0.5, 0.13, 0.9], "q": [1.0, 0.0, 0.0, 0.0]},
        }
        res_base = bridge._measure_residual(cmd, state_in_base)
        self.assertFalse(res_base["at_target"])
        self.assertAlmostEqual(res_base["tcp_pos_m"], 0.03, places=6)
        self.assertAlmostEqual(res_base["tcp_rot_rad"], 0.0, places=6)

    def test_remaining_steps_clamping_and_horizon_exhausted_exit(self):
        # Horizon 10 with 4 steps already used -> remainingSteps = 6.
        # Request 20 ticks; wait chunks must be clamped to [4, 2] and stop cleanly with horizon_exhausted.
        sim = _SimPortServer(base_step_m=0.02, horizon_steps=10, initial_steps=4)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [
            {"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 20},
            {"command": {"gripper": "close"}, "ticks": 4},
        ]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(sim.wait_steps, [4, 2], "wait chunks must clamp to remainingSteps (4 then 2)")
        self.assertEqual(job["state"], "stopped")
        self.assertEqual(last_motion["stop_reason"], "horizon_exhausted")
        self.assertEqual(len(last_motion["waypoints"]), 1)
        self.assertEqual(last_motion["waypoints"][0]["stop_reason"], "horizon_exhausted")
        self.assertEqual(last_motion["waypoints"][0]["ticks_used"], 6)
        clock = rt.budget()
        self.assertEqual(clock["physicsSteps"], 10)
        self.assertEqual(clock["horizonSteps"], 10)
        self.assertEqual(clock["remainingSteps"], 0)
        # Must not start waypoint 1 after horizon exhaustion.
        self.assertFalse(any("gripper" in c for c in sim.commands))

    def test_port_done_flag_triggers_horizon_exhausted(self):
        sim = _SimPortServer(base_step_m=0.02, horizon_steps=100, initial_steps=10)
        sim.done_flag = True
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 20}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "stopped")
        self.assertEqual(last_motion["stop_reason"], "horizon_exhausted")
        self.assertEqual(sim.wait_steps, [], "must not wait once port reports done=True")

    def test_cancel_on_closed_episode_records_closed_status(self):
        sim = _SimPortServer(base_step_m=0.10, fail_hold=RuntimeError("Episode closed"))
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.10, 0.0, 0.0]}, "ticks": 12}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["cancel_status"], "closed")
        self.assertIsNone(job["cancel_error"])
        self.assertEqual(last_motion["cancel_status"], "closed")

    def test_cancel_still_sends_hold_when_local_deadline_reached(self):
        # Local deadline makes done() True, but the port is still live -> hold MUST still be sent!
        sim = _SimPortServer(base_step_m=0.05)
        rt = self._make_bridge(sim, group="robocasa")
        call_count = {"n": 0}

        def expire_after_first_step():
            call_count["n"] += 1
            return call_count["n"] >= 3

        rt.done = expire_after_first_step
        commands = [{"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 20}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "stopped")
        self.assertEqual(last_motion["stop_reason"], "cancelled")
        self.assertEqual(last_motion["cancel_status"], "ok")
        self.assertEqual(sim.commands[-1], {"hold": "all"})
        self.assertIsNone(sim.base_goal)

    def test_robotwin_gripper_openingM_and_missing_measurements_never_false_arrive(self):
        # 1. RoboTwin L/R close against open L_link6/R_link6 openingM must NOT report at_target=True or gripper_settled=True.
        cmd_close_l = {"gripper": {"L": "close"}}
        open_state = {"grippers": {"L_link6": {"state": "open", "holding": False, "openingM": 0.08}}}
        res_open = bridge._measure_residual(cmd_close_l, open_state, prev_state=open_state, synchronous=True)
        self.assertFalse(res_open["at_target"])

        # Without state field, wide-open openingM (0.08) on close must still not report at_target=True.
        open_no_state = {"grippers": {"L_link6": {"openingM": 0.08}}}
        res_open_ns = bridge._measure_residual(cmd_close_l, open_no_state, prev_state=None, synchronous=False)
        self.assertFalse(res_open_ns["at_target"])
        self.assertFalse(res_open_ns["gripper_settled"])

        # Once L_link6 reports closed and openingM stopped changing, at_target=True and gripper_settled=True.
        closed_state = {"grippers": {"L_link6": {"state": "closed", "holding": False, "openingM": 0.0}}}
        res_closed = bridge._measure_residual(cmd_close_l, closed_state, prev_state=closed_state, synchronous=True)
        self.assertTrue(res_closed["at_target"])
        self.assertTrue(res_closed["gripper_settled"])
        self.assertEqual(res_closed["gripper_delta"], 0.0)

        # 2. Missing measurements for commanded base, tcp, joints, or gripper must NEVER default to at_target=True.
        self.assertFalse(bridge._measure_residual({"base": [1.0, 0.0, 0.0]}, {})["at_target"])
        self.assertFalse(bridge._measure_residual({"joints": {"lift": 0.9}}, {"joints": {}})["at_target"])
        self.assertFalse(bridge._measure_residual({"tcp": np.eye(4).tolist()}, {})["at_target"])
        res_missing_grip = bridge._measure_residual({"gripper": "close"}, {})
        self.assertFalse(res_missing_grip["at_target"])
        self.assertFalse(res_missing_grip["gripper_settled"])

    def test_settled_motion_exits_early_with_small_residual(self):
        # Base reaches [0.10, 0.0, 0.0] in 2 steps (within first 4-tick chunk), then stays stationary.
        sim = _SimPortServer(base_step_m=0.05)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.10, 0.0, 0.0]}, "ticks": 20}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "settled")
        self.assertTrue(last_motion["arrived"])
        self.assertTrue(last_motion["residual"]["at_target"])
        self.assertTrue(last_motion["residual"]["stable"])
        self.assertLessEqual(last_motion["residual"]["base_pos_m"], bridge.BASE_POS_TOL_M)
        self.assertLess(last_motion["waypoints"][0]["ticks_used"], 20)
        self.assertEqual(sim.commands[-1], {"hold": "all"})

    def test_arrived_on_final_tick_reports_arrived(self):
        # 4 ticks * 0.05 m/step = 0.20 m exact arrival on the only chunk (not yet stationary).
        sim = _SimPortServer(base_step_m=0.05)
        rt = self._make_bridge(sim, group="robocasa")
        commands = [{"command": {"base": [0.20, 0.0, 0.0]}, "ticks": 4}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(last_motion["stop_reason"], "arrived")
        self.assertTrue(last_motion["arrived"])
        self.assertLessEqual(last_motion["residual"]["base_pos_m"], bridge.BASE_POS_TOL_M)

    def test_resume_after_pause_has_no_stale_drift(self):
        sim = _SimPortServer(base_step_m=0.05)
        calls = {"n": 0}

        def pause_on_second_call(phase, params, execution=None):
            calls["n"] += 1
            if calls["n"] == 2:
                return {"action": "pause", "reason": "recheck alignment"}
            return {"action": "continue"}

        rt = self._make_bridge(sim, group="robocasa", hook_fn=pause_on_second_call)
        commands = [{"command": {"base": [1.0, 0.0, 0.0]}, "ticks": 20}]
        job, last_motion = self._run_plan(rt, commands)

        self.assertEqual(job["state"], "stopped")
        self.assertEqual(last_motion["stop_reason"], "cancelled")
        self.assertFalse(last_motion["arrived"])
        self.assertEqual(sim.commands[-1], {"hold": "all"})
        self.assertIsNone(sim.base_goal)

        # Record pose right after pause, then step clock and run a gripper-only resume action.
        paused_odom = dict(sim.odom)
        sim.handle_public(12345, "/clock/wait", {"seconds": 0.5})
        self.assertEqual(sim.odom, paused_odom, "idle clock wait after pause must not drift toward old target")

        # Now resume with a new gripper-only plan (hook allows continue).
        rt.hooks = SimpleNamespace(active=True, revision=1, event=lambda *args: {})
        job2, last_motion2 = self._run_plan(rt, [{"command": {"gripper": "close"}, "ticks": 8}])
        self.assertEqual(job2["state"], "succeeded")
        self.assertIn(last_motion2["stop_reason"], ("arrived", "settled"))
        self.assertEqual(sim.odom, paused_odom, "resuming with gripper must not drift toward paused base target")

    def test_libero_and_robotwin_do_not_send_robocasa_hold(self):
        for group in ("libero", "robotwin"):
            sim = _SimPortServer()
            rt = self._make_bridge(sim, group=group)
            ticks = 1 if group == "robotwin" else 4
            job, last_motion = self._run_plan(rt, [{"command": {"gripper": "open"}, "ticks": ticks}])
            self.assertEqual(job["state"], "succeeded")
            self.assertIn(last_motion["stop_reason"], ("arrived", "settled"))
            self.assertFalse(any("hold" in c for c in sim.commands), f"{group} must not receive RoboCasa hold command")


class TestBasePlannerSandboxExposure(unittest.TestCase):
    """Tests for safe optional import and sandbox injection of plan_base_pose."""

    def test_geometry_helpers_injected_into_sandbox_source(self):
        self.assertTrue(callable(bridge.depth_to_odom))
        self.assertTrue(callable(bridge.mask_points_3d))

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        robot = SimpleNamespace(port=0, group="robocasa", episode="ep", current_camera="cam",
                                intrinsics={}, last={}, tracks={}, rig=None, state=lambda: {"joints": {}})
        with patch.object(bridge, "Robot", return_value=robot), patch.object(bridge.Segmenter, "from_files"):
            rt = bridge.Bridge(directory.name, 0, "robocasa")

        geo_src = (
            "from __future__ import annotations\n"
            "import numpy as np\n"
            "cloud = depth_to_odom(np.array([[1000.0]]), np.eye(3), np.eye(4))\n"
            "pts = mask_points_3d(cloud, np.array([[True]]))\n"
        )
        wrapped_geo = rt.with_sandbox_helpers({"source": geo_src})
        self.assertIn("def depth_to_odom", wrapped_geo["source"])
        self.assertIn("def mask_points_3d", wrapped_geo["source"])
        ns = {}
        exec(compile(wrapped_geo["source"], "<sandbox>", "exec"), ns)
        self.assertEqual(ns["pts"].shape, (1, 3))
        np.testing.assert_allclose(ns["pts"], [[0.0, 0.0, 1.0]])

        plain = {"source": "x = 1 + 1\n"}
        self.assertEqual(rt.with_sandbox_helpers(plain)["source"], plain["source"])

    def test_wave4_frame_regex_and_hook_validation_clarity(self):
        from steward.ego.python_worker import FRAME
        from steward.ego import plus_bench_hooks as bench_hooks

        self.assertIsNotNone(FRAME.fullmatch("f0.npz"))
        self.assertIsNotNone(FRAME.fullmatch("cam_robot0_agentview_left.npz"))
        self.assertIsNotNone(FRAME.fullmatch("cam_robot0_eye_in_hand.npz"))
        self.assertIsNone(FRAME.fullmatch("../cam_a.npz"))
        self.assertIsNone(FRAME.fullmatch("cam_a.py"))

        # on_plan accepts {"action": "continue", "reason": ...} -> {}
        self.assertEqual(bench_hooks._validate("on_plan", {"action": "continue", "reason": "ok"}), {})
        with self.assertRaises(ValueError) as ctx:
            bench_hooks._validate("on_plan", {"approve": True})
        self.assertIn("approve", str(ctx.exception))
        self.assertIn("on_plan", str(ctx.exception))

    def test_wave4_multi_camera_staging_in_python_perception(self):
        import shutil
        from unittest import mock
        import steward.ego.perception_python as pp

        staged_files = {}

        def fake_public_frame(runtime, camera, sam):
            cam = camera or "cam_left"
            sample = {
                "rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                "depth_mm": np.full((4, 4), 1000, dtype=np.uint16),
                "camera": np.array(cam),
                "stamp": np.float64(1.0),
                "K": np.eye(3),
                "T_odom_camera": np.eye(4),
            }
            if sam:
                sample["sam_mask"] = np.zeros((4, 4), dtype=np.int32)
                sample["labels_json"] = np.array(json.dumps([{"id": 1, "label": cam}]))
            return "ep-1", sample

        def fake_run_code(source, staged, cell):
            for p in Path(staged).iterdir():
                staged_files[p.name] = p.stat().st_size
            with np.load(Path(staged) / "f0.npz", allow_pickle=False) as f0:
                staged_files["cameras_json"] = json.loads(str(f0["cameras_json"]))
            (Path(cell) / "inputs" / "data").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(staged) / "f0.npz", Path(cell) / "inputs" / "data" / "f0.npz")
            return {"ok": True}

        class FakeEst:
            primary_camera = "cam_left"
            cameras = {"cam_left": None, "cam_right": None, "cam_wrist": None}

        class FakeRuntime:
            estimator = FakeEst()
            link = type("L", (), {"intrinsics": {}})()
            out_dir = None
            belief_mode = None

        with tempfile.TemporaryDirectory() as td:
            rt = FakeRuntime()
            rt.out_dir = Path(td)
            perc = pp.PythonPerception(rt)
            with mock.patch.object(pp, "public_frame", side_effect=fake_public_frame), \
                 mock.patch.object(pp, "run_code", side_effect=fake_run_code):
                reply = perc.run({"source": "result = {}", "sam": True})
        self.assertTrue(reply["ok"])
        self.assertIn("f0.npz", staged_files)
        self.assertIn("cam_cam_left.npz", staged_files)
        self.assertIn("cam_cam_right.npz", staged_files)
        self.assertIn("cam_cam_wrist.npz", staged_files)
        self.assertEqual(staged_files["cameras_json"]["primary"], "cam_left")
        self.assertEqual(
            set(staged_files["cameras_json"]["cameras"].keys()),
            {"cam_left", "cam_right", "cam_wrist"},
        )

    def test_wave45_aliases_on_plan_note_and_summarize_cameras(self):
        from steward.ego import plus_bench_hooks as bench_hooks
        from geometry_helpers import summarize_cameras
        from port_motion import prepare

        # 1. on_plan accepts {"note": ...} -> {}
        self.assertEqual(bench_hooks._validate("on_plan", {"note": "looks good"}), {})

        # 2. Waypoint aliases {'p': [...], 'q': [...]} and {'tcp': [...], 'q': [...]}
        sim = _SimPortServer()
        rt = TestBridgeMotionLoop._make_bridge(self, sim, group="robocasa")
        q_id = [1.0, 0.0, 0.0, 0.0]
        p1 = prepare(rt.link, [{"p": [0.6, 0.0, 0.9], "q": q_id}], {})
        p2 = prepare(rt.link, [{"tcp": [0.6, 0.0, 0.9], "q": q_id}], {})
        p3 = prepare(rt.link, [{"tcp": {"p": [0.6, 0.0, 0.9], "q": q_id}}], {})
        p4 = prepare(rt.link, [{"p": [0.6, 0.0, 0.9], "yaw": 0.2}], {})
        p5 = prepare(rt.link, [{"tcp": [0.6, 0.0, 0.9], "yaw_rad": 0.2}], {})
        self.assertEqual(p1[0]["command"]["tcp"]["position"], p3[0]["command"]["tcp"]["position"])
        self.assertEqual(p2[0]["command"]["tcp"]["position"], p3[0]["command"]["tcp"]["position"])
        self.assertEqual(p4[0]["command"]["tcp"]["orientation"], p5[0]["command"]["tcp"]["orientation"])

        # 3. summarize_cameras pure-geometry helper + auto-injection
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            depth = np.full((4, 4), 1000, dtype=np.uint16)
            sm = np.zeros((4, 4), dtype=np.int32)
            sm[1:3, 1:3] = 2
            K = np.array([[100.0, 0.0, 1.5], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]])
            T = np.eye(4)
            manifest = {"primary": "cam_a", "cameras": {"cam_a": "cam_cam_a.npz"}}
            np.savez_compressed(
                d / "f0.npz",
                depth_mm=depth, K=K, T_odom_camera=T, camera=np.array("cam_a"),
                sam_mask=sm, labels_json=np.array(json.dumps([{"id": 2, "label": "obj"}])),
                cameras_json=np.array(json.dumps(manifest)),
            )
            np.savez_compressed(
                d / "cam_cam_a.npz",
                depth_mm=depth, K=K, T_odom_camera=T, camera=np.array("cam_a"),
                sam_mask=sm, labels_json=np.array(json.dumps([{"id": 2, "label": "obj"}])),
            )
            summary = summarize_cameras(d)
            self.assertIn("cam_a", summary)
            self.assertEqual(len(summary["cam_a"]["masks"]), 1)
            self.assertEqual(summary["cam_a"]["masks"][0]["id"], 2)
            self.assertEqual(summary["cam_a"]["masks"][0]["px"], 4)
            self.assertAlmostEqual(summary["cam_a"]["masks"][0]["median_odom"][2], 1.0, places=3)
        wrapped = rt.with_sandbox_helpers({"source": "s = summarize_cameras(DATA)\n"})
        self.assertIn("def summarize_cameras", wrapped["source"])

    def test_wave5_render_multiview_grid_and_injection(self):
        from PIL import Image
        from geometry_helpers import render_multiview_grid

        sim = _SimPortServer()
        rt = TestBridgeMotionLoop._make_bridge(self, sim, group="robocasa")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
            sm = np.zeros((16, 16), dtype=np.int32)
            sm[4:10, 4:10] = 3
            manifest = {"primary": "cam_l", "cameras": {"cam_l": "cam_cam_l.npz", "cam_r": "cam_cam_r.npz"}}
            np.savez_compressed(d / "f0.npz", rgb=rgb, sam_mask=sm, camera=np.array("cam_l"), cameras_json=np.array(json.dumps(manifest)))
            np.savez_compressed(d / "cam_cam_l.npz", rgb=rgb, sam_mask=sm, camera=np.array("cam_l"))
            np.savez_compressed(d / "cam_cam_r.npz", rgb=rgb, sam_mask=sm, camera=np.array("cam_r"))
            out_png = d / "view.png"
            grid = render_multiview_grid(d, str(out_png), cell_size=128)
            self.assertIsInstance(grid, np.ndarray)
            self.assertEqual(grid.dtype, np.uint8)
            self.assertEqual(grid.shape, (128, 256, 3))
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (256, 128))
            # Single-camera filter works without writing a file by default
            grid_r = render_multiview_grid(d, cameras=["cam_r"], cell_size=128)
            self.assertEqual(grid_r.shape, (128, 128, 3))
        from steward.ego.python_worker import sandbox_args
        sargs = sandbox_args("test-container")
        self.assertIn("DATA=/case/data", sargs)
        with tempfile.TemporaryDirectory() as empty_td:
            with self.assertRaises(ValueError):
                render_multiview_grid(empty_td)
        wrapped = rt.with_sandbox_helpers({"source": "view = render_multiview_grid(DATA)\n"})
        self.assertIn("def render_multiview_grid", wrapped["source"])
        wrapped_rc = rt.with_sandbox_helpers({"source": "r = reachability_precheck([1,0,1], {'x':0,'y':0,'yaw':0})\n"})
        self.assertIn("def reachability_precheck", wrapped_rc["source"])

    def test_reachability_precheck_pure_geometry(self):
        from geometry_helpers import reachability_precheck
        ok = reachability_precheck([0.55, 0.2, 1.0], {"x": 0.0, "y": 0.0, "yaw": 0.0})
        self.assertTrue(ok["reachable"])
        self.assertEqual(ok["constraints"], [])
        far = reachability_precheck([2.0, 0.0, 0.2], {"x": 0.0, "y": 0.0, "yaw": 0.0})
        self.assertFalse(far["reachable"])
        names = {c["name"] for c in far["constraints"]}
        self.assertIn("horizontal_reach_m", names)
        self.assertIn("min_z_m", names)
        self.assertGreater(far["excess"]["horizontal_reach_m"], 0.0)
        self.assertGreater(far["excess"]["min_z_m"], 0.0)
        self.assertEqual(len(far["suggested_base_pose"]), 3)

    def test_astra_base_to_tcp_chaining_and_arrival_gating(self):
        from port_motion import prepare

        # 1. Chaining base -> tcp in one sequence is allowed, computes TCP in target base frame,
        # and automatically marks the base waypoint with require_arrived=True.
        sim = _SimPortServer(base_step_m=0.02)
        rt = TestBridgeMotionLoop._make_bridge(self, sim, group="robocasa")
        plans = prepare(rt.link, [
            {"base": [2.0, 0.0, 0.0], "ticks": 8},
            {"tcp": [2.5, 0.1, 1.0]},
        ], {})
        self.assertEqual(len(plans), 2)
        self.assertTrue(plans[0].get("require_arrived"))
        self.assertAlmostEqual(plans[1]["command"]["tcp"]["position"][0], 0.5, places=3)
        self.assertAlmostEqual(plans[1]["command"]["tcp"]["position"][1], 0.1, places=3)

        # 2. If the base waypoint times out before arrival, require_arrived=True MUST abort before tcp runs.
        job, last_motion = TestBridgeMotionLoop._run_plan(self, rt, plans)
        self.assertEqual(job["state"], "failed")
        self.assertEqual(len(last_motion["waypoints"]), 1)
        self.assertEqual(last_motion["waypoints"][0]["stop_reason"], "timeout")
        self.assertFalse(any("tcp" in c for c in sim.commands))


if __name__ == "__main__":
    unittest.main()
