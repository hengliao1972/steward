"""Exercise the SimplerEnv adapter offline using synthetic robot observations."""
import importlib.util
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from steward.ego.specs.registry import compute_finger_gap_m, resolve_from_identity
from steward.ego.universal_route_a_bridge import HoldStateTracker
from steward.ego.universal_runtime import NativeEgoRuntime


@pytest.fixture
def port(monkeypatch):
    pytest.importorskip("transforms3d")
    for name in ("STEWARD_BODY", "STEWARD_PROFILE_DIR", "STEWARD_EVAL_FD", "SX_ROBOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SX_STEP_COUNT", "all")
    monkeypatch.setenv("SX_STOP_ON_SUCCESS", "0")
    monkeypatch.setenv("STEWARD_BENCH_RENDERER", "native")
    path = Path(__file__).resolve().parents[1] / "benchmarks/simplerenv/simplerenv_port.py"
    spec = importlib.util.spec_from_file_location("simplerenv_port", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("body,hz,count", [
    ("simplerenv-google-robot", 3, 540),
    ("simplerenv-widowx", 5, 96),
])
def test_robot_profile_and_control_rate(body, hz, count):
    identity = {"robotId": "robot-1", "embodiment": body, "tcpControl": "delta"}
    bundle = resolve_from_identity(identity)
    sim, arm = bundle.simulator, bundle.embodiment
    assert sim.id == arm.id == body.replace("-", "_")
    assert sim.control_freq_hz == hz
    assert sim.primary_camera == arm.primary_camera
    assert sim.wrist_camera is arm.wrist_camera is None
    assert sum(t["episodes"] for t in sim.launch["tasks"].values()) == count
    runtime = object.__new__(NativeEgoRuntime)
    runtime.body, runtime._identity, runtime._graspnet_embodiment = body, identity, None
    planner = runtime._resolve_graspnet_embodiment()
    assert planner.control_dt_s == pytest.approx(1 / hz)
    assert planner.hold_feedback_mode == "port_boolean"
    tracker = HoldStateTracker()
    grip = {"state": "closed", "fingerQpos": [0.5, 0.5]}
    assert tracker.verify(None, grip, planner)[1] == "unverified"
    for holding in (True, False):
        assert tracker.verify(None, dict(grip, holding=holding), planner)[0] is holding
    if hz == 3:
        assert math.isnan(compute_finger_gap_m(grip["fingerQpos"], mode=planner.finger_qpos_mode))


def test_task_bounds_and_horizons(port, tmp_path):
    total = 0
    for key in port.KEYS:
        grid = port.episodes(key)
        sim = resolve_from_identity({"embodiment": grid[0]["robot"]}).simulator
        expected = sim.launch["tasks"][key]
        assert len(grid) == expected["episodes"]
        assert all(ep["max_episode_steps"] == expected["max_steps"] and
                   ep["control_freq"] == sim.control_freq_hz for ep in grid)
        total += len(grid)
        for invalid in (-1, False, len(grid)):
            with pytest.raises(ValueError):
                port.SimplerPort(key, invalid, str(tmp_path))
    assert total == 636


def test_native_tcp_pose_and_delta_in_rotated_base(port):
    bot = object.__new__(port.SimplerPort)
    bot.root_p, bot.root_R = np.array([1., -2., 0.2]), port._rz(0.86)
    bot.is_widowx = False
    bot.dt, bot.t = 1 / 3, 0.
    bot.heading_target = bot.heading = bot.grip_pending = 0.
    bot.arm_goal = None
    bot.key, bot.idx = 'coke_h', 0
    bot.gripper = bot.joints = lambda: {}
    p, R = np.array([.5, .2, .3]), port._ry(.4)
    bot._tcp = lambda: (bot.root_p + bot.root_R @ p, bot.root_R @ R)
    pose = bot.proprioception()
    T = np.array(pose["tcp"])
    np.testing.assert_allclose(T[:3, 3], pose["tcpInBase"]["p"])
    np.testing.assert_allclose(T[:3, :3], port.quat2mat(pose["tcpInBase"]["q"]), atol=1e-7)
    T[:3, 3] += [.02, 0, -.01]
    T[:3, :3] = port._rx(.12) @ T[:3, :3]
    bot.command({"tcp": T.round(5).tolist()})
    np.testing.assert_allclose(bot._action(), [.02, 0, -.01, .12, 0, 0, 0], atol=1e-5)
    goal = bot.arm_goal
    for invalid in ([], [[1], []], None, {}, np.full((4, 4), np.nan),
                    np.diag([1, 1, 1, 2]), np.diag([1, 1, -1, 1]), np.diag([2, 1, 1, 1]),
                    dict(action="move_tcp_delta", frame="base", rotation=[0]*3, translation=[0])):
        with pytest.raises(port.Unsupported):
            bot.command({"tcp": invalid})
        assert bot.arm_goal is goal
    bot.command({"tcp": dict(action="move_tcp_delta", frame="base",
                             translation=[.01, 0, 0], rotation=[0, .04, 0])})
    np.testing.assert_allclose(bot._action(), [.01, 0, 0, 0, .04, 0, 0], atol=1e-7)


@pytest.mark.parametrize("key,cam,w,h,f,y,z", [
    ("coke_s", "overhead_camera", 640, 512, 425.0, 0.0, 1.29),
    ("widowx_stack_cube", "3rd_view_camera", 640, 480, 623.588, -0.16, 0.36),
    ("widowx_put_eggplant_in_basket", "3rd_view_camera", 640, 480, 623.588, -0.21, 0.39),
])
def test_camera_gripper_and_endpoint(port, tmp_path, monkeypatch, key, cam, w, h, f, y, z):
    widow = key.startswith("widowx")
    names = port.WIDOWX_FINGERS if widow else port.FINGERS
    robot = NS(get_active_joints=lambda: [NS(name=n) for n in names],
               get_pose=lambda: NS(p=[1, 2, 0], q=[1, 0, 0, 0]))
    rig = NS(_scene=None, get_language_instruction=lambda: "pick up the object", agent=NS(robot=robot),
             _cameras={cam: NS(camera=NS(width=w, height=h))})
    K = [[f, 0, w/2], [0, f, h/2], [0, 0, 1]]
    extrinsic = np.eye(4)
    extrinsic[:3, 3] = [-1, -2-y, -z]
    obs = dict(agent={"qpos": [0.022 if widow else 0.5] * 2}, extra={"tcp_pose": [1, 2, 1, 1, 0, 0, 0]},
               camera_param={cam: dict(intrinsic_cv=K, extrinsic_cv=extrinsic)},
               image={cam: dict(rgb=np.zeros((h, w, 3)), depth=np.full((h, w, 1), 0.125))})
    actions = []

    def step(action):
        actions.append(action)
        return obs, 0, True, False, {"success": len(actions) == 1}

    monkeypatch.setattr(port, "build_env", lambda ep: (NS(unwrapped=rig, step=step), obs))
    bot = port.SimplerPort(key, 0, str(tmp_path), frame_dt=0)
    assert bot.identity()["tcpControl"] == "delta"
    view = bot.kinematics()["views"][cam]
    np.testing.assert_allclose(np.array(view["camera_to_base"])[:3, 3], [0, y, z])
    assert view["fx"] == bot.body["cameras"][0]["intrinsics"]["fx"] == f
    with np.load(io.BytesIO(bot.rgbd(cam))) as frame:
        assert frame["depth"].shape == (h, w) and frame["depth"][0, 0] == 125
    with pytest.raises(port.Unsupported):
        bot.command({"base": [0.1, 0, 0]})
    bot.command({"tcp": dict(action="move_tcp_delta", frame="base", translation=[0.01, 0, 0], rotation=[0]*3)})
    np.testing.assert_allclose(bot.arm_goal[0], [1.01, 2, 1])
    bot.command({"tcpHold": True})
    bot.command({"gripper": "close"})
    assert bot.gripper()["holding"] and bot.steps == (3 if widow else 2)
    assert [a[6] for a in actions] == ([-1, -1, -1] if widow else [1, 0])
    report = tmp_path / "eval.json"
    assert "success" not in json.loads(report.read_bytes())
    bot.wait_until(bot.max_steps * bot.dt, 0, 5)
    final = json.loads(report.read_bytes())
    assert final["final"] and not final["success"]
    assert bot.sim_steps == bot.steps == bot.max_steps
    with pytest.raises(port.EpisodeOver):
        bot.wait_until(None, bot.dt, 5)
