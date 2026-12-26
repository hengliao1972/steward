"""CPU, native observation and action tests. Optional environment variables enable asset checks."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from port import Port, Rig, Unsupported, layout_file
from isaac import Isaac
from steward.ego.lite_motion import _atomic
from steward.ego.lite_port_motion import pose, prepare


@pytest.fixture
def rig():
    return Rig("robodojo-arx-x5")


@pytest.mark.parametrize("side", "LR")
def test_wrist_camera_faces_its_own_grasp_center(rig, side):
    q = rig.arm["home"]
    cam = next(c for c in rig.profile["cameras"] if c["body"] == side+"_camera")
    mount = rig.fk(cam["body"], q) @ pose(cam["mount"])
    center = rig.tip("tcp_"+side, q)[:3, 3]
    forward, left, up = mount[:3, :3].T @ (center-mount[:3, 3])
    assert forward > .05 and abs(left) < .001 and abs(up) < forward*.5


class Backend:
    official = False
    renderer = "test"
    steps = 0
    limit = 3
    success = done = False
    instruction = "Stack"

    def __init__(self, rig):
        self.joints = rig.arm["home"].copy()

    def state(self):
        return self.joints.copy()

    def step(self, action):
        self.last = action
        self.steps += 1


@pytest.fixture
def port(rig, tmp_path):
    return Port(Backend(rig), rig.profile, tmp_path, "stack_blocks", 0, 0)


def test_partial_targets_are_latched_and_idle_does_not_step(port, rig):
    robot = SimpleNamespace(rig=rig, group="robodojo", id=port.identity(), state=port.proprioception)
    waypoints = [{"joints": {"L_joint1": .12}}, _atomic(robot, "gripper", {"arm": "R", "action": "close"})]
    for item in prepare(robot, waypoints, []):
        port.command(item["command"])
    assert port.backend.last == dict(left_arm_joint_state=[.12, 0, 0, 0, 0, 0], right_arm_joint_state=[0]*6,
                                     left_ee_joint_state=[1.], right_ee_joint_state=[0.])
    assert port.wait_until(None, 3., 5.) == pytest.approx(3.08)
    assert port.backend.steps == 2
    assert set(port.identity()["cameras"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    assert {"task", "instruction", "success", "layout"}.isdisjoint(port.proprioception())


@pytest.mark.parametrize("bad", [
    {}, {"ticks": 1}, {"base": [0,0,0]}, {"joints": {"R_joint7": 0}},
    {"gripper": {"L": True}}, {"joints": {"L_joint1": float("nan")}},
    {"joints": {"L_joint2": 200}}, {"joints": {"L_joint1": .5}, "gripper": {"X": 0}},
])
def test_reject_invalid_actions_before_any_motion(port, bad):
    with pytest.raises(Unsupported):
        port.command(bad)
    assert port.backend.steps == 0 and port.targets["L_joint1"] == 0


def test_development_completion_never_publishes_native_success(port):
    port.backend.done = port.backend.success = True
    port.dump()
    record = json.loads((port.out / "eval.json").read_bytes())
    assert not record["official"] and not record["success"] and record["development_success"]
    with pytest.raises(Unsupported):
        port.command({"gripper": {"L": "open"}})


def test_failed_action_invalidates_episode(port):
    def error(_):
        port.backend.steps += 1
        raise RuntimeError("unstable")

    port.frames["cam_head"] = object()
    port.backend.step = error
    with pytest.raises(RuntimeError, match="unstable"):
        port.command({"gripper": {"R": 0}})
    record = json.loads((port.out / "eval.json").read_bytes())
    assert record["success"] is None and record["development_success"] is None
    assert record["steps"] == 1 and not port.frames
    for observation in (port.capture, port.sensors, port.proprioception):
        with pytest.raises(Unsupported, match="invalid episode"):
            observation()
    with pytest.raises(Unsupported):
        port.command({"gripper": {"R": 0}})


def test_native_observation_uses_measured_fingers_and_terminal_reward():
    native = Isaac.__new__(Isaac)
    view = dict(color=np.zeros((1, 3, 3), np.uint8), depth=np.array([[.654, np.inf, np.nan]]),
                intrinsic_matrix=np.eye(3), extrinsic_matrix=np.eye(4))
    obs = dict(state=dict(left_arm_joint_state=[.1]*6, right_arm_joint_state=[.2]*6),
               instruction="Stack", vision={"cam_head": view})
    robots = [SimpleNamespace(type="target", arm_name=s+"_arm") for s in ("left", "right")]
    native.env = env = SimpleNamespace(
        unstable_envs=set(), take_action_cnt=[0], end_flag=[False], success=[True],
        obs_manager=SimpleNamespace(render_for_capture=lambda: None, get_obs=lambda **kw: [obs]),
        robot_manager=SimpleNamespace(robot_list=robots, get_end_effector_real_val=lambda r: [[.02, .03]]))
    native.refresh()
    assert not native.success
    assert native.state()["L_joint7"] == .02 and native.state()["R_joint8"] == .03
    np.testing.assert_allclose(native.camera("cam_head"), np.diag([1, -1, -1, 1]))
    _, depth = native.capture("cam_head", dict(width=3, height=1, K=np.eye(3)))
    assert depth.tolist() == [[654, 0, 0]]
    env.take_action_cnt[0] = 1
    env.end_flag[0] = True
    native.refresh()
    assert native.success
    env.unstable_envs.add(0)
    with pytest.raises(RuntimeError, match="Unstable"):
        native.refresh()


@pytest.mark.skipif(not os.getenv("ROBODOJO_ASSETS"), reason="requires downloaded RoboDojo Assets")
def test_cpu_physics_and_calibration(rig, tmp_path):
    from cpu import Cpu

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    layout = layout_file(assets, "stack_blocks", 0, 0)
    backend = Cpu(rig.profile, assets, "stack_blocks", layout)
    with pytest.raises(ValueError, match="Unknown CPU task"):
        Cpu(rig.profile, assets, "other", layout)
    port = Port(backend, rig.profile, tmp_path, "stack_blocks", 0, 0)
    before = port.camera_calibration()
    port.command({"joints": {"L_joint1": .15, "R_joint1": -.15}, "gripper": {"R": "close"}})
    joints = backend.state()
    assert joints["L_joint1"] > .1 and joints["R_joint1"] < -.1
    assert port.proprioception()["grippers"]["R_link6"]["openingM"] < .06
    for side in "LR":
        np.testing.assert_allclose(backend.tip(side), rig.tip("tcp_"+side, joints), atol=1e-6)
    assert before != port.camera_calibration()
    for rgb, depth in port.capture().values():
        assert rgb.shape == (480, 640, 3) and depth.shape == (480, 640)
        assert rgb.std() > 1 and (depth > 0).mean() > .1


@pytest.mark.skipif(not os.getenv("ROBODOJO_SOURCE"), reason="requires upstream checkout and OmegaConf")
def test_native_configurations(monkeypatch):
    from isaac import configuration

    source = Path(os.environ["ROBODOJO_SOURCE"]).resolve()
    monkeypatch.syspath_prepend(str(source))
    tasks = [p.stem for p in (source / "task/RoboDojo/config").glob("*.yml") if not p.stem.startswith("_")]
    from dojo_tasks import CONFIGS
    assert CONFIGS == sorted(tasks)
    for task in tasks:
        cfg = configuration(source, task, 0)
        assert cfg.sim.scene.num_envs == 1 and cfg.camera.default_frequency == 25
        assert cfg.eval_cfg.observation.vision.depth
        assert cfg.camera.annotator.cam_head.distance_to_image_plane_capture.device == "cpu"


@pytest.mark.skipif(not os.getenv("ROBODOJO_ASSETS"), reason="requires downloaded RoboDojo Assets")
def test_language_scene_observes_the_requested_order(rig):
    from cpu import Cpu

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    task = "stack_blocks_by_language"
    backend = Cpu(rig.profile, assets, task, layout_file(assets, task, 0, 0))
    assert backend.limit == 400 and "blue, yellow, orange" in backend.instruction
    action = {arm+suffix: value for arm in ("left", "right")
              for suffix, value in (("_arm_joint_state", [0.]*6), ("_ee_joint_state", [1.]))}
    for order, expected in [([2, 1, 0], False), ([0, 1, 2], True)]:
        for level, index in enumerate(order):
            block = backend.data.body(f"block_{index}")
            addr = backend.model.body(block.id).jntadr[0]
            backend.data.joint(addr).qpos[:] = [0., -.1, .7825 + .035 * level, 1., 0., 0., 0.]
            backend.data.joint(addr).qvel[:] = 0.
        backend.step(action)
        assert backend.success is expected


def test_v0_gripper_alias_settles_within_budget_and_records_actual_steps(port):
    port.settle_gripper = True
    with pytest.raises(Unsupported):
        port.command({"gripper": {"L": "close", "left": "open"}})
    assert port.backend.steps == 0
    reply = port.command({"gripper": {"L_link6": "close"}})
    assert reply["simSteps"] == 2 and port.backend.steps == 2
    assert port.proprioception()["grippers"]["L_link6"]["holding"]
    assert json.loads((port.out / "commands.jsonl").read_text())["steps"] == 2
    port.backend.done = False
    def last_step(action):
        port.backend.steps += 1
        port.backend.done = True
    port.backend.step = last_step
    assert port.command({"gripper": {"left": "open"}})["simSteps"] == 1
    assert not port.proprioception()["grippers"]["L_link6"]["holding"]


@pytest.mark.skipif(not (os.getenv("ROBODOJO_ASSETS") and os.getenv("ROBODOJO_SOURCE")), reason="requires X5 sources")
def test_x5_profile_matches_upstream_inputs():
    from generate import generate

    profile = Path(__file__).resolve().parents[3] / "embodiments/generated/robodojo-arx-x5.yaml"
    assert generate(Path(os.environ["ROBODOJO_SOURCE"]), Path(os.environ["ROBODOJO_ASSETS"])) == json.loads(profile.read_bytes())


@pytest.mark.parametrize(("backend", "renderer"), [
    ("cpu", "mujoco-cpu"),
    ("cpu-usd", "mujoco-cpu-usd-tex-lit"),
    ("physx", "physx-cpu-steward-tex-lit"),
    ("isaac-cpu", "physx-cpu-steward-tex-lit"),
    ("isaac-npu", "ascend-t2-isaac-npu"),
    ("isaac", "isaac-rtx"),
])
def test_benchmark_launches_with_registered_extensions_and_matching_renderer(tmp_path, monkeypatch, backend, renderer):
    from install import install
    from steward import benchmark

    extensions = tmp_path / "cpu {build}"
    extensions.mkdir()
    cann = tmp_path / "cann"
    cann_python = cann / "python" / "site-packages"
    dynamics = extensions / "dynamics.so"
    dynamics.touch()
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(cann))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "9")
    monkeypatch.setenv("STEWARD_NPU_TEX_VENDOR", str(tmp_path / "vendor"))
    monkeypatch.setenv("STEWARD_NPU_DYNAMICS", "unregistered.so")
    monkeypatch.setenv("STEWARD_ISAAC51_SOURCE", str(tmp_path / "other"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path / "unrelated"), str(cann_python)]))
    monkeypatch.setenv("ASCEND_TEST_TOKEN", "private")
    npu = backend == "isaac-npu"
    install(tmp_path, assets=extensions, extensions=extensions, isaac_source=tmp_path,
            npu_dynamics=dynamics if npu else None)
    root, scenes, _ = benchmark._catalog(SimpleNamespace(bench_root=tmp_path, split=None))
    spec = scenes["robodojo"]
    result = {"scenario": "bench:robodojo", "renderer": "auto", "mode": "smoke",
              "params": dict(spec["params"], backend=backend)}

    class LaunchRecorded(Exception):
        pass

    def record(command, cwd, env, log):
        assert command[command.index("--backend")+1] == backend
        assert command[command.index("--assets")+1] == str(extensions.resolve())
        assert "ASCEND_TEST_TOKEN" not in env
        if npu:
            assert env["PYTHONPATH"].split(os.pathsep) == [str(extensions.resolve()), str(cann_python)]
            assert env["ASCEND_RT_VISIBLE_DEVICES"] == "9"
            assert env["STEWARD_NPU_TEX_VENDOR"] == str(tmp_path / "vendor")
            assert env["STEWARD_NPU_DYNAMICS"] == str(dynamics.resolve())
        else:
            assert env["PYTHONPATH"] == str(extensions.resolve())
            assert {"ASCEND_RT_VISIBLE_DEVICES", "STEWARD_NPU_TEX_VENDOR", "STEWARD_NPU_DYNAMICS"}.isdisjoint(env)
        assert env["STEWARD_ISAAC51_SOURCE"] == str(tmp_path.resolve())
        assert result["renderer"] == env["STEWARD_BENCH_RENDERER"] == renderer
        raise LaunchRecorded

    monkeypatch.setattr(benchmark, "_adapter", record)
    monkeypatch.setattr(benchmark, "_free_port", lambda: 12345)
    with pytest.raises(LaunchRecorded):
        benchmark._episode(SimpleNamespace(bench_timeout=30), root, spec, tmp_path, result)


def test_isaac_npu_uses_visible_card_and_closes_on_serve_error(tmp_path, monkeypatch, rig):
    import port

    layout = tmp_path / "Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_0.json"
    layout.parent.mkdir(parents=True)
    layout.write_text("{}")
    out = tmp_path / "episode"
    backend = Backend(rig)
    backend.renderer = "ascend-t2-isaac-npu"
    backend.closed = False
    backend.renders = 0
    backend.close = lambda: setattr(backend, "closed", True)
    backend.evidence = lambda: dict(physics_steps=backend.steps*10, render_frames=backend.renders)

    def capture(name, spec):
        backend.renders += 1
        return name, spec["width"]

    def constructor(profile, assets, task, path, *, device):
        assert profile == rig.profile and device == 0
        assert assets == tmp_path and task == "stack_blocks" and path == layout.resolve()
        return backend

    def serve(adapter, **kwargs):
        assert kwargs["banner"] == "RoboDojo ascend-t2-isaac-npu"
        assert adapter.frame("cam_head") == adapter.frame("cam_head") == ("cam_head", 640)
        assert json.loads((out/"eval.json").read_bytes())["evidence"]["render_frames"] == 1
        adapter.command({"joints": {"L_joint1": .15}})
        result = json.loads((out/"eval.json").read_bytes())
        assert not result["official"] and not result["leaderboard_eligible"]
        assert result["evidence"] == dict(physics_steps=10, render_frames=1)
        assert result["renderer"] == backend.renderer
        raise RuntimeError("server stopped")

    backend.capture = capture
    monkeypatch.setitem(sys.modules, "isaac_npu", SimpleNamespace(IsaacNpu=constructor))
    monkeypatch.setattr(port, "serve", serve)
    monkeypatch.setattr(sys, "argv", ["port.py", "--assets", str(tmp_path), "--backend", "isaac-npu",
                                      "--out", str(out), "--port", "12345"])
    with pytest.raises(RuntimeError, match="server stopped"):
        port.main()
    assert backend.closed


def test_isaac_npu_allows_runtime_paths_but_rejects_missing_registered_library(tmp_path, monkeypatch):
    from install import install
    from steward import benchmark

    with pytest.raises(FileNotFoundError):
        install(tmp_path, assets=tmp_path, npu_dynamics=tmp_path/"missing.so")
    install(tmp_path, assets=tmp_path)
    root, scenes, _ = benchmark._catalog(SimpleNamespace(bench_root=tmp_path, split=None))
    spec = scenes["robodojo"]
    monkeypatch.setenv("STEWARD_NPU_DYNAMICS", str(tmp_path/"runtime.so"))
    monkeypatch.setenv("STEWARD_ISAAC51_SOURCE", str(tmp_path))
    _, env = benchmark._command(root, spec, dict(spec["params"], backend="isaac-npu"), spec["body"],
                                12345, tmp_path, "ascend-t2-isaac-npu")
    assert env["STEWARD_NPU_DYNAMICS"] == str(tmp_path/"runtime.so")
    assert env["STEWARD_ISAAC51_SOURCE"] == str(tmp_path)


def test_gripper_reports_cloth_even_when_pads_reach_the_minimum_aperture(port):
    port.backend.cloth_grasps = lambda: dict(L=3, R=0)
    port.backend.joints.update(L_joint7=0., L_joint8=0.)
    port.grip = dict(L=0., R=0.)
    feedback = port.proprioception()["grippers"]
    assert feedback["L_link6"]["holding"]
    assert not feedback["R_link6"]["holding"]
    port.backend.cloth_grasps = lambda: None
    assert not port.proprioception()["grippers"]["L_link6"]["holding"]
