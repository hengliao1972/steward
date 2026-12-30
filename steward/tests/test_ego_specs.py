"""Unit tests for the two-layer Embodiment & Simulator Spec DB and cross-gripper CGN mapping."""
from __future__ import annotations

import numpy as np

from steward.ego.graspnet_planner import (
    GraspCandidate,
    adapt_cgn_candidates_for_embodiment,
    check_gripper_collision,
    flange_to_pinch_pose,
    pinch_pose_to_tcp,
    pinch_to_flange_pose,
    plan_6dof_grasps,
    propose_geometric_grasps,
    tcp_pose_to_pinch,
)
from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, TrackedObj, _tool_rotation_from_tcp
from steward.ego.specs import (
    compute_finger_gap_m,
    get_embodiment,
    get_simulator,
    list_embodiments,
    list_simulators,
    reload_specs,
    resolve_from_identity,
)


def test_all_specs_load_and_cross_reference():
    reload_specs()
    embs = list_embodiments()
    sims = list_simulators()
    assert set(embs) == {
        "aloha_viperx",
        "cobot_magic",
        "franka_panda",
        "franka_robotiq_2f85",
        "metaworld_sawyer",
        "robocasa_panda_omron",
        "robotwin_aloha_agilex",
        "simplerenv_google_robot",
        "simplerenv_widowx",
        "steward_bot",
    }
    assert set(sims) == {
        "aloha",
        "calvin",
        "libero",
        "libero_plus",
        "libero_pro",
        "maniskill3",
        "metaworld",
        "molmospaces",
        "robocasa",
        "robotwin",
        "simplerenv_google_robot",
        "simplerenv_widowx",
        "steward",
        "vlabench",
    }
    for sid in sims:
        spec = get_simulator(sid)
        assert spec.default_embodiment in embs, f"{sid} references unknown embodiment {spec.default_embodiment}"
        assert spec.control_dt_s > 0.0
        assert spec.max_steps > 0


def test_aliases_and_resolve_from_identity():
    assert get_embodiment("libero-mounted-panda-floor").id == "franka_panda"
    assert get_embodiment("sawyer").id == "metaworld_sawyer"
    assert get_embodiment("panda-omron").id == "robocasa_panda_omron"
    assert get_embodiment("aloha-agilex").id == "robotwin_aloha_agilex"
    assert get_embodiment("widowx-250").id == "simplerenv_widowx"
    assert get_embodiment("google-robot").id == "simplerenv_google_robot"
    assert get_embodiment("vx300s").id == "aloha_viperx"
    assert get_embodiment("molmospaces-franka").id == "franka_robotiq_2f85"

    b_lib = resolve_from_identity({"body": "libero-mounted-panda", "episode": "libero-spatial-t0-i0"})
    assert b_lib.embodiment.id == "franka_panda"
    assert b_lib.simulator is not None and b_lib.simulator.id == "libero"

    b_pro = resolve_from_identity({"body": "libero-mounted-panda", "episode": "libero-pro-libero_10_task-t0-i0"})
    assert b_pro.simulator is not None and b_pro.simulator.id == "libero_pro"

    b_plus = resolve_from_identity({"body": "libero-mounted-panda", "episode": "libero-plus-libero_spatial-t608-i0"})
    assert b_plus.simulator is not None and b_plus.simulator.id == "libero_plus"

    b_mw = resolve_from_identity({"body": "metaworld-sawyer", "episode": "metaworld-coffee-push-v3-v0"})
    assert b_mw.embodiment.id == "metaworld_sawyer"
    assert b_mw.simulator is not None and b_mw.simulator.id == "metaworld"
    assert b_mw.embodiment.orientation_controllable is False
    assert b_mw.embodiment.gripper.finger_qpos_mode == "closing_sum"
    assert b_mw.embodiment.gripper.width_grasp_check_reliable is False

    b_rc = resolve_from_identity({"body": "robocasa-panda-omron"}, benchmark_hint="robocasa")
    assert b_rc.embodiment.id == "robocasa_panda_omron"
    assert b_rc.embodiment.mobile_base is True
    assert b_rc.simulator is not None and b_rc.simulator.id == "robocasa"
    assert len(b_rc.simulator.vlm_prompt_hints) >= 1
    assert not hasattr(b_rc.simulator, "skill_overrides")
    joined_hints = " ".join(b_rc.simulator.vlm_prompt_hints).lower()
    for banned in ("microwave", "fridge", "toaster", "faucet"):
        assert banned not in joined_hints, f"unexpected appliance word {banned!r} in robocasa hints"

    b_rt = resolve_from_identity({"body": "robotwin-aloha-agilex"}, benchmark_hint="robotwin")
    assert b_rt.embodiment.id == "robotwin_aloha_agilex"
    assert b_rt.embodiment.bimanual is True
    assert abs(b_rt.embodiment.gripper.flange_to_pinch_m - 0.0) < 1e-6
    assert abs(b_rt.embodiment.gripper.pinch_center_z_m - 0.016) < 1e-6
    assert b_rt.simulator is not None and b_rt.simulator.id == "robotwin"
    assert abs(b_rt.simulator.control_dt_s - 0.05) < 1e-6

    b_ms = resolve_from_identity({"body": "molmospaces-franka"}, benchmark_hint="molmospaces")
    assert b_ms.embodiment.id == "franka_robotiq_2f85"
    assert abs(b_ms.embodiment.gripper.max_width_m - 0.087) < 1e-6


def test_finger_gap_all_modes():
    panda = get_embodiment("franka_panda")
    sawyer = get_embodiment("metaworld_sawyer")
    robotiq = get_embodiment("franka_robotiq_2f85")

    assert abs(panda.gripper.compute_gap_m([0.04, -0.04]) - 0.08) < 1e-6
    assert abs(sawyer.gripper.compute_gap_m([0.0, 0.0]) - 0.072) < 1e-6
    assert abs(sawyer.gripper.compute_gap_m([0.04, -0.03]) - 0.002) < 1e-6
    assert abs(robotiq.gripper.compute_gap_m([0.0]) - 0.087) < 1e-6
    assert abs(robotiq.gripper.compute_gap_m([1.0]) - 0.0) < 1e-6
    assert abs(robotiq.gripper.compute_gap_m([0.5]) - 0.0435) < 1e-6

    assert abs(Direct6DoFPort.finger_gap({"gripper": {"fingerQpos": [0.02, -0.02]}}) - 0.04) < 1e-6
    assert (
        abs(
            Direct6DoFPort.finger_gap(
                {"gripper": {"fingerQpos": [0.04, -0.03]}},
                mode="closing_sum",
                max_width_m=0.072,
            )
            - 0.002
        )
        < 1e-6
    )
    assert abs(compute_finger_gap_m([0.05, -0.05], mode="closing_sum", max_width_m=0.072)) == 0.0


def test_semantic_frame_and_hidden_goal_tasks():
    lib = get_simulator("libero")
    rc = get_simulator("robocasa")
    rt = get_simulator("robotwin")
    mw = get_simulator("metaworld")

    assert np.allclose(lib.semantic_frame.right_vec, [0.0, 1.0, 0.0])
    assert np.allclose(rc.semantic_frame.right_vec, [0.0, -1.0, 0.0])
    assert np.allclose(rt.semantic_frame.right_vec, [0.0, -1.0, 0.0])

    T_canon = np.eye(4)
    T_canon[:3, :3] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    proj = lib.semantic_frame.project_to_camera(T_canon)
    assert proj["descriptions"]["right"] == "image-RIGHT"
    assert lib.semantic_frame.camera_prompt_note(T_canon, always_include=True) != ""

    T_rot = np.eye(4)
    T_rot[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    note = lib.semantic_frame.camera_prompt_note(T_rot, camera_name="agentview")
    assert "ROTATED" in note

    # PR #113 restored official colored goal sites in metaworld_port.py, so all virtual-goal tasks are observable.
    assert mw.is_goal_observable("coffee-push-v3") is True
    assert mw.is_goal_observable("pick-place-wall-v3") is True
    assert mw.is_goal_observable("reach-v3") is True
    assert len(mw.hidden_goal_tasks) == 0


def test_cgn_width_and_orientation_adaptation():
    widowx = get_embodiment("simplerenv_widowx").to_planner_spec()
    google = get_embodiment("simplerenv_google_robot").to_planner_spec()
    panda = get_embodiment("franka_panda").to_planner_spec()
    sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()

    # Top-down grasp pose (+Z pointing down)
    R_down = np.diag([1.0, -1.0, -1.0])
    T_ok = np.eye(4)
    T_ok[:3, :3] = R_down
    T_ok[:3, 3] = [0.30, 0.0, 0.05]

    c_wide = GraspCandidate(T_base_tcp=T_ok.copy(), score=0.9, width_m=0.070, source="cgn")
    c_narrow = GraspCandidate(T_base_tcp=T_ok.copy(), score=0.7, width_m=0.040, source="cgn")

    plans, stats = plan_6dof_grasps([c_wide, c_narrow], None, embodiment=widowx)
    assert stats["width_rejected"] == 1
    assert len(plans) == 1
    assert abs(plans[0].width_m - 0.040) < 1e-6

    # CGN clips wide Panda predictions to exactly 0.080m; Panda must keep them while narrower jaws reject.
    c_panda_max = GraspCandidate(T_base_tcp=T_ok.copy(), score=0.85, width_m=0.080, source="cgn")
    plans_pm, stats_pm = plan_6dof_grasps([c_panda_max], None, embodiment=panda)
    assert stats_pm["width_rejected"] == 0 and len(plans_pm) == 1
    _, stats_sm = adapt_cgn_candidates_for_embodiment([c_panda_max], sawyer)
    _, stats_wm = adapt_cgn_candidates_for_embodiment([c_panda_max], widowx)
    assert stats_sm["width_rejected"] == 1 and stats_wm["width_rejected"] == 1

    # Wide 11cm block: Panda (8.0cm) rejects, Google Robot (14.37cm) generates geometric grasps.
    rng = np.random.default_rng(7)
    block = rng.uniform([-0.055, -0.055, 0.0], [0.055, 0.055, 0.06], size=(300, 3))
    block[:, 0] += 0.40
    assert propose_geometric_grasps(block, embodiment=panda) == []
    assert len(propose_geometric_grasps(block, embodiment=google)) > 0

    # Fixed-orientation Sawyer: reject 70deg tilted CGN proposal, snap aligned one to R_locked.
    th = np.radians(70.0)
    R_tilt = R_down @ np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
    T_tilt = np.eye(4)
    T_tilt[:3, :3] = R_tilt
    T_tilt[:3, 3] = [0.0, 0.60, 0.05]
    c_tilt = GraspCandidate(T_base_tcp=T_tilt, score=0.95, width_m=0.035, source="cgn")

    th_small = np.radians(15.0)
    R_small = R_down @ np.array(
        [[np.cos(th_small), 0.0, np.sin(th_small)], [0.0, 1.0, 0.0], [-np.sin(th_small), 0.0, np.cos(th_small)]]
    )
    T_small = np.eye(4)
    T_small[:3, :3] = R_small
    T_small[:3, 3] = [0.0, 0.60, 0.05]
    c_small = GraspCandidate(T_base_tcp=T_small, score=0.80, width_m=0.035, source="cgn")

    adapted, astats = adapt_cgn_candidates_for_embodiment([c_tilt, c_small], sawyer, R_locked=R_down)
    assert astats["ori_rejected"] == 1
    assert len(adapted) == 1
    assert np.allclose(adapted[0].T_base_tcp[:3, :3], R_down)

    # Finger-only fallback kicks in ONLY for fixed-orientation arm when palm touches wall points.
    # With Sawyer pinch_center_z_m=-0.018, TCP Z = 0.05-0.018 = 0.032, so fingers span z=[0.032, 0.122]
    # and palm spans z=[0.117, 0.172]. Put wall points strictly in the palm band [0.130, 0.165].
    palm_wall = rng.uniform([-0.04, -0.02, 0.08], [0.04, 0.02, 0.115], size=(20, 3))
    palm_wall[:, 0] += 0.0
    palm_wall[:, 1] += 0.60
    palm_wall[:, 2] += 0.05
    plans_s, stats_s = plan_6dof_grasps([c_small], palm_wall, R_locked=R_down, embodiment=sawyer)
    assert len(plans_s) == 1
    assert stats_s["finger_only_fallback"] is True

    # 6-DoF arm MUST NOT trigger finger-only fallback on the exact same palm collision.
    T_p_col = T_small.copy()
    T_p_col[:3, 3] = [0.0, 0.60, 0.05]
    palm_wall_p = np.repeat(np.array([[0.0, 0.60, 0.13]]), 20, axis=0)
    plans_p, stats_p = plan_6dof_grasps(
        [GraspCandidate(T_base_tcp=T_p_col, score=0.8, width_m=0.035, source="cgn")],
        palm_wall_p,
        embodiment=panda,
    )
    assert len(plans_p) == 0
    assert stats_p["finger_only_fallback"] is False


def test_dynamic_gripper_obbs_and_pinch_flange_roundtrip():
    widowx = get_embodiment("simplerenv_widowx").to_planner_spec()
    panda = get_embodiment("franka_panda").to_planner_spec()

    # Point at local x=0.075, z=-0.08 hits Panda palm (half-x=0.106) but clears WidowX palm (half-x=0.048).
    T_id = np.eye(4)
    pt = np.repeat(np.array([[0.075, 0.0, -0.08]]), 5, axis=0)
    ok_p, hits_p, _ = check_gripper_collision(T_id, pt, width_m=0.03, embodiment=panda)
    ok_w, hits_w, _ = check_gripper_collision(T_id, pt, width_m=0.03, embodiment=widowx)
    assert ok_p is False and hits_p == 5
    assert ok_w is True and hits_w == 0

    # Round-trip pinch <-> flange for RoboTwin, Sawyer, Panda, plus explicit 84.6mm shift.
    from dataclasses import replace

    for eid in ("robotwin_aloha_agilex", "metaworld_sawyer", "franka_panda"):
        spec = get_embodiment(eid).to_planner_spec()
        T_pinch = np.eye(4)
        T_pinch[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_pinch[:3, 3] = [0.25, -0.10, 0.12]
        T_flange = pinch_to_flange_pose(T_pinch, spec)
        T_back = flange_to_pinch_pose(T_flange, spec)
        assert np.allclose(T_back, T_pinch, atol=1e-9)
        assert abs(np.linalg.norm(T_pinch[:3, 3] - T_flange[:3, 3]) - abs(spec.flange_to_pinch_m)) < 1e-6
    shifted_spec = replace(get_embodiment("robotwin_aloha_agilex").to_planner_spec(), flange_to_pinch_m=0.0846)
    T_pinch_s = np.eye(4)
    T_pinch_s[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_pinch_s[:3, 3] = [0.25, -0.10, 0.12]
    T_flange_s = pinch_to_flange_pose(T_pinch_s, shifted_spec)
    assert np.allclose(flange_to_pinch_pose(T_flange_s, shifted_spec), T_pinch_s, atol=1e-9)
    assert abs(np.linalg.norm(T_pinch_s[:3, 3] - T_flange_s[:3, 3]) - 0.0846) < 1e-6


class _FakePort:
    def __init__(self, identity_dict: dict, finger_qpos=(0.0, 0.0)):
        self._id = identity_dict
        self._fq = list(finger_qpos)

    def identity(self) -> dict:
        return dict(self._id)

    def proprioception(self) -> dict:
        return {"gripper": {"state": "closed", "fingerQpos": self._fq}}

    @staticmethod
    def finger_gap(prop: dict, *, mode: str = "opening_sum", max_width_m: float = 0.080) -> float:
        return Direct6DoFPort.finger_gap(prop, mode=mode, max_width_m=max_width_m)


def test_runtime_from_identity_workspace_and_verify_holding():
    mw_port = _FakePort({"body": "metaworld-sawyer", "episode": "metaworld-coffee-push-v3-v0"}, finger_qpos=[0.0, 0.0])
    vlm_called = {"n": 0}

    def fake_vlm(w_rgb, p_rgb, label):
        vlm_called["n"] += 1
        return False

    rt_mw = GraspNetRuntime.from_port_identity(
        mw_port, None, None, benchmark="metaworld", vlm_hold_fn=fake_vlm
    )
    rt_mw.capture_raw = lambda cam=None: {"rgb": np.zeros((32, 32, 3), dtype=np.uint8)}
    rt_mw._has_wrist_held_points = lambda: None

    assert rt_mw.primary_camera == "corner"
    assert rt_mw.wrist_camera == "gripperPOV"
    assert rt_mw.embodiment.orientation_controllable is False
    assert rt_mw.embodiment.control_dt_s == 0.0125
    assert rt_mw.sim_spec is not None and rt_mw.sim_spec.id == "metaworld"
    assert rt_mw._in_workspace(np.array([-0.3, 0.6, 0.1])) is True
    assert rt_mw._in_workspace(np.array([0.0, 0.85, -0.02])) is True
    assert rt_mw.ws_z_range[0] <= -0.05

    ok, src = rt_mw.verify_holding(label="puck", use_vlm=True)
    assert ok is False and src == "eih_vlm" and vlm_called["n"] == 1

    lib_port = _FakePort({"body": "libero-mounted-panda", "episode": "libero-spatial-t0-i0"}, finger_qpos=[0.02, -0.02])
    rt_lib = GraspNetRuntime.from_port_identity(lib_port, None, None)
    assert rt_lib.primary_camera == "agentview"
    assert rt_lib.wrist_camera == "robot0_eye_in_hand"
    assert rt_lib._in_workspace(np.array([-0.3, 0.6, 0.1])) is False
    assert rt_lib._in_workspace(np.array([0.5, 0.1, 0.1])) is True
    ok_l, src_l = rt_lib.verify_holding(label="bowl", use_vlm=False)
    assert ok_l is True and src_l == "gap_wide"


def test_robocasa_port_spec_and_direct_base_client():
    rc_sim = get_simulator("robocasa")
    assert rc_sim.port_script == "../robocasa/robocasa_port.py"
    assert "hybrid_mobile_base_mutex_base_or_arm" in rc_sim.quirks

    # Direct6DoFPort.tcp_pose decodes tcpInBase (wxyz quaternion -> 4x4 matrix).
    port = Direct6DoFPort("http://127.0.0.1:1")
    qw = float(np.cos(np.pi / 4.0))
    qz = float(np.sin(np.pi / 4.0))
    T = port.tcp_pose({"tcpInBase": {"p": [0.4, -0.1, 0.9], "q": [qw, 0.0, 0.0, qz]}})
    assert T.shape == (4, 4)
    assert np.allclose(T[:3, 3], [0.4, -0.1, 0.9], atol=1e-6)
    assert np.allclose(T[:3, :3], np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), atol=1e-6)

    # Direct6DoFPort.odometry + move_base settle cleanly.
    state = {"x": 0.0, "y": 0.0, "yaw": 0.0, "cmds": []}

    class _MockMobilePort(Direct6DoFPort):
        def __init__(self):
            super().__init__("http://127.0.0.1:1")

        def proprioception(self) -> dict:
            return {"odometry": {"x": state["x"], "y": state["y"], "yaw": state["yaw"]}}

        def command(self, cmd: dict) -> dict:
            state["cmds"].append(cmd)
            return {"ok": True}

        def step(self, seconds: float = 0.05) -> float:
            tx, ty, tyaw = state["cmds"][-1]["base"]
            state["x"] += 0.5 * (tx - state["x"])
            state["y"] += 0.5 * (ty - state["y"])
            state["yaw"] += 0.5 * (tyaw - state["yaw"])
            return 0.05

    mp = _MockMobilePort()
    assert mp.odometry() == (0.0, 0.0, 0.0)
    assert mp.move_base(0.3, -0.2, 0.2, tol_pos=0.01, tol_yaw=0.02, max_steps=20) is True
    assert state["cmds"][0] == {"base": [0.3, -0.2, 0.2]}


def test_robocasa_port_command_mutex_and_camera_to_base():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    rc_path = Path(__file__).resolve().parents[1] / "benchmarks" / "robocasa" / "robocasa_port.py"
    spec = importlib.util.spec_from_file_location("_test_robocasa_port", rc_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Lightweight stub exercising command() mutex and kinematics() without launching RoboCasa.
    stub = mod.RoboCasaPort.__new__(mod.RoboCasaPort)
    stub.is_gr1 = False
    stub.base_goal = (1.0, 2.0, 0.5)
    stub.arm_goal = None
    stub.arm_cmd = {}
    stub.arm_ctrls = {}
    stub.real_joints = []
    stub.closed = None
    stub.d = SimpleNamespace(
        time=1.0,
        cam_xpos=np.array([[1.0, 2.0, 1.5]]),
        cam_xmat=np.array([np.eye(3).ravel()]),
    )
    stub.m = SimpleNamespace(
        camera=lambda name: SimpleNamespace(id=0),
        cam_fovy=np.array([58.0]),
    )
    stub.cameras = {"robot0_agentview_left": (256, 256)}
    stub._tcp_base_frame = lambda: (np.array([1.0, 2.0, 0.0]), np.eye(3))
    stub.virtual_joints = lambda: {"lift": 1.0, "reach": 0.4, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0}
    stub.joints = lambda: {}

    T_cmd = np.eye(4)
    T_cmd[:3, 3] = [0.45, 0.10, 0.95]
    stub.command({"tcp": T_cmd.tolist()})
    assert stub.base_goal is None
    assert stub.arm_goal is not None
    assert np.allclose(stub.arm_goal[0], [1.45, 2.10, 0.95])

    stub.command({"base": [0.2, 0.3, 0.1]})
    assert stub.base_goal == (0.2, 0.3, 0.1)
    assert stub.arm_goal is None

    kin = stub.kinematics()
    v = kin["views"]["robot0_agentview_left"]
    assert "camera_to_base" in v and abs(v["fovy"] - 58.0) < 1e-6
    T_bc = np.asarray(v["camera_to_base"])
    assert np.allclose(T_bc[:3, 3], [0.0, 0.0, 1.5])


def test_spec_driven_no_hardcodes_runtime_and_launcher(tmp_path):
    # 1. Task texts loaded from JSON DB (50 MetaWorld tasks, zero hidden goals after PR #113).
    mw_sim = get_simulator("metaworld")
    mw_texts = mw_sim.load_task_texts()
    assert len(mw_texts) == 50
    assert mw_texts["reach-v3"] == "reach the red goal sphere"
    assert mw_texts["bin-picking-v3"] == "pick up the green cube and place it in the blue bin"
    assert mw_sim.hidden_goal_tasks == ()

    # 2. Embodiment spec forwards crop, workspace, inspect margin, push radius, hold gaps, and wait_dt_s.
    mw_emb = get_embodiment("metaworld_sawyer").to_planner_spec(control_dt_s=mw_sim.control_dt_s)
    panda_emb = get_embodiment("franka_panda").to_planner_spec()
    assert mw_emb.wrist_cam_crop_bottom_frac == 0.0
    assert panda_emb.wrist_cam_crop_bottom_frac == 0.12
    assert mw_emb.inspect_margin_m == 0.04
    assert panda_emb.inspect_margin_m == 0.12
    assert mw_emb.push_max_radius_m == 0.96
    assert panda_emb.push_max_radius_m == 0.84

    # 3. Direct6DoFPort.step_dt_s syncs from sim_spec.wait_dt_s; _horizontal_axes honors table_world.
    mw_port = _FakePort({"embodiment": "metaworld-sawyer"})
    mw_port.step_dt_s = 0.01
    rt_mw = GraspNetRuntime.from_port_identity(mw_port, None, None, benchmark="metaworld")
    assert rt_mw.port.step_dt_s == mw_sim.wait_dt_s
    right_mw, away_mw = rt_mw._horizontal_axes()
    assert np.allclose(right_mw, [1.0, 0.0], atol=1e-6)
    assert np.allclose(away_mw, [0.0, 1.0], atol=1e-6)

    # Camera-projected convention still uses T_base_cam_cv for LIBERO.
    lib_port = _FakePort({"embodiment": "libero-mounted-panda"})
    rt_lib = GraspNetRuntime.from_port_identity(lib_port, None, None, benchmark="libero")
    T_cam = np.eye(4)
    T_cam[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rt_lib.T_base_cam_cv = T_cam
    right_lib, away_lib = rt_lib._horizontal_axes()
    assert np.allclose(right_lib, [0.0, 1.0], atol=1e-6)
    assert np.allclose(away_lib, [1.0, 0.0], atol=1e-6)

    # 4. Unified eval_route_a._build_port_launch drives metaworld, libero, and robocasa purely from specs.
    import sys
    from pathlib import Path

    ports_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports"
    if str(ports_dir) not in sys.path:
        sys.path.insert(0, str(ports_dir))
    import eval_route_a

    cmd_mw, env_mw = eval_route_a._build_port_launch(
        mw_sim, task="reach-v3", suite=None, variant=0, port=21001, out_dir=tmp_path,
        img_size=360, max_steps=500, renderer="tex_lit", npu_card=0, side_ld="",
        save_video=True, frame_dt=0.25, instruction=mw_texts["reach-v3"],
    )
    assert any(x.endswith("metaworld_port.py") for x in cmd_mw)
    assert "--task" in cmd_mw and "reach-v3" in cmd_mw
    assert env_mw["MW_IMG"] == "360" and env_mw["MW_CAMERAS"] == "corner,gripperPOV"
    assert env_mw["MW_LANG"] == "reach the red goal sphere"

    lib_sim = get_simulator("libero")
    cmd_lb, env_lb = eval_route_a._build_port_launch(
        lib_sim, task="0", suite="libero_spatial", variant=0, port=21002, out_dir=tmp_path,
        img_size=128, max_steps=600, renderer="tex_lit", npu_card=0, side_ld="",
        save_video=False, frame_dt=0.0, instruction="",
    )
    assert any(x.endswith("libero_port.py") for x in cmd_lb)
    assert "--suite" in cmd_lb and "--task-id" in cmd_lb and "--init" in cmd_lb
    assert env_lb["LB_IMG"] == "128" and "LIBERO_CONFIG_PATH" in env_lb

    rc_sim = get_simulator("robocasa")
    cmd_rc, env_rc = eval_route_a._build_port_launch(
        rc_sim, task="PnPCounterToCab", suite=None, variant=0, port=21003, out_dir=tmp_path,
        img_size=256, max_steps=600, renderer="tex_lit", npu_card=0, side_ld="",
        save_video=False, frame_dt=0.0, instruction="",
    )
    assert any(x.endswith("robocasa_port.py") for x in cmd_rc)
    assert "--seed" in cmd_rc and "--split" in cmd_rc and "target" in cmd_rc
    assert env_rc["RC_CAMERA_SIZE"] == "256"

    rc_emb = get_embodiment("robocasa_panda_omron").to_planner_spec()
    assert rc_emb.ws_z_range == (0.30, 1.95)
    assert rc_emb.z_ceiling_m == 1.85
    assert rc_emb.shoulder_z_m == 1.05
    assert rc_emb.extra_cameras == ("robot0_agentview_right",)
    assert rc_emb.mobile_base is True


def test_sawyer_tool_frame_pinch_mapping_and_3dof_cgn_filtering():
    sawyer = get_embodiment("metaworld_sawyer").to_planner_spec()
    panda = get_embodiment("franka_panda").to_planner_spec()

    assert sawyer.finger_z_min_m == -0.090
    assert sawyer.finger_z_max_m == 0.0
    assert sawyer.pinch_center_z_m == -0.018
    assert panda.pinch_center_z_m == 0.0

    # Sawyer MuJoCo hand frame: col0=[0,0,-1], col1=[0,1,0], col2=[1,0,0].
    # Multiplying by R_hand_to_tool yields +X=[0,1,0] (opening along +Y), +Y=[1,0,0], +Z=[0,0,-1] (down).
    R_hand = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    R_tool = _tool_rotation_from_tcp(R_hand, sawyer.R_hand_to_tool)
    assert np.allclose(R_tool[:, 0], [0.0, 1.0, 0.0], atol=1e-9)
    assert np.allclose(R_tool[:, 1], [1.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(R_tool[:, 2], [0.0, 0.0, -1.0], atol=1e-9)

    # Pinch-to-TCP lowers Sawyer world Z by 18 mm and round-trips; Panda is an exact no-op.
    T_pinch = np.eye(4, dtype=np.float64)
    T_pinch[:3, :3] = R_tool
    T_pinch[:3, 3] = [0.0, 0.65, 0.040]
    assert np.array_equal(pinch_pose_to_tcp(T_pinch, panda), T_pinch)
    assert np.array_equal(tcp_pose_to_pinch(T_pinch, panda), T_pinch)
    T_tcp = pinch_pose_to_tcp(T_pinch, sawyer)
    assert np.allclose(T_tcp[:3, 3], [0.0, 0.65, 0.022], atol=1e-9)
    assert np.allclose(tcp_pose_to_pinch(T_tcp, sawyer), T_pinch, atol=1e-9)

    # Aligned CGN grasp (+X along +Y) survives and is shifted -18 mm; 90deg-rotated CGN grasp (+X along +X) is rejected.
    R_wrong_yaw = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_wrong = np.eye(4, dtype=np.float64)
    T_wrong[:3, :3] = R_wrong_yaw
    T_wrong[:3, 3] = [0.0, 0.65, 0.040]
    c_aligned = GraspCandidate(T_base_tcp=T_pinch.copy(), score=0.75, width_m=0.035, source="cgn")
    c_wrong = GraspCandidate(T_base_tcp=T_wrong, score=0.95, width_m=0.035, source="cgn")
    plans, stats = plan_6dof_grasps(
        [c_wrong, c_aligned], None, R_ref=R_tool, R_locked=R_tool, floor_clamp_z=0.004, embodiment=sawyer
    )
    assert stats["ori_rejected"] == 1
    assert stats["pinch_center_z_m"] == -0.018
    assert len(plans) == 1
    assert np.allclose(plans[0].T_grasp[:3, :3], R_tool, atol=1e-9)
    assert abs(plans[0].T_grasp[2, 3] - 0.022) < 1e-9

    # Fixed-opening geometric projection: X-elongated (12x3cm) fits Sawyer +Y opening; Y-elongated (3x12cm) is rejected.
    xs = np.linspace(-0.06, 0.06, 12)
    ys = np.linspace(-0.015, 0.015, 6) + 0.65
    zs = np.linspace(0.0, 0.04, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    bar_x = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    g_ok = propose_geometric_grasps(bar_x, embodiment=sawyer, R_locked=R_tool)
    assert len(g_ok) > 0
    assert all(np.allclose(c.T_base_tcp[:3, :3], R_tool, atol=1e-9) for c in g_ok)

    xs_w = np.linspace(-0.015, 0.015, 6)
    ys_w = np.linspace(-0.06, 0.06, 12) + 0.65
    gx_w, gy_w, gz_w = np.meshgrid(xs_w, ys_w, zs, indexing="ij")
    bar_y = np.column_stack([gx_w.ravel(), gy_w.ravel(), gz_w.ravel()])
    assert propose_geometric_grasps(bar_y, embodiment=sawyer, R_locked=R_tool) == []

    # _refine_grasp_with_wrist applies pinch_center_z_m=-0.018 for Sawyer and 0 for Panda on a 4 cm block.
    T_cam_down = np.eye(4, dtype=np.float64)
    T_cam_down[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T_cam_down[:3, 3] = [0.0, 0.65, 0.25]
    # Depth image of a 4 cm tall patch (world z=0.040 -> camera depth=0.210) centered at (0, 0.65).
    depth_eih = np.full((64, 64), 0.25, dtype=np.float64)
    depth_eih[22:42, 22:42] = 0.21
    obj_blk = TrackedObj(
        id=1,
        label="green cube",
        score=0.95,
        center=np.array([0.0, 0.65, 0.02]),
        size=np.array([0.04, 0.04, 0.04]),
        top_z=0.04,
        bottom_z=0.0,
        pts_base=bar_x,
        mask=np.zeros((64, 64), dtype=bool),
        box_xyxy=(22, 22, 42, 42),
    )

    class _DummyEihPort:
        def tcp_pose(self, header=None):
            T_t = np.eye(4, dtype=np.float64)
            T_t[:3, :3] = R_hand
            T_t[:3, 3] = [0.0, 0.65, 0.25]
            return T_t

    def _run_eih(body_id: str, bench: str):
        rt = GraspNetRuntime.from_port_identity(_FakePort({"embodiment": body_id}), None, None, benchmark=bench)
        rt.port = _DummyEihPort()
        rt.enable_dual_view = True
        rt.wrist_camera = "gripperPOV"
        rt.capture_raw = lambda cam=None: {
            "rgb": np.zeros((64, 64, 3), dtype=np.uint8),
            "depth": depth_eih,
            "fovy": 60.0,
            "T_base_cam_cv": T_cam_down,
            "header": {},
        }
        T_ref, _, _ = rt._refine_grasp_with_wrist(T_pinch, obj_blk, False, support_z=0.0)
        return T_ref

    T_ref_sawyer = _run_eih("metaworld-sawyer", "metaworld")
    T_ref_panda = _run_eih("libero-mounted-panda", "libero")
    assert T_ref_sawyer[2, 3] < T_ref_panda[2, 3] - 0.015
    assert abs((T_ref_panda[2, 3] - T_ref_sawyer[2, 3]) - 0.018) < 1e-6


def test_primary_view_filters_gripper_mask_and_coord_grid_tags():
    from steward.ego.graspnet_runtime import render_coord_grid

    # Camera looking straight down from (0.0, 0.65, 0.60) onto tabletop (z=0.05 -> depth=0.55)
    # and a gripper sitting at (0.0, 0.65, 0.25 -> depth=0.35).
    h, w = 128, 128
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T_cam[:3, 3] = [0.0, 0.65, 0.60]

    depth = np.full((h, w), 0.55, dtype=np.float64)
    m_gripper = np.zeros((h, w), dtype=bool)
    m_gripper[56:72, 56:72] = True  # centered at (0.0, 0.65, 0.25) -> right inside tcp_T box
    depth[m_gripper] = 0.35

    m_table_obj = np.zeros((h, w), dtype=bool)
    m_table_obj[20:36, 90:106] = True  # offset tabletop object well outside gripper box
    depth[m_table_obj] = 0.52

    T_tcp = np.eye(4, dtype=np.float64)
    # Sawyer hand orientation (+X down, +Y opening, +Z side) at (0.0, 0.65, 0.25).
    T_tcp[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T_tcp[:3, 3] = [0.0, 0.65, 0.25]

    rt = GraspNetRuntime.from_port_identity(_FakePort({"embodiment": "metaworld-sawyer"}), None, None, benchmark="metaworld")
    dets = [
        ("sweeper brush", 0.95, m_gripper, {"sweeper brush": 0.95}),
        ("brown puck", 0.85, m_table_obj, {"brown puck": 0.85}),
    ]
    objs = rt._build_objs_from_dets(
        dets,
        "corner",
        depth,
        60.0,
        T_cam,
        h,
        w,
        T_tcp,
        is_wrist=False,
        currently_holding=False,
    )
    assert [o.label for o in objs] == ["brown puck"]

    # render_coord_grid keeps exact (h, w) when >= min_side (zero exterior margin) and draws [id] tag pixels.
    rgb = np.full((360, 360, 3), 120, dtype=np.uint8)
    objs[0].box_xyxy = (140, 150, 200, 210)
    objs[0].has_primary_box = True
    grid = render_coord_grid(rgb, objs, min_side=384)
    assert grid.shape == (384, 384, 3)
    grid_native = render_coord_grid(rgb, objs, min_side=0)
    assert grid_native.shape == (360, 360, 3)
    # The colored [0] tag pill sits right above box (140, 150), distinct from uniform gray 120.
    assert np.any(grid_native[138:150, 140:160] != 120)


def test_build_spatial_frame_note_includes_all_views_and_mobile_base_heading():
    from types import SimpleNamespace
    import eval_route_a

    rc_sim = get_simulator("robocasa")
    T_left = np.eye(4, dtype=np.float64)
    T_left[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T_right = np.eye(4, dtype=np.float64)
    T_right[:3, :3] = np.array([[0.15, 0.0, 0.99], [-0.99, 0.0, 0.15], [0.0, -1.0, 0.0]], dtype=np.float64)

    mock_rt = SimpleNamespace(
        primary_camera="robot0_agentview_left",
        T_base_cam_cv=T_left,
        _last_extra_caps={"robot0_agentview_right": {"T_base_cam_cv": T_right}},
        last_wrist_som_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        embodiment=SimpleNamespace(mobile_base=True),
    )
    note = eval_route_a._build_spatial_frame_note(rc_sim, mock_rt)
    assert "pos=[x,y,z]" in note
    assert "robot0_agentview_left" in note
    assert "robot0_agentview_right" in note
    assert "wrist_view_som" in note
    assert "dyaw_deg" in note




