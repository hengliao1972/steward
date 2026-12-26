"""Unit tests for the two-layer Embodiment & Simulator Spec DB and cross-gripper CGN mapping."""
from __future__ import annotations

import numpy as np

from steward.ego.graspnet_planner import (
    GraspCandidate,
    adapt_cgn_candidates_for_embodiment,
    check_gripper_collision,
    flange_to_pinch_pose,
    pinch_to_flange_pose,
    plan_6dof_grasps,
    propose_geometric_grasps,
)
from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime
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
        "franka_panda",
        "franka_robotiq_2f85",
        "metaworld_sawyer",
        "robocasa_panda_omron",
        "robotwin_aloha_agilex",
        "simplerenv_google_robot",
        "simplerenv_widowx",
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

    b_rt = resolve_from_identity({"body": "robotwin-aloha-agilex"}, benchmark_hint="robotwin")
    assert b_rt.embodiment.id == "robotwin_aloha_agilex"
    assert b_rt.embodiment.bimanual is True
    assert abs(b_rt.embodiment.gripper.flange_to_pinch_m - 0.0846) < 1e-6
    assert b_rt.simulator is not None and b_rt.simulator.id == "robotwin"
    assert abs(b_rt.simulator.control_dt_s - 0.004) < 1e-6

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

    assert mw.is_goal_observable("coffee-push-v3") is True
    assert mw.is_goal_observable("pick-place-wall-v3") is False
    assert mw.is_goal_observable("reach-v3") is False
    assert len(mw.hidden_goal_tasks) == 8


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
    palm_wall = rng.uniform([-0.04, -0.02, 0.06], [0.04, 0.02, 0.10], size=(20, 3))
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

    # Round-trip pinch <-> flange for RoboTwin (84.6mm shift + R_hand_to_tool) and Sawyer.
    for eid in ("robotwin_aloha_agilex", "metaworld_sawyer", "franka_panda"):
        spec = get_embodiment(eid).to_planner_spec()
        T_pinch = np.eye(4)
        T_pinch[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_pinch[:3, 3] = [0.25, -0.10, 0.12]
        T_flange = pinch_to_flange_pose(T_pinch, spec)
        T_back = flange_to_pinch_pose(T_flange, spec)
        assert np.allclose(T_back, T_pinch, atol=1e-9)
        if eid == "robotwin_aloha_agilex":
            assert abs(np.linalg.norm(T_pinch[:3, 3] - T_flange[:3, 3]) - 0.0846) < 1e-6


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
