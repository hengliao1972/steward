"""Unit tests for the two-layer Embodiment & Simulator Spec DB and GraspNetRuntime wiring."""
from __future__ import annotations

import numpy as np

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
        "franka_panda",
        "metaworld_sawyer",
        "robocasa_panda_omron",
        "robotwin_aloha_agilex",
    }
    assert set(sims) == {
        "calvin",
        "libero",
        "libero_plus",
        "libero_pro",
        "maniskill3",
        "metaworld",
        "robocasa",
        "robotwin",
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
    assert b_rt.simulator is not None and b_rt.simulator.id == "robotwin"


def test_finger_gap_opening_and_closing_modes():
    panda = get_embodiment("franka_panda")
    sawyer = get_embodiment("metaworld_sawyer")

    assert abs(panda.gripper.compute_gap_m([0.04, -0.04]) - 0.08) < 1e-6
    assert abs(sawyer.gripper.compute_gap_m([0.0, 0.0]) - 0.072) < 1e-6
    assert abs(sawyer.gripper.compute_gap_m([0.04, -0.03]) - 0.002) < 1e-6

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
    mw = get_simulator("metaworld")

    assert np.allclose(lib.semantic_frame.right_vec, [0.0, 1.0, 0.0])
    assert np.allclose(rc.semantic_frame.right_vec, [0.0, -1.0, 0.0])

    # Camera looking along -X with +x_cv = +Y (canonical LIBERO front view)
    T_canon = np.eye(4)
    T_canon[:3, :3] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    proj = lib.semantic_frame.project_to_camera(T_canon)
    assert proj["descriptions"]["right"] == "image-RIGHT"
    assert lib.semantic_frame.camera_prompt_note(T_canon, always_include=True) != ""

    # Rotated camera (90 deg yaw) should trigger non-canonical warning
    T_rot = np.eye(4)
    T_rot[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    note = lib.semantic_frame.camera_prompt_note(T_rot, camera_name="agentview")
    assert "ROTATED" in note

    assert mw.is_goal_observable("coffee-push-v3") is True
    assert mw.is_goal_observable("pick-place-wall-v3") is False
    assert mw.is_goal_observable("reach-v3") is False
    assert len(mw.hidden_goal_tasks) == 8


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

    # Left half of Sawyer table (x=-0.3, y=0.6) MUST be inside Sawyer workspace, outside Panda workspace.
    assert rt_mw._in_workspace(np.array([-0.3, 0.6, 0.1])) is True

    # Because width_grasp_check_reliable=False, even wide gap MUST NOT fast-pass as gap_wide.
    ok, src = rt_mw.verify_holding(label="puck", use_vlm=True)
    assert ok is False
    assert src == "eih_vlm"
    assert vlm_called["n"] == 1

    # Panda rejects x=-0.3 and uses LIBERO defaults.
    lib_port = _FakePort({"body": "libero-mounted-panda", "episode": "libero-spatial-t0-i0"}, finger_qpos=[0.02, -0.02])
    rt_lib = GraspNetRuntime.from_port_identity(lib_port, None, None)
    assert rt_lib.primary_camera == "agentview"
    assert rt_lib.wrist_camera == "robot0_eye_in_hand"
    assert rt_lib._in_workspace(np.array([-0.3, 0.6, 0.1])) is False
    assert rt_lib._in_workspace(np.array([0.5, 0.1, 0.1])) is True
    ok_l, src_l = rt_lib.verify_holding(label="bowl", use_vlm=False)
    assert ok_l is True and src_l == "gap_wide"
