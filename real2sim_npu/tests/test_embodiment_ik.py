#!/usr/bin/env python3
"""Adversarial & integration tests for all 6 robot archetypes in control/embodiment_ik/ + v6 harness."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import _gl_bootstrap  # noqa: E402, F401

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from real2sim.control.embodiment_ik import (
    EmbodimentFamily,
    G1HumanoidController,
    FrankaPandaController,
    SixDofArmController,
    DualArmTabletopController,
    check_main_cam_occlusion,
    detect_embodiment,
    load_embodiment_controller,
    rot_error_vec,
)
from real2sim.control.embodiment_ik.base import dls_nullspace_step, tcp_kinematics
from real2sim.control.astra_gt_teacher_v6 import (
    _extract_occlusion_target_points,
    _safe_prepare_workdir_v6,
    FROZEN_V2_ROOT,
    PKG_ROOT,
)

_FIXTURE_ENV = os.environ.get("REAL2SIM_BENCH_FIXTURE_ROOT", "")
FIXTURE_ROOT = Path(_FIXTURE_ENV) if _FIXTURE_ENV else None

SCENES = {
    "G1_DEX3": ("K02_p03_v2/frozen_scene/scene.xml", EmbodimentFamily.G1_DEX3, G1HumanoidController),
    "G1_DEX1": ("L04_dex1/frozen_scene/scene.xml", EmbodimentFamily.G1_DEX1, G1HumanoidController),
    "FRANKA": ("mustard_cal2/frozen_scene/scene.xml", EmbodimentFamily.FRANKA_PANDA, FrankaPandaController),
    "PIPER": ("piper_pink/frozen_scene/scene.xml", EmbodimentFamily.PIPER_6DOF, SixDofArmController),
    "SO101": ("U11_unseen/frozen_scene/scene.xml", EmbodimentFamily.SO101_5DOF, SixDofArmController),
    "DUAL_ARM": ("U08_unseen/frozen_scene/scene.xml", EmbodimentFamily.DUAL_ARM_ALOHA, DualArmTabletopController),
}


class TestEmbodimentIK(unittest.TestCase):
    def test_so3_rot_error_at_180_deg(self) -> None:
        R0 = np.eye(3)
        R180 = np.diag([-1.0, -1.0, 1.0])
        err = rot_error_vec(R0, R180)
        self.assertAlmostEqual(float(np.linalg.norm(err)), np.pi, places=4)
        self.assertAlmostEqual(abs(float(err[2])), np.pi, places=4)
        # Near-pi (179.9 deg around normalized axis [1, 2, -1]) must achieve < 1e-10 precision!
        axis = np.array([1.0, 2.0, -1.0], dtype=np.float64)
        axis /= float(np.linalg.norm(axis))
        ang = np.pi - 1e-3
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        R_near = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
        err_near = rot_error_vec(R0, R_near)
        self.assertLess(float(np.linalg.norm(err_near - axis * ang)), 1e-10)

    def test_zero_error_nullspace_orthogonality(self) -> None:
        # Full-rank 3x7 Jacobian with zero task error: nullspace pull must NOT move primary task!
        rng = np.random.default_rng(7)
        J = rng.normal(size=(3, 7))
        q = np.zeros(7)
        q_comf = np.ones(7) * 0.5
        q_new = dls_nullspace_step(J, np.zeros(3), q, q_comf, -np.ones(7) * 2.0, np.ones(7) * 2.0, null_gain=0.2)
        dq = q_new - q
        self.assertGreater(float(np.linalg.norm(dq)), 1e-3)
        self.assertLess(float(np.linalg.norm(J @ dq)), 1e-10)
        # Ill-conditioned 2x2 Jacobian with nonzero small singular value 5e-7 must stay orthogonal!
        J_ill = np.diag([1.0, 5e-7])
        q_ill = dls_nullspace_step(J_ill, np.zeros(2), np.zeros(2), np.array([0.5, 0.5]), -np.ones(2), np.ones(2), null_gain=0.2)
        self.assertLess(float(np.linalg.norm(J_ill @ q_ill)), 1e-12)

    def test_protected_root_deletion_guard(self) -> None:
        import shutil
        dummy_scene = Path(tempfile.gettempdir()) / "real2sim_dummy_scene_dir"
        with self.assertRaises(ValueError):
            _safe_prepare_workdir_v6(FROZEN_V2_ROOT.parent, FROZEN_V2_ROOT.name, dummy_scene)
        with self.assertRaises(ValueError):
            _safe_prepare_workdir_v6(PKG_ROOT.parent, PKG_ROOT.name, dummy_scene)
        with self.assertRaises(ValueError):
            _safe_prepare_workdir_v6(SRC_DIR.parent, SRC_DIR.name, dummy_scene)
        # Normal tempdir workdir MUST be allowed!
        tmp_base = Path(tempfile.mkdtemp(prefix="v6_guard_ok_"))
        try:
            wd = _safe_prepare_workdir_v6(tmp_base, "smoke_ok", dummy_scene)
            self.assertTrue(wd.is_dir())
        finally:
            shutil.rmtree(tmp_base, ignore_errors=True)

    def test_synthetic_six_dof_ik_and_occlusion(self) -> None:
        """Self-contained CI test requiring ZERO external scene fixtures."""
        xml = """
        <mujoco>
          <compiler angle="radian"/>
          <option timestep="0.002"/>
          <worldbody>
            <camera name="main_cam" pos="0.8 0.0 0.6" xyaxes="0 1 0 -0.5 0 0.866"/>
            <body name="arm_base" pos="0 0 0">
              <geom type="cylinder" size="0.04 0.04" mass="1.0"/>
              <body name="link1" pos="0 0 0.08">
                <joint name="j1" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.025" mass="0.4"/>
                <body name="link2" pos="0 0 0.12">
                  <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                  <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.022" mass="0.4"/>
                  <body name="link3" pos="0.25 0 0">
                    <joint name="j3" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                    <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.02" mass="0.3"/>
                    <body name="link4" pos="0.22 0 0">
                      <joint name="j4" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
                      <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.018" mass="0.2"/>
                      <body name="link5" pos="0.06 0 0">
                        <joint name="j5" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                        <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.016" mass="0.15"/>
                        <body name="gripper" pos="0.05 0 0">
                          <joint name="j6" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
                          <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                          <site name="tcp_site" pos="0.04 0 0" size="0.005"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
            <body name="target_cube" pos="0.32 0.08 0.18">
              <freejoint/>
              <geom type="box" size="0.02 0.02 0.02" mass="0.05"/>
            </body>
          </worldbody>
          <actuator>
            <position name="a1" joint="j1" kp="80" kv="8"/>
            <position name="a2" joint="j2" kp="80" kv="8"/>
            <position name="a3" joint="j3" kp="80" kv="8"/>
            <position name="a4" joint="j4" kp="50" kv="5"/>
            <position name="a5" joint="j5" kp="50" kv="5"/>
            <position name="a6" joint="j6" kp="30" kv="3"/>
          </actuator>
        </mujoco>
        """
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        spec = detect_embodiment(m)
        ctrl = load_embodiment_controller(m, d)
        self.assertIsInstance(ctrl, SixDofArmController)
        tgt = ctrl.tcp_pos() + np.array([-0.05, 0.05, -0.05])
        res = ctrl.solve_ik(tgt, approach_axis=None)
        self.assertTrue(res.converged, f"Synthetic 6-DOF IK failed: {res}")
        self.assertLess(res.pos_err_m, 0.003)
        occ = check_main_cam_occlusion(m, d, spec.robot_body_ids, [np.array([0.32, 0.08, 0.18])])
        self.assertFalse(occ["blocked_by_robot"])
        pts = _extract_occlusion_target_points({"source_xyz": [0.32, 0.08, 0.18], "destination_xyz": [0.35, -0.05, 0.18]}, m, d, spec.robot_body_ids)
        self.assertEqual(len(pts), 2)

    def test_replay_duration_unrounded_and_no_main_cam_fails_closed(self) -> None:
        from real2sim.control.astra_gt_teacher_v6 import _check_replay_occlusion_and_duration
        xml_no_cam = """
        <mujoco><option timestep="0.0004"/><worldbody>
          <body name="box" pos="0 0 0.1"><freejoint/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body>
        </worldbody></mujoco>
        """
        with tempfile.TemporaryDirectory(prefix="v6_dur_occ_") as td:
            tdp = Path(td)
            xp = tdp / "s.xml"
            xp.write_text(xml_no_cam, encoding="utf-8")
            np.savez(tdp / "c.npz", ctrl=np.zeros((1, 0), dtype=np.float64), dt=0.0004)
            dur, occ = _check_replay_occlusion_and_duration(xp, tdp / "c.npz", None, set(), {"source_xyz": [0, 0, 0.1]})
            self.assertAlmostEqual(dur, 0.0004, places=7)
            self.assertGreater(dur, 0.0001)
            self.assertFalse(occ["checked"])
            self.assertEqual(occ["checked_points"], 0)

    def test_successive_bound_crossing_accumulates_clamps(self) -> None:
        # Both joints must hit their upper bound 1.0 without discarding joint 0's clamp!
        J = np.array([[1.0, 1.0]], dtype=np.float64)
        q = np.array([0.9, 0.4], dtype=np.float64)
        q_new = dls_nullspace_step(
            J, np.array([1.2]), q, np.zeros(2),
            np.array([-1.0, -1.0]), np.array([1.0, 1.0]),
            damping=0.015, null_gain=0.0, max_step=1.0,
        )
        self.assertAlmostEqual(float(q_new[0]), 1.0, places=5)
        self.assertAlmostEqual(float(q_new[1]), 1.0, places=5)

    def test_occlusion_target_extraction_supports_source_destination_schema(self) -> None:
        import json
        req = os.environ.get("REAL2SIM_REQUIRE_BENCH_FIXTURES", "").strip().lower() in ("1", "true", "yes")
        if FIXTURE_ROOT is None:
            msg = "Set REAL2SIM_BENCH_FIXTURE_ROOT to run real-scene fixture checks"
            if req:
                self.fail(msg)
            self.skipTest(msg)
        p_vis = FIXTURE_ROOT / "U08_unseen/inputs/vision_spec.json"
        p_xml = FIXTURE_ROOT / "U08_unseen/frozen_scene/scene.xml"
        if not (p_vis.is_file() and p_xml.is_file()):
            msg = f"Optional fixture missing under {FIXTURE_ROOT}"
            if req:
                self.fail(msg)
            self.skipTest(msg)
        m = mj.MjModel.from_xml_path(str(p_xml))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        vis = json.loads(p_vis.read_text(encoding="utf-8"))
        pts = _extract_occlusion_target_points(vis, m, d, set())
        self.assertGreaterEqual(len(pts), 2)

    def test_all_six_archetypes_fk_verified(self) -> None:
        req = os.environ.get("REAL2SIM_REQUIRE_BENCH_FIXTURES", "").strip().lower() in ("1", "true", "yes")
        if FIXTURE_ROOT is None:
            msg = "Set REAL2SIM_BENCH_FIXTURE_ROOT to run 6-archetype benchmark integration tests"
            if req:
                self.fail(msg)
            self.skipTest(msg)
        for label, (rel_xml, exp_fam, exp_cls) in SCENES.items():
            p = FIXTURE_ROOT / rel_xml
            self.assertTrue(p.is_file(), f"Missing fixture {p}")
            m = mj.MjModel.from_xml_path(str(p))
            d = mj.MjData(m)
            spec = detect_embodiment(m)
            self.assertEqual(spec.family, exp_fam, f"{label}: got {spec.family}")

            ctrl = load_embodiment_controller(m, d)
            self.assertIsInstance(ctrl, exp_cls, f"{label}: got {type(ctrl)}")

            if isinstance(ctrl, G1HumanoidController):
                z0 = float(d.xpos[ctrl.pelvis_bid][2])
                fwd = ctrl.torso_forward()
                for side in ("left", "right"):
                    sh = d.xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"{side}_shoulder_pitch_link")]
                    tgt = sh + 0.35 * fwd + np.array([0.0, 0.0, -0.20])
                    res = ctrl.solve_arm_ik(side, tgt, approach_axis=(fwd + np.array([0.0, 0.0, -0.35])))
                    self.assertTrue(res.converged, f"{label} {side} IK failed: {res}")
                    self.assertLess(res.pos_err_m, 0.004)
                    self.assertLess(res.ori_err_rad, 0.12)
                    # Independent FK recomputation check!
                    dk = mj.MjData(m); dk.qpos[:] = d.qpos
                    ch = ctrl.chains[side]
                    for idx, qa in enumerate(ch.qpos_adrs): dk.qpos[qa] = res.q_sol[idx]
                    mj.mj_kinematics(m, dk)
                    p_fk, _ = tcp_kinematics(m, dk, ch)
                    self.assertAlmostEqual(float(np.linalg.norm(p_fk - tgt)), res.pos_err_m, places=6)
                    self.assertLessEqual(float(res.q_sol[3]), 1.45 + 1e-6)
                sh_r = d.xpos[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")]
                res_r = ctrl.solve_arm_ik("right", sh_r + 0.35 * fwd + np.array([0.0, 0.0, -0.20]))
                u = ctrl.make_standing_ctrl(right_q=res_r.q_sol, right_grip=0.5)
                # Waist-enabled 10-DOF vector passed into arm-only arg MUST raise ValueError (never silently misroute!)
                res_rw = ctrl.solve_arm_ik("right", sh_r + 0.35 * fwd + np.array([0.0, 0.0, -0.20]), use_waist=True)
                self.assertEqual(len(res_rw.q_sol), 10)
                with self.assertRaises(ValueError):
                    ctrl.make_standing_ctrl(right_q=res_rw.q_sol)
                wq, aq = ctrl.split_waist_arm_q(res_rw.q_sol, "right")
                u_w = ctrl.make_standing_ctrl(waist_q=wq, right_q=aq, right_grip=0.5)
                self.assertEqual(len(u_w), m.nu)
                ctrl.move_to_ctrl(u, duration_s=0.4)
                z1 = float(d.xpos[ctrl.pelvis_bid][2])
                self.assertLess(abs(z1 - z0), 0.025)
                self.assertTrue(np.all(np.isfinite(d.qpos)))
                occ = check_main_cam_occlusion(m, d, spec.robot_body_ids, [ctrl.tcp_pos("right")])
                self.assertIn("blocked_by_robot", occ)
            elif isinstance(ctrl, DualArmTabletopController):
                for side in ("left", "right"):
                    ch = ctrl.chains[side]
                    # Declared site TCP exact parity check (0.0mm diff!)
                    sid_site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, f"arm_{side}/gripper")
                    self.assertEqual(ch.tcp_site_id, sid_site)
                    self.assertLess(float(np.linalg.norm(ctrl.tcp_pos(side) - d.site_xpos[sid_site])), 1e-9)
                    tgt = ctrl.tcp_pos(side) + np.array([0.0, 0.0, -0.03])
                    res = ctrl.solve_arm_ik(side, tgt, approach_axis=None)
                    self.assertTrue(res.converged, f"{label} {side} IK failed: {res}")
                    dk = mj.MjData(m); dk.qpos[:] = d.qpos
                    for idx, qa in enumerate(ch.qpos_adrs): dk.qpos[qa] = res.q_sol[idx]
                    mj.mj_kinematics(m, dk)
                    self.assertAlmostEqual(float(np.linalg.norm(dk.site_xpos[sid_site] - tgt)), res.pos_err_m, places=6)
                u = ctrl.make_ctrl(left_grip=0.5, right_grip=0.5)
                ctrl.move_to_ctrl(u, duration_s=0.2)
                self.assertTrue(np.all(np.isfinite(d.qpos)))
            elif isinstance(ctrl, FrankaPandaController):
                # Verify Franka tendon gripper uses exact [0, 255] units!
                self.assertAlmostEqual(float(ctrl.chain.gripper_open_ctrl[0]), 255.0, places=3)
                self.assertAlmostEqual(float(ctrl.chain.gripper_close_ctrl[0]), 0.0, places=3)
                tgt = ctrl.tcp_pos() + np.array([0.03, 0.02, -0.03])
                res = ctrl.solve_ik(tgt, approach_axis=(0.0, 0.0, -1.0))
                self.assertTrue(res.converged, f"FRANKA IK failed: {res}")
                self.assertLess(res.pos_err_m, 0.004)
                self.assertLess(res.ori_err_rad, 0.08)
                dk = mj.MjData(m); dk.qpos[:] = d.qpos
                for idx, qa in enumerate(ctrl.chain.qpos_adrs): dk.qpos[qa] = res.q_sol[idx]
                mj.mj_kinematics(m, dk)
                p_fk, _ = tcp_kinematics(m, dk, ctrl.chain)
                self.assertAlmostEqual(float(np.linalg.norm(p_fk - tgt)), res.pos_err_m, places=6)
                ctrl.move_to(res.q_sol, duration_s=0.2, gripper_open_frac=0.5)
                self.assertTrue(np.all(np.isfinite(d.qpos)))
            else:
                if spec.family == EmbodimentFamily.SO101_5DOF:
                    sid_site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "arm_gripperframe")
                    self.assertEqual(ctrl.chain.tcp_site_id, sid_site)
                    self.assertLess(float(np.linalg.norm(ctrl.tcp_pos() - d.site_xpos[sid_site])), 1e-9)
                    # Test locked wrist_roll_rad produces exact verified FK residual!
                    tgt = ctrl.tcp_pos() + np.array([0.02, 0.01, -0.02])
                    res = ctrl.solve_ik(tgt, approach_axis=None, wrist_roll_rad=0.25)
                    self.assertTrue(res.converged, f"SO101 locked-roll IK failed: {res}")
                    self.assertAlmostEqual(float(res.q_sol[-1]), 0.25, places=6)
                    dk = mj.MjData(m); dk.qpos[:] = d.qpos
                    for idx, qa in enumerate(ctrl.chain.qpos_adrs): dk.qpos[qa] = res.q_sol[idx]
                    mj.mj_kinematics(m, dk)
                    self.assertAlmostEqual(float(np.linalg.norm(dk.site_xpos[sid_site] - tgt)), res.pos_err_m, places=6)
                else:
                    tgt = ctrl.tcp_pos() + np.array([0.03, 0.02, -0.03])
                    res = ctrl.solve_ik(tgt, approach_axis=(0.0, 0.0, -1.0))
                    self.assertTrue(res.converged, f"{label} IK failed: {res}")
                    self.assertLess(res.pos_err_m, 0.004)
                    self.assertLess(res.ori_err_rad, 0.12)
                ctrl.move_to(res.q_sol, duration_s=0.2, gripper_open_frac=0.5)
                self.assertTrue(np.all(np.isfinite(d.qpos)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
