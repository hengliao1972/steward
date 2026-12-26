#!/usr/bin/env python3
"""Comprehensive unit & pure-contact physics tests for wheeled mobile-base robots and MobileBaseController.

Verifies BOTH:
  - AgileX Cobot Magic (EmbodimentFamily.MOBILE_DUAL_ARM: TRACER 2.0 + lift + dual 6-DoF Piper + jaws)
  - Mobile Panda (EmbodimentFamily.MOBILE_SINGLE_ARM: Omron + lift + 7-DoF Franka Panda + jaws)

Covers MuJoCo 4.1.0 compilation, zero gravcomp, unobstructed robot cameras, exact kinematic FK,
zero-drift 3s settle from ``home``, native actuator wheeled-base driving + lift, IK at driven
base pose with independent FK verification, and full pure-contact drive + pick + lift + carry +
place + release + retreat passing ``isolated_verify.py`` (``strict_rsi_gate_pass == True``).
"""
from __future__ import annotations

import json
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
    MobileBaseController,
    detect_embodiment,
    load_embodiment_controller,
)
from real2sim.control.embodiment_ik.base import tcp_kinematics
from real2sim.eval.isolated_verify import discover_free_bodies, run_verify
from real2sim.scene.mobile_robot_assets import (
    COBOT_ARM_MOUNT_OFFSET,
    COBOT_LIFT_ORIGIN_XY,
    COBOT_TCP_OFFSET,
    COBOT_TORSO_ORIGIN_Z,
    build_cobot_magic_robot_xml,
    build_cobot_magic_standalone_scene,
    build_mobile_panda_robot_xml,
    build_mobile_panda_standalone_scene,
)


def _rotmat_from_wxyz(q: tuple[float, float, float, float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    arr = arr / np.linalg.norm(arr)
    w, x, y, z = arr
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _se3(p: tuple[float, float, float], q: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    T[:3, :3] = _rotmat_from_wxyz(q)
    return T


def _rotz(rad: float) -> np.ndarray:
    c, s = float(np.cos(rad)), float(np.sin(rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    return T


class TestMobileBaseRobotsAndIK(unittest.TestCase):
    def test_cobot_magic_compile_cameras_detection_and_fk_parity(self) -> None:
        robot_xml = build_cobot_magic_robot_xml()
        m_rob = mj.MjModel.from_xml_string(robot_xml)
        self.assertEqual(int(np.count_nonzero(m_rob.body_gravcomp)), 0)
        # Robot root must NOT use freejoint -> zero free bodies in robot-only model
        self.assertEqual(discover_free_bodies(m_rob), [])

        scene_xml = build_cobot_magic_standalone_scene()
        m = mj.MjModel.from_xml_string(scene_xml)
        d = mj.MjData(m)
        spec = detect_embodiment(m)
        self.assertEqual(spec.family, EmbodimentFamily.MOBILE_DUAL_ARM)
        ctrl = load_embodiment_controller(m, d)
        self.assertIsInstance(ctrl, MobileBaseController)
        assert isinstance(ctrl, MobileBaseController)
        self.assertTrue(ctrl.is_dual_arm)
        self.assertEqual(set(ctrl.chains.keys()), {"left", "right"})
        self.assertIsNotNone(ctrl.lift_aid)

        # Verify required sites and unobstructed cameras
        for sname in ("left_grip_site", "right_grip_site"):
            self.assertGreaterEqual(mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, sname), 0)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        for cname in ("head_cam", "wrist_cam_left", "wrist_cam_right", "main_cam", "side_cam"):
            cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cname)
            self.assertGreaterEqual(cid, 0, f"Missing camera {cname}")
            gid = np.array([-1], dtype=np.int32)
            dist = mj.mj_ray(m, d, d.cam_xpos[cid], -d.cam_xmat[cid].reshape(3, 3)[:, 2], geomgroup, 1, -1, gid)
            self.assertTrue(dist < 0.0 or dist > 0.05, f"Camera {cname} self-occluded at {dist:.4f}m")

        # Verify ctrl validation errors on dual-arm robot
        with self.assertRaises(ValueError):
            ctrl.make_ctrl(arm_q=np.zeros(6))
        with self.assertRaises(ValueError):
            ctrl.make_ctrl(left_q=np.zeros(5))

        # Independent kinematic FK check at arbitrary base + lift + arm pose
        bx, by, byaw, lift = 0.25, -0.18, 0.32, 0.14
        q_arm = [0.2, 1.3, -1.1, -0.4, 0.5, -0.6]
        d.qpos[ctrl.base_x_qadr] = bx
        d.qpos[ctrl.base_y_qadr] = by
        d.qpos[ctrl.base_yaw_qadr] = byaw
        assert ctrl.lift_qadr is not None
        d.qpos[ctrl.lift_qadr] = lift
        for side in ("left", "right"):
            for idx, qa in enumerate(ctrl.chains[side].qpos_adrs):
                d.qpos[qa] = q_arm[idx]
        mj.mj_forward(m, d)

        piper_ref = [
            ((0.0, 0.0, 0.123), (0.7071055174, 0.0, 0.0, -0.7071080804)),
            ((0.0, 0.0, 0.0), (0.5086483955, 0.4911975563, -0.5086519718, -0.4911975563)),
            ((0.28358, 0.028726, 0.0), (0.9994548559, 0.0, 0.0, 0.0330157019)),
            ((-0.24221, 0.068514, 0.0), (0.5447667241, -0.5447686911, -0.4508091807, 0.4508075416)),
            ((0.0, 0.0, 0.0), (0.7071055174, 0.7071080804, 0.0, 0.0)),
            ((0.0, 0.091, 0.0014165), (0.4999982119, -0.5, -0.5, -0.5000018477)),
        ]
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            T = _se3((bx, by, 0.0)) @ _rotz(byaw)
            T = T @ _se3((COBOT_LIFT_ORIGIN_XY[0], 0.0, COBOT_TORSO_ORIGIN_Z + lift))
            T = T @ _se3((COBOT_ARM_MOUNT_OFFSET[0], sgn * COBOT_ARM_MOUNT_OFFSET[1], COBOT_ARM_MOUNT_OFFSET[2]))
            for (p_link, q_link), qv in zip(piper_ref, q_arm):
                T = T @ _se3(p_link, q_link) @ _rotz(qv)
            p_ref = (T @ np.array([*COBOT_TCP_OFFSET, 1.0]))[:3]
            p_mj = ctrl.tcp_pos(side)
            self.assertLess(float(np.linalg.norm(p_mj - p_ref)), 1e-4)

    def test_mobile_panda_compile_cameras_detection_and_fk_parity(self) -> None:
        robot_xml = build_mobile_panda_robot_xml()
        m_rob = mj.MjModel.from_xml_string(robot_xml)
        self.assertEqual(int(np.count_nonzero(m_rob.body_gravcomp)), 0)
        self.assertEqual(discover_free_bodies(m_rob), [])

        scene_xml = build_mobile_panda_standalone_scene()
        m = mj.MjModel.from_xml_string(scene_xml)
        d = mj.MjData(m)
        spec = detect_embodiment(m)
        self.assertEqual(spec.family, EmbodimentFamily.MOBILE_SINGLE_ARM)
        ctrl = load_embodiment_controller(m, d)
        self.assertIsInstance(ctrl, MobileBaseController)
        assert isinstance(ctrl, MobileBaseController)
        self.assertFalse(ctrl.is_dual_arm)
        self.assertEqual(set(ctrl.chains.keys()), {"arm"})
        self.assertEqual(len(ctrl.chains["arm"].act_ids), 7)
        self.assertIsNotNone(ctrl.lift_aid)

        self.assertGreaterEqual(mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site"), 0)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        for cname in ("robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right", "main_cam", "side_cam"):
            cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cname)
            self.assertGreaterEqual(cid, 0, f"Missing camera {cname}")
            gid = np.array([-1], dtype=np.int32)
            dist = mj.mj_ray(m, d, d.cam_xpos[cid], -d.cam_xmat[cid].reshape(3, 3)[:, 2], geomgroup, 1, -1, gid)
            self.assertTrue(dist < 0.0 or dist > 0.05, f"Camera {cname} self-occluded at {dist:.4f}m")

        with self.assertRaises(ValueError):
            ctrl.make_ctrl(left_q=np.zeros(7))

        # Verify exact robocasa-panda-omron kinematic FK at arbitrary base + lift + 7-DoF arm pose
        bx, by, byaw, lift = 0.35, -0.15, 0.25, 0.18
        q_arm = [0.25, -0.40, 0.15, -2.10, -0.30, 2.20, 0.65]
        d.qpos[ctrl.base_x_qadr] = bx
        d.qpos[ctrl.base_y_qadr] = by
        d.qpos[ctrl.base_yaw_qadr] = byaw
        assert ctrl.lift_qadr is not None
        d.qpos[ctrl.lift_qadr] = lift
        for idx, qa in enumerate(ctrl.chains["arm"].qpos_adrs):
            d.qpos[qa] = q_arm[idx]
        mj.mj_forward(m, d)

        sq2 = float(np.sqrt(0.5))
        T = _se3((bx, by, 0.0)) @ _rotz(byaw) @ _se3((0.21, 0.0, 0.70 + lift))
        panda_ref = [
            ((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0)),
            ((0.0, 0.0, 0.0), (sq2, -sq2, 0.0, 0.0)),
            ((0.0, -0.316, 0.0), (sq2, sq2, 0.0, 0.0)),
            ((0.0825, 0.0, 0.0), (sq2, sq2, 0.0, 0.0)),
            ((-0.0825, 0.384, 0.0), (sq2, -sq2, 0.0, 0.0)),
            ((0.0, 0.0, 0.0), (sq2, sq2, 0.0, 0.0)),
            ((0.088, 0.0, 0.0), (sq2, sq2, 0.0, 0.0)),
        ]
        for (p_link, q_link), qv in zip(panda_ref, q_arm):
            T = T @ _se3(p_link, q_link) @ _rotz(qv)
        T = T @ _se3((0.0, 0.0, 0.1065), (0.92379, 0.0, 0.0, -0.38291))
        T = T @ _se3((0.0, 0.0, 0.0), (sq2, 0.0, 0.0, -sq2))
        T = T @ _se3((0.0, 0.0, 0.097))
        p_mj, R_mj = ctrl.tcp_pose("arm")
        self.assertLess(float(np.linalg.norm(p_mj - T[:3, 3])), 1e-4)
        self.assertLess(float(np.linalg.norm(R_mj - T[:3, :3])), 1e-4)

    def test_zero_drift_3s_settle_both_mobile_robots(self) -> None:
        for label, xml in (
            ("cobot_magic", build_cobot_magic_standalone_scene()),
            ("mobile_panda", build_mobile_panda_standalone_scene()),
        ):
            m = mj.MjModel.from_xml_string(xml)
            d = mj.MjData(m)
            ctrl = load_embodiment_controller(m, d)
            assert isinstance(ctrl, MobileBaseController)

            cube_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "target_cube")
            cube_p0 = d.xpos[cube_bid].copy()
            base_0 = ctrl.base_state()
            u_home = d.ctrl.copy()
            max_pen_m = 0.0
            n_steps = int(round(3.0 / float(m.opt.timestep)))
            for _ in range(n_steps):
                d.ctrl[:] = u_home
                mj.mj_step(m, d)
                self.assertTrue(np.all(np.isfinite(d.qpos)))
                for ci in range(int(d.ncon)):
                    dist = float(d.contact[ci].dist)
                    if dist < -max_pen_m:
                        max_pen_m = -dist

            cube_drift_mm = float(np.linalg.norm(d.xpos[cube_bid] - cube_p0) * 1000.0)
            base_1 = ctrl.base_state()
            base_drift_mm = float(np.hypot(base_1[0] - base_0[0], base_1[1] - base_0[1]) * 1000.0)
            self.assertLess(max_pen_m * 1000.0, 1.0, f"{label}: pen={max_pen_m*1000:.3f}mm")
            self.assertLess(cube_drift_mm, 0.5, f"{label}: cube drift={cube_drift_mm:.3f}mm")
            self.assertLess(base_drift_mm, 0.5, f"{label}: base drift={base_drift_mm:.3f}mm")

    def test_drive_base_and_ik_fk_verified_both_mobile_robots(self) -> None:
        cases = (
            ("cobot_magic", build_cobot_magic_standalone_scene(), ("left", "right")),
            ("mobile_panda", build_mobile_panda_standalone_scene(), ("arm",)),
        )
        for label, xml, chains in cases:
            m = mj.MjModel.from_xml_string(xml)
            d = mj.MjData(m)
            ctrl = load_embodiment_controller(m, d)
            assert isinstance(ctrl, MobileBaseController)

            seg = ctrl.move_base_to(0.35, -0.15, 0.25, lift=0.12, duration_s=1.8, record=True)
            self.assertGreater(len(seg), 800)
            self.assertEqual(len(ctrl.ctrl_log), len(seg))
            bx, by, byaw, blift = ctrl.base_state()
            xy_err_mm = float(np.hypot(bx - 0.35, by - (-0.15)) * 1000.0)
            yaw_err_rad = abs(byaw - 0.25)
            self.assertLess(xy_err_mm, 10.0, f"{label}: base xy_err={xy_err_mm:.2f}mm")
            self.assertLess(yaw_err_rad, 0.02, f"{label}: base yaw_err={yaw_err_rad:.4f}rad")
            self.assertAlmostEqual(blift, 0.12, delta=0.015)

            # Zero floor penetration after driving
            floor_gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
            for ci in range(int(d.ncon)):
                c = d.contact[ci]
                if floor_gid in (int(c.geom1), int(c.geom2)):
                    other = int(c.geom2) if int(c.geom1) == floor_gid else int(c.geom1)
                    if int(m.geom_bodyid[other]) in ctrl.spec.robot_body_ids:
                        self.assertGreaterEqual(float(c.dist), -0.0005, f"{label}: robot-floor penetration!")

            fwd = np.array([np.cos(byaw), np.sin(byaw), 0.0], dtype=np.float64)
            for cname in chains:
                ch = ctrl.chains[cname]
                sh_bid = int(m.jnt_bodyid[ch.joint_ids[0]])
                sh = d.xpos[sh_bid].copy()
                tgt = sh + 0.30 * fwd + np.array([0.0, 0.0, -0.25], dtype=np.float64)
                res = ctrl.solve_arm_ik(cname, tgt, approach_axis=(0.0, 0.0, -1.0))
                self.assertTrue(res.converged, f"{label}/{cname} IK failed: {res}")
                self.assertLess(res.pos_err_m, 0.003, f"{label}/{cname} pos_err={res.pos_err_m*1000:.2f}mm")
                self.assertLess(res.ori_err_rad, 0.08, f"{label}/{cname} ori_err={res.ori_err_rad:.4f}rad")

                # Independent FK recomputation on fresh MjData at driven base pose
                dk = mj.MjData(m)
                dk.qpos[:] = d.qpos
                for idx, qa in enumerate(ch.qpos_adrs):
                    dk.qpos[qa] = res.q_sol[idx]
                mj.mj_kinematics(m, dk)
                p_fk, R_fk = tcp_kinematics(m, dk, ch)
                self.assertLess(float(np.linalg.norm(p_fk - tgt)), 0.003)
                self.assertAlmostEqual(float(np.linalg.norm(p_fk - tgt)), res.pos_err_m, places=6)

                # Also verify full 6-DoF R_des IK recovers exact orientation
                res_6d = ctrl.solve_arm_ik(cname, p_fk + np.array([0.0, 0.0, 0.02]), R_des=R_fk)
                self.assertTrue(res_6d.converged, f"{label}/{cname} 6D IK failed: {res_6d}")
                self.assertLess(res_6d.pos_err_m, 0.003)
                self.assertLess(res_6d.ori_err_rad, 0.05)

    def test_pure_contact_drive_pick_carry_place_isolated_verify(self) -> None:
        scenarios = (
            (
                "cobot_magic",
                build_cobot_magic_standalone_scene(cube_xy=(1.02, -0.22), goal_xy=(1.02, 0.16)),
                "right",
                (0.44, 0.04, 0.0),
                (0.44, 0.24, 0.0),
                (1.02, 0.16),
            ),
            (
                "mobile_panda",
                build_mobile_panda_standalone_scene(cube_xy=(1.02, -0.20), goal_xy=(1.02, 0.20)),
                "arm",
                (0.44, -0.15, 0.0),
                (0.44, 0.15, 0.0),
                (1.02, 0.20),
            ),
        )
        for label, xml, side, pick_base, place_base, dst_xy in scenarios:
            m = mj.MjModel.from_xml_string(xml)
            d = mj.MjData(m)
            ctrl = load_embodiment_controller(m, d)
            assert isinstance(ctrl, MobileBaseController)

            cube_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "target_cube")
            cube_src = d.xpos[cube_bid].copy()
            cube_dst = np.array([dst_xy[0], dst_xy[1], cube_src[2]], dtype=np.float64)

            pp_res = ctrl.drive_and_pick_place(
                cube_src,
                cube_dst,
                side_or_arm=side,
                pick_base_xyyaw=pick_base,
                place_base_xyyaw=place_base,
                approach_axis=(0.0, 0.0, -1.0),
            )
            self.assertGreater(pp_res["lifted_tcp_z"], float(cube_src[2]) + 0.09)

            with tempfile.TemporaryDirectory(prefix=f"mobile_verify_{label}_") as td:
                tdp = Path(td)
                scene_path = tdp / "scene.xml"
                ctrl_path = tdp / "ctrl.npz"
                vision_path = tdp / "vision_spec.json"
                scene_path.write_text(xml, encoding="utf-8")
                ctrl.export_ctrl_npz(ctrl_path)
                vision_path.write_text(
                    json.dumps(
                        {
                            "table_z": 0.78,
                            "objects": [
                                {
                                    "label": "target_cube",
                                    "source_xyz": cube_src.tolist(),
                                    "destination_xyz": cube_dst.tolist(),
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                rep = run_verify(
                    scene_path,
                    ctrl_path,
                    tdp / "verify_out",
                    keyframe="home",
                    settle_seconds=3.0,
                    vision_json=vision_path,
                    render_videos=False,
                )
                self.assertTrue(
                    rep["strict_rsi_gate_pass"],
                    f"{label} failed strict_rsi_gate: reasons={rep['strict_rsi_gate_fail_reasons']} "
                    f"pen={rep['max_penetration_mm']}mm drift={rep['max_settle_drift_3s_mm']}mm "
                    f"contacts={rep['final_robot_contact_count']} err={rep['task_check'].get('goal_xy_err_mm')}mm",
                )
                self.assertLessEqual(float(rep["max_penetration_mm"]), 5.0)
                self.assertLessEqual(float(rep["max_settle_drift_3s_mm"]), 3.0)
                self.assertEqual(int(rep["final_robot_contact_count"]), 0)
                self.assertLess(float(rep["task_check"]["goal_xy_err_mm"]), 15.0)

    def test_home_actuator_mapping_discovery_and_teacher_guides(self) -> None:
        """Regression guard for home ctrl ordering, scene discovery, and teacher prompts."""
        from real2sim.control.astra_gt_teacher_v6 import _embodiment_guide
        from real2sim.scene.embodiment_and_feasibility import discover_robot_spec

        # 1. Every home ctrl entry must match its driven joint's home qpos and lie within ctrlrange
        for label, xml, expected_emb, expected_arms, expected_hand_keys in (
            ("cobot_magic", build_cobot_magic_standalone_scene(), "mobile_dual_arm", 2, {"left", "right"}),
            ("mobile_panda", build_mobile_panda_standalone_scene(), "mobile_single_arm", 1, {"arm_0"}),
        ):
            m = mj.MjModel.from_xml_string(xml)
            self.assertGreaterEqual(m.nkey, 1)
            for a in range(m.nu):
                self.assertEqual(int(m.actuator_trntype[a]), int(mj.mjtTrn.mjTRN_JOINT))
                jid = int(m.actuator_trnid[a, 0])
                qadr = int(m.jnt_qposadr[jid])
                c_val = float(m.key_ctrl[0, a])
                q_val = float(m.key_qpos[0, qadr])
                self.assertAlmostEqual(
                    c_val,
                    q_val,
                    places=6,
                    msg=f"{label}: actuator {a} home ctrl {c_val} != joint {jid} home qpos {q_val}",
                )
                if m.actuator_ctrllimited[a]:
                    lo, hi = float(m.actuator_ctrlrange[a, 0]), float(m.actuator_ctrlrange[a, 1])
                    self.assertGreaterEqual(c_val, lo - 1e-6, f"{label}: act {a} ctrl {c_val} < {lo}")
                    self.assertLessEqual(c_val, hi + 1e-6, f"{label}: act {a} ctrl {c_val} > {hi}")

            # 2. Scene discovery must distinguish wheeled base, torso lift, arm joints, and gripper actuators
            d = mj.MjData(m)
            spec = discover_robot_spec(m, d)
            self.assertEqual(spec.base_mode, "wheeled_mobile_base", f"{label}: wrong base_mode {spec.base_mode}")
            self.assertEqual(spec.embodiment, expected_emb, f"{label}: wrong embodiment {spec.embodiment}")
            self.assertEqual(spec.arm_count, expected_arms)
            self.assertEqual(len(spec.base_actuator_ids), 3)
            self.assertEqual(len(spec.torso_actuator_ids), 1)
            self.assertEqual(set(spec.hand_actuator_ids.keys()), expected_hand_keys)
            non_hand = set(spec.base_actuator_ids) | set(spec.torso_actuator_ids)
            for k, aids in spec.hand_actuator_ids.items():
                self.assertEqual(len(aids), 2, f"{label}/{k}: expected 2 finger actuators, got {aids}")
                self.assertTrue(non_hand.isdisjoint(aids), f"{label}/{k}: base/torso leaked into hand_actuator_ids")

        # 3. Teacher prompt guides for both mobile families must reference real MobileBaseController methods
        for fam in (EmbodimentFamily.MOBILE_DUAL_ARM, EmbodimentFamily.MOBILE_SINGLE_ARM):
            guide = _embodiment_guide(fam.value)
            self.assertIn("move_base_to", guide)
            self.assertIn("solve_arm_ik", guide)
            self.assertIn("drive_and_pick_place", guide)
            self.assertNotIn("ctrl.solve_ik(", guide)
            self.assertNotIn("ctrl.move_to(", guide)


if __name__ == "__main__":
    unittest.main(verbosity=2)
