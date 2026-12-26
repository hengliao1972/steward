#!/usr/bin/env python3
"""Adversarial unit tests verifying EVERY Codex R1 & R2 finding (`-B -W error` clean)."""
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

V5_ROOT = Path(__file__).resolve().parents[1] / "src" if "tests" in str(Path(__file__).resolve()) else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5_ROOT))

from real2sim.eval.p01_runner_and_router import (
    OUTCOME_PHYSICS_FAIL,
    OUTCOME_SCENE_BLOCKED,
    classify_candidate_outcome,
    select_best_candidate_p01,
)
from real2sim.scene.embodiment_and_feasibility import (
    disable_colliding_decorative_fixtures,
    discover_robot_spec,
    inspect_scene_feasibility,
    sha256_file,
)
from real2sim.perception.task_grounding import ground_task_evidenced
from real2sim.control.astra_gt_teacher import (
    _chmod_ro_tree,
    _chmod_rw_tree,
    _collect_mjcf_dependencies,
    _localize_external_mjcf_deps,
    _safe_prepare_workdir,
)


class TestV5CoreAdversarial(unittest.TestCase):
    def test_p01_strict_bools_and_retreat_never_beats_active(self) -> None:
        # String "false" must NOT count as passing; scene_blocked NEVER passing
        cands = {
            "bridge_v4": {
                "engine": "bridge_v4", "valid_verification": True,
                "legacy": "false", "pre_strict": False, "ctrl_rc": 1,
                "committed_steps": 825, "max_penetration_mm": 0.2, "settle_drift_mm": 0.0,
            },
            "tabletop_skills_v4": {
                "engine": "tabletop_skills_v4", "valid_verification": True,
                "legacy": False, "pre_strict": False, "ctrl_rc": 1,
                "committed_steps": 500, "actual_disp_mm": 0.2,
                "max_penetration_mm": 4.0, "settle_drift_mm": 1.0,
            },
            "blocked": {
                "engine": "g1_skills_v4", "valid_verification": True, "scene_blocked": True,
                "pre_strict": True, "legacy": True, "max_penetration_mm": 0.0, "settle_drift_mm": 0.0,
            },
        }
        self.assertEqual(classify_candidate_outcome(cands["blocked"]), OUTCOME_SCENE_BLOCKED)
        self.assertEqual(
            classify_candidate_outcome({"valid_verification": True, "legacy": False, "pre_strict": False}),
            OUTCOME_PHYSICS_FAIL,
        )
        win_k, _, _ = select_best_candidate_p01(cands)
        self.assertEqual(win_k, "tabletop_skills_v4")

    def test_p02_shared_mount_dual_arm_and_passive_hinge_non_robot(self) -> None:
        # 1. Shared mount dual arms -> must report arm_count=2
        dual_xml = """
        <mujoco><worldbody>
          <body name="common_mount">
            <body name="left_base"><joint name="lj1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
              <body name="l2"><joint name="lj2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="l3"><joint name="lj3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <body name="l4"><joint name="lj4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
            <body name="right_base"><joint name="rj1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
              <body name="r2"><joint name="rj2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="r3"><joint name="rj3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <body name="r4"><joint name="rj4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
          </body>
        </worldbody>
        <actuator>
          <position joint="lj1"/><position joint="lj2"/><position joint="lj3"/><position joint="lj4"/>
          <position joint="rj1"/><position joint="rj2"/><position joint="rj3"/><position joint="rj4"/>
        </actuator></mujoco>
        """
        m = mj.MjModel.from_xml_string(dual_xml)
        d = mj.MjData(m)
        rs = discover_robot_spec(m, d)
        self.assertEqual(rs.arm_count, 2)
        self.assertEqual(rs.hand_type, "dual_parallel")

        # 1b. Shared mount WITH an actuated pedestal joint -> fixed adapter -> dual arms MUST still report arm_count=2!
        act_mount_xml = """
        <mujoco><worldbody>
          <body name="actuated_pedestal"><joint name="ped_j" type="hinge"/><geom type="box" size="0.03 0.03 0.03" mass="0.2"/>
            <body name="fixed_adapter"><geom type="box" size="0.04 0.04 0.02" mass="0.1"/>
              <body name="left_base"><joint name="lj1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="l2"><joint name="lj2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <body name="l3"><joint name="lj3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                    <body name="l4"><joint name="lj4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
              <body name="right_base"><joint name="rj1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="r2"><joint name="rj2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <body name="r3"><joint name="rj3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                    <body name="r4"><joint name="rj4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position joint="ped_j"/>
          <position joint="lj1"/><position joint="lj2"/><position joint="lj3"/><position joint="lj4"/>
          <position joint="rj1"/><position joint="rj2"/><position joint="rj3"/><position joint="rj4"/>
        </actuator></mujoco>
        """
        mam = mj.MjModel.from_xml_string(act_mount_xml)
        dam = mj.MjData(mam)
        rsam = discover_robot_spec(mam, dam)
        self.assertEqual(rsam.arm_count, 2)
        self.assertIn(mj.mj_name2id(mam, mj.mjtObj.mjOBJ_BODY, "actuated_pedestal"), rsam.robot_body_ids)

        # 2. Passive 6-hinge prop (ZERO actuators) -> must be embodiment="none", arm_count=0!
        passive_xml = """
        <mujoco><worldbody>
          <body name="prop"><joint name="p1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
            <body name="p2"><joint name="p2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
              <body name="p3"><joint name="p3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="p4"><joint name="p4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                  <body name="p5"><joint name="p5" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                    <body name="p6"><joint name="p6" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body></body></body>
        </worldbody></mujoco>
        """
        mp = mj.MjModel.from_xml_string(passive_xml)
        dp = mj.MjData(mp)
        rsp = discover_robot_spec(mp, dp)
        self.assertEqual(rsp.embodiment, "none")
        self.assertEqual(rsp.arm_count, 0)

    def test_p02_static_conveyor_not_exempted_and_hinged_fixture_protected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Tilted static conveyor_static -> sliding object drifts >15mm, MUST fail feasible!
            xml_conv = tdp / "static_conv.xml"
            xml_conv.write_text("""
            <mujoco><worldbody>
              <geom name="floor" type="plane" size="5 5 0.1"/>
              <body name="conveyor_static" pos="0 0 0.5" euler="0 25 0">
                <geom name="belt" type="box" size="0.4 0.2 0.02" friction="0.01 0.005 0.0001"/>
              </body>
              <body name="box_obj" pos="0 0 0.56"><freejoint/>
                <geom name="box_g" type="box" size="0.03 0.03 0.03" mass="0.2" friction="0.01 0.005 0.0001"/>
              </body>
              <body name="arm_root" pos="-0.6 0 0.5">
                <joint name="j1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a2"><joint name="j2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a3"><joint name="j3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a4"><joint name="j4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
            </worldbody>
            <actuator><position joint="j1"/><position joint="j2"/><position joint="j3"/><position joint="j4"/></actuator>
            </mujoco>""", encoding="utf-8")
            rep = inspect_scene_feasibility(xml_conv, settle_s=0.4)
            self.assertFalse(rep.feasible_for_teacher)
            self.assertEqual(rep.dynamic_conveyor_bodies_exempted, [])

            # Hinged camera_stand colliding with table -> MUST NOT disable collision!
            xml_hinge = tdp / "hinge_stand.xml"
            xml_hinge.write_text("""
            <mujoco><worldbody>
              <geom name="table_top" type="box" pos="0 0 0.5" size="0.5 0.5 0.05"/>
              <body name="camera_stand" pos="0 0 0.52">
                <joint name="task_hinge" type="hinge" axis="0 0 1"/>
                <geom name="task_handle" type="box" size="0.05 0.05 0.05"/>
              </body>
            </worldbody></mujoco>""", encoding="utf-8")
            fix_res = disable_colliding_decorative_fixtures(xml_hinge, tdp / "hinge_out.xml")
            self.assertEqual(fix_res["patched_geoms"], [])

            # Positive L04-style case: truly static desk_camera_fixture colliding >1mm with conveyor_roller MUST be disabled!
            xml_decor = tdp / "decor_pos.xml"
            xml_decor.write_text("""
            <mujoco><worldbody>
              <geom name="floor" type="plane" size="5 5 0.1"/>
              <body name="conveyor_roller_048" pos="0 0 0.76">
                <joint name="r48_j" type="hinge" axis="0 1 0"/>
                <geom name="conveyor_roller_048_g" type="cylinder" size="0.02 0.1" mass="0.1"/>
              </body>
              <body name="desk_camera_fixture" pos="0 0 0.76">
                <geom name="desk_cam_body" type="box" size="0.02 0.02 0.02"/>
              </body>
              <body name="arm_root" pos="-0.6 0 0.5">
                <joint name="j1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a2"><joint name="j2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a3"><joint name="j3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a4"><joint name="j4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
            </worldbody>
            <actuator><position joint="j1"/><position joint="j2"/><position joint="j3"/><position joint="j4"/></actuator>
            </mujoco>""", encoding="utf-8")
            fix_decor = disable_colliding_decorative_fixtures(xml_decor, tdp / "decor_pos_out.xml", min_pen_mm=1.0)
            self.assertEqual(fix_decor["patched_geoms"], ["desk_camera_fixture/desk_cam_body"])

            # Free-object support protection: even if named desk_camera_fixture, if a free object rests on it, NEVER disable!
            xml_free_sup = tdp / "free_sup.xml"
            xml_free_sup.write_text("""
            <mujoco><worldbody>
              <geom name="table_top" type="box" pos="0 0 0.5" size="0.5 0.5 0.05"/>
              <body name="desk_camera_fixture" pos="0 0 0.54">
                <geom name="desk_cam_body" type="box" size="0.05 0.05 0.03"/>
              </body>
              <body name="target_cube" pos="0 0 0.59"><freejoint/>
                <geom name="target_cube_g" type="box" size="0.02 0.02 0.02" mass="0.1"/>
              </body>
            </worldbody></mujoco>""", encoding="utf-8")
            fix_fs = disable_colliding_decorative_fixtures(xml_free_sup, tdp / "free_sup_out.xml", min_pen_mm=1.0)
            self.assertEqual(fix_fs["patched_geoms"], [])

            # Static task support camera_stand/task_support -> MUST NOT disable collision!
            xml_sup = tdp / "static_support.xml"
            xml_sup.write_text("""
            <mujoco><worldbody>
              <geom name="table_top" type="box" pos="0 0 0.5" size="0.5 0.5 0.05"/>
              <body name="camera_stand" pos="0 0 0.52">
                <geom name="task_support" type="box" size="0.05 0.05 0.05"/>
              </body>
            </worldbody></mujoco>""", encoding="utf-8")
            fix_sup = disable_colliding_decorative_fixtures(xml_sup, tdp / "static_support_out.xml")
            self.assertEqual(fix_sup["patched_geoms"], [])

            # Zero-actuator passive spinning conveyor_roller -> MUST NOT be exempted!
            xml_passive_roller = tdp / "passive_roller.xml"
            xml_passive_roller.write_text("""
            <mujoco><worldbody>
              <geom name="floor" type="plane" size="5 5 0.1"/>
              <body name="conveyor_roller_0" pos="0 0 0.5">
                <joint name="roller_free_hinge" type="hinge" axis="0 1 0"/>
                <geom name="r_geom" type="cylinder" size="0.04 0.2" quat="0.7071 0.7071 0 0" mass="0.2"/>
              </body>
              <body name="box_obj" pos="0.025 0 0.57"><freejoint/>
                <geom name="box_g" type="box" size="0.03 0.03 0.03" mass="0.5"/>
              </body>
              <body name="arm_root" pos="-0.6 0 0.5">
                <joint name="j1" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a2"><joint name="j2" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a3"><joint name="j3" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
                <body name="a4"><joint name="j4" type="hinge"/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body></body></body></body>
            </worldbody>
            <actuator><position joint="j1"/><position joint="j2"/><position joint="j3"/><position joint="j4"/></actuator>
            </mujoco>""", encoding="utf-8")
            rep_pr = inspect_scene_feasibility(xml_passive_roller, settle_s=0.4)
            self.assertEqual(rep_pr.dynamic_conveyor_bodies_exempted, [])
            self.assertFalse(rep_pr.feasible_for_teacher)

    def test_p03_grounding_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Scene with real hinged cabinet_door + two cubes + plane + table
            sxml = tdp / "scene.xml"
            sxml.write_text("""
            <mujoco><worldbody>
              <camera name="main_cam" pos="1 0 1" xyaxes="0 1 0 -0.5 0 0.86"/>
              <geom name="floor" type="plane" size="0 0 0.1"/>
              <geom name="table_top" type="box" pos="0 0 0.7" size="0.3 0.3 0.02"/>
              <body name="cabinet_door" pos="0.5 0 0.8">
                <joint name="door_hinge" type="hinge" axis="0 0 1" range="0 1.5"/>
                <geom name="door_panel" type="box" size="0.02 0.15 0.2"/>
              </body>
              <body name="red_cube" pos="0.0 0.0 0.74"><freejoint/>
                <geom name="red_cube_g" type="box" size="0.02 0.02 0.02" mass="0.1"/>
              </body>
              <body name="blue_cube" pos="0.0 0.002 0.74"><freejoint/>
                <geom name="blue_cube_g" type="box" size="0.02 0.02 0.02" mass="0.1"/>
              </body>
              <body name="red_rod" pos="0.15 0.0 0.74"><freejoint/>
                <geom name="red_rod_g" type="box" size="0.01 0.08 0.01" mass="0.1"/>
              </body>
            </worldbody></mujoco>""", encoding="utf-8")
            sha = sha256_file(sxml)

            # 1. NaN, OverflowError (10**400), and 0-d numpy array -> INVALID_COORDINATES (never exception or BOUND_OK!)
            r_nan = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [float("nan"), 0, 0.74], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_nan[0].status, "INVALID_COORDINATES")
            r_ovf = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [10**400, 0, 0], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_ovf[0].status, "INVALID_COORDINATES")
            r_0d = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": np.array(1.0), "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_0d[0].status, "INVALID_COORDINATES")

            # 2. Wrong scene_sha256 OR wrong camera_pose_sha256 in spec -> SCENE_HASH_MISMATCH!
            r_sha = ground_task_evidenced(sxml, {"scene_sha256": "0"*64, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74]}]})
            self.assertEqual(r_sha[0].status, "SCENE_HASH_MISMATCH")
            r_cam = ground_task_evidenced(sxml, {"scene_sha256": sha, "camera_pose_sha256": "f"*64, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74]}]})
            self.assertEqual(r_cam[0].status, "SCENE_HASH_MISMATCH")

            # 3. Real hinged door -> BOUND_OK (not MISSING_ARTICULATION! fixes np.int32 bug)
            # AND adjective "open" ("place red cube into an open box") must NOT trigger articulation!
            r_door = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "open cabinet door", "source_xyz": [0.5, 0.0, 0.8]}]})
            self.assertEqual(r_door[0].status, "BOUND_OK")
            self.assertEqual(r_door[0].target_body, "cabinet_door")
            self.assertTrue(r_door[0].target_is_articulated)
            r_open_adj = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick up red cube and place it into an open box", "source_xyz": [0.0, 0.0, 0.74], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_open_adj[0].status, "BOUND_OK")
            self.assertFalse(r_open_adj[0].target_is_articulated)

            # 4. Floating 50mm above table, 13cm above table, OR 13cm off table edge -> INVALID_DESTINATION!
            r_float50 = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.1, 0.1, 0.79]}]})
            self.assertEqual(r_float50[0].status, "INVALID_DESTINATION")
            r_float = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.1, 0.1, 0.87]}]})
            self.assertEqual(r_float[0].status, "INVALID_DESTINATION")
            r_edge = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.43, 0.0, 0.74]}]})
            self.assertEqual(r_edge[0].status, "INVALID_DESTINATION")

            # 5. Infinite floor plane destination -> BOUND_OK!
            r_floor = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [2.0, 2.0, 0.02]}]})
            self.assertEqual(r_floor[0].status, "BOUND_OK")

            # 6. Legitimate red_rod requested -> BOUND_OK (zero hardcoded overlay ban!)
            r_rod = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick red rod", "source_xyz": [0.15, 0, 0.74], "destination_xyz": [0.15, 0.1, 0.73]}]})
            self.assertEqual(r_rod[0].status, "BOUND_OK")
            self.assertEqual(r_rod[0].target_body, "red_rod")

            # 7. Missing mustard bottle, color contradiction ("blue cube" on red_cube), and noun contradiction ("red bottle" on red_cube) -> TARGET_SEMANTIC_MISMATCH!
            r_mus = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick mustard bottle", "source_xyz": [0.15, 0, 0.74], "destination_xyz": [0.15, 0.1, 0.74]}]})
            self.assertEqual(r_mus[0].status, "TARGET_SEMANTIC_MISMATCH")
            # Remove blue_cube via isolated scene to test color/noun contradiction directly against red_cube
            solo_xml = tdp / "solo.xml"
            solo_xml.write_text("""
            <mujoco><worldbody>
              <geom name="table_top" type="box" pos="0 0 0.7" size="0.3 0.3 0.02"/>
              <body name="red_cube" pos="0 0 0.74"><freejoint/><geom type="box" size="0.02 0.02 0.02" mass="0.1"/></body>
            </worldbody></mujoco>""", encoding="utf-8")
            r_col = ground_task_evidenced(solo_xml, {"objects": [{"semantic_action": "pick blue cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_col[0].status, "TARGET_SEMANTIC_MISMATCH")
            r_noun = ground_task_evidenced(solo_xml, {"objects": [{"semantic_action": "pick red bottle", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_noun[0].status, "TARGET_SEMANTIC_MISMATCH")

            # 8. Two-step plan on SAME red_cube -> BOTH steps BOUND_OK!
            r_two = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [
                {"semantic_action": "pick red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [0.1, 0.1, 0.74]},
                {"semantic_action": "move red cube", "source_xyz": [0, 0, 0.74], "destination_xyz": [-0.1, 0.1, 0.74]},
            ]})
            self.assertEqual([x.status for x in r_two], ["BOUND_OK", "BOUND_OK"])

            # 9. Ambiguous generic action between two overlapping cubes -> AMBIGUOUS!
            r_amb = ground_task_evidenced(sxml, {"scene_sha256": sha, "objects": [{"semantic_action": "pick cube", "source_xyz": [0, 0.001, 0.74], "destination_xyz": [0.1, 0.1, 0.74]}]})
            self.assertEqual(r_amb[0].status, "AMBIGUOUS")

            # 10. Nested external MJCF relative includes AND nested external binary sub-asset (texture PNG)
            # localized into isolated read-only snapshot tree AND compiles 100% independently!
            ext_dir_src = tdp / "ext_src"
            ext_sub = ext_dir_src / "tex"
            ext_sub.mkdir(parents=True)
            # Minimal valid 1x1 PNG file for nested texture sub-asset test
            import cv2 as _cv2
            _cv2.imwrite(str(ext_sub / "tiny.png"), np.full((4, 4, 3), 180, dtype=np.uint8))
            (ext_dir_src / "nested_child.xml").write_text(
                '<mujocoinclude><asset><texture name="ntex" type="2d" file="tex/tiny.png"/></asset><worldbody><geom name="nested_g" type="box" size="0.02 0.02 0.02"/></worldbody></mujocoinclude>',
                encoding="utf-8",
            )
            ext = ext_dir_src / "ext_inc.xml"
            ext.write_text('<mujocoinclude><include file="nested_child.xml"/></mujocoinclude>', encoding="utf-8")
            snap_tree = tdp / "snap_tree"
            snap_tree.mkdir()
            parent_xml = snap_tree / "scene.xml"
            parent_xml.write_text(f'<mujoco><include file="{ext}"/></mujoco>', encoding="utf-8")
            deps_before = _collect_mjcf_dependencies(parent_xml)
            self.assertIn(str(ext.resolve()), deps_before)
            self.assertIn(str((ext_sub / "tiny.png").resolve()), deps_before)
            _localize_external_mjcf_deps(parent_xml, snap_tree, snap_tree / "_localized_ext_deps")
            deps_after = _collect_mjcf_dependencies(parent_xml)
            self.assertNotIn(str(ext.resolve()), deps_after)
            self.assertTrue(any(k.endswith("tiny.png") for k in deps_after))
            self.assertTrue(all(str(snap_tree.resolve()) in k for k in deps_after))
            # Delete original external directory to prove localized snapshot compiles 100% independently!
            import shutil as _sh
            _sh.rmtree(ext_dir_src)
            _chmod_ro_tree(snap_tree)
            try:
                m_loc = mj.MjModel.from_xml_path(str(parent_xml))
                self.assertGreaterEqual(mj.mj_name2id(m_loc, mj.mjtObj.mjOBJ_GEOM, "nested_g"), 0)
                self.assertGreaterEqual(mj.mj_name2id(m_loc, mj.mjtObj.mjOBJ_TEXTURE, "ntex"), 0)
                for p in deps_after:
                    self.assertFalse(Path(p).stat().st_mode & 0o222)
            finally:
                _chmod_rw_tree(snap_tree)
            with self.assertRaises(ValueError):
                _safe_prepare_workdir(tdp, "../escape", tdp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
