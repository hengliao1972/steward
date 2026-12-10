"""RoboTwin's aloha-agilex runs as a generated body: Steward's Piper pair stands on the robot's own arm mounts with the
torso fixed at the camera height the port serves, inside the robot's chassis box, and deploys to a tool-down tip the
robot's arm holds. The generator reads those facts from a URDF and RoboTwin's embodiment config."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from steward.assets.generated import GENERATED_DIR, load_profile
from steward.ego.kinematics import _link_pose

TOOL = Path(__file__).resolve().parents[1] / "tools" / "embodiment_from_model.py"
BODY = "robotwin-aloha-agilex"


def _tool():
    spec = importlib.util.spec_from_file_location("embodiment_from_model", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def setup():
    from steward.ego.bodies import prepare_body

    return prepare_body(BODY)


def _rest(model):
    return {j["id"]: j["q"]["value"][0] for j in model["body"]["joints"] if j["q"]["value"]}


def test_the_profile_reproduces_the_chassis_the_port_measured():
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    base, arm = profile["base"], profile["arms"][0]
    assert profile["generated"]["sources"] and base["drive_joints"] == ["left_wheel", "right_wheel"]
    # The port measured the chassis (base_link + wheels) at x [-0.098, 0.331], y [-0.186, 0.204] in the frame that put
    # the AgileX USD mount (0.368, 0.306) on fl_base_link; the same extent about the robot's own mount:
    usd_mount = (0.3685, 0.306)
    front = base["centre"][0] + base["footprint"][0] / 2
    rear = base["centre"][0] - base["footprint"][0] / 2
    assert front - arm["tool_offset"] == pytest.approx(0.331 - usd_mount[0], abs=1e-3)
    assert rear - arm["tool_offset"] == pytest.approx(-0.098 - usd_mount[0], abs=1e-3)
    left = base["centre"][1] + base["footprint"][1] / 2
    assert left - arm["lateral"] == pytest.approx(0.204 - usd_mount[1], abs=1e-3)
    assert (base["height"], base["groundClearance"]) == pytest.approx((0.19, 0.01), abs=1e-3)


def test_the_arms_stand_on_the_robot_mounts_with_a_fixed_torso(setup):
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    joints = _rest(setup.model)
    for side, mount in profile["arms"][0]["mounts"].items():
        p = _link_pose(setup.model, joints, f"{side}_arm_base")["p"]
        assert p == pytest.approx(mount["p"], abs=1e-6)
    lift = next(j for j in setup.model["body"]["joints"] if j["id"] == "lift")
    assert lift["limits"]["value"]["lo"] == lift["limits"]["value"]["hi"] == joints["lift"]
    g = setup.arm.geometry
    assert (g.tool_offset, g.lateral) == pytest.approx((profile["arms"][0]["tool_offset"], profile["arms"][0]["lateral"]))


def test_the_cameras_are_the_robot_cameras_on_its_root(setup):
    """The body's cameras are RoboTwin's official ones as the profile records them (image size and field of view
    included): the head D435 fixed to the robot's root, the wrist D435s on the links RoboTwin poses them at. (Before
    the official-camera rule this test asserted Steward's head and wide cameras, the wide one being the config's
    front_camera, which is not an official observation camera.)"""
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    root = next(b for b in profile["links"] if b["parent"] is None)
    sensors = {s["id"]: (link["id"], s) for link in setup.model["body"]["links"] for s in link.get("sensors", [])}
    assert sorted(sensors) == sorted(c["id"] for c in profile["cameras"]) == ["head_camera", "left_camera",
                                                                               "right_camera"]
    joints = _rest(setup.model)
    for cam in profile["cameras"]:
        link, rec = sensors[cam["id"]]
        assert link == "model/" + cam["body"]
        assert rec["mount"] == cam["mount"]
        assert (rec["intrinsics"]["width"], rec["intrinsics"]["height"], rec["intrinsics"]["fovy"]) == (
            cam["width"], cam["height"], cam["fovy"])
        if cam["id"] != "head_camera":
            assert cam["body"] == cam["id"]  # a wrist camera rides the URDF link of its name
            continue
        assert cam["body"] == root["body"]
        # the root body sits on the pivot frame at the floor exactly where the profile puts it
        assert _link_pose(setup.model, joints, link)["p"] == pytest.approx(root["origin"]["p"], abs=1e-9)


def test_the_self_mask_is_the_robot_own_links_on_its_real_joints(setup):
    """Only the robot's own links are drawn (the USD Piper drawings go); they hang on the real arm joints, and the
    real arm mounts land where the profile's mounts are."""
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    drawn = {link["id"] for link in setup.model["body"]["links"] if link.get("geometry", {}).get("visual")}
    assert drawn and all(lid.startswith("model/") for lid in drawn)
    ids = {j["id"] for j in setup.model["body"]["joints"]}
    arm = profile["arms"][0]
    assert set(arm["chains"]["L"]) | set(arm["chains"]["R"]) <= ids
    assert set(profile["gripper"]["arms"]["L"]["fingers"]) <= ids
    joints = _rest(setup.model)
    for side, mount in arm["mounts"].items():
        p = _link_pose(setup.model, joints, "model/" + mount["link"])["p"]
        assert p == pytest.approx(mount["p"], abs=1e-4)


def test_the_base_box_is_the_chassis_on_the_floor(setup):
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    base = next(link for link in setup.model["body"]["links"] if link["id"] == "base")
    (box,) = base["geometry"]["collision"]
    origin = _link_pose(setup.model, _rest(setup.model), "base")["p"]
    centre = [a + b for a, b in zip(origin, box["pose"]["p"])]
    b = profile["base"]
    assert box["size"] == pytest.approx([*b["footprint"], b["height"]])
    assert centre == pytest.approx([b["centre"][0], b["centre"][1], b["groundClearance"] + b["height"] / 2])
    for lid in ("box_link", "frame"):
        link = next(link for link in setup.model["body"]["links"] if link["id"] == lid)
        assert not link["geometry"].get("collision")


def test_the_torso_does_not_move_in_a_solve(setup):
    arm = setup.arm
    torso, _q = arm.ik.solve_body(arm.config.arm, [0.6, 0.297, 0.80], [0.0, 1.0, 0.0, 0.0],
                                  list(arm.config.deploy_joints), 0.0, 0.0)
    assert torso == pytest.approx(_rest(setup.model)["lift"], abs=1e-9)


def test_the_deploy_posture_holds_a_tip_the_robot_arm_holds(setup):
    from steward.ego.generated_piper import robot_holds

    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    arm = setup.arm
    cfg = arm.config
    tip = arm._fk(_rest(setup.model)["lift"], list(cfg.deploy_joints))
    assert (tip["lift"], tip["reach"]) == pytest.approx((cfg.working_lift, cfg.working_reach), abs=4e-3)
    assert abs(tip["wrist_pitch"]) < 0.02
    tcp = math.hypot(*arm.ik.tcp_offsets[cfg.arm])
    assert robot_holds(profile, cfg.working_reach, cfg.working_lift, tcp)
    assert not robot_holds(profile, 0.75, cfg.working_lift, tcp)
    deploy = profile["arms"][0]["deploy"]
    assert (deploy["lift"], deploy["reach"]) == (cfg.working_lift, cfg.working_reach) and deploy["cells"] > 0
    assert deploy["reach_span"][0] <= deploy["centroid"][0] <= deploy["reach_span"][1]
    assert deploy["lift_span"][0] <= deploy["centroid"][1] <= deploy["lift_span"][1]
    assert math.hypot(deploy["reach"] - deploy["centroid"][0], deploy["lift"] - deploy["centroid"][1]) < 0.03



def test_the_task_heights_stay_inside_what_the_robot_arm_holds(setup):
    from steward.ego.generated_piper import robot_holds

    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    heights = profile["arms"][0]["heights"]
    arm, cfg = setup.arm, setup.config
    tcp = math.hypot(*arm.ik.tcp_offsets[arm.config.arm])
    ceiling = heights["ceiling"]
    assert heights["lift_span"][1] == ceiling and heights["cells"] > 0
    assert arm.geometry.lift_max == ceiling and arm.motion_policy.settings.recovery_lift_max == ceiling
    assert arm.motion_policy.settings.approach_floor == heights["approach_floor"] == cfg.motion.working_lift
    assert cfg.esim.drawer_entry_lift == heights["drawer_entry_lift"] == cfg.motion.working_lift
    assert heights["stow_lift"] >= heights["mount_height"]
    assert robot_holds(profile, heights["retract_column"], heights["stow_lift"], tcp)
    # RoboTwin's root is fixed: the arm parks at the home grasp point's reach, at the highest lift the arm holds there
    # no higher than the home grasp point (bodies._fixed_root_motion), not at the task heights' stow.
    home = profile["arms"][0]["home_tcp"]
    assert profile["base"]["fixedRoot"] and cfg.motion.fixed_root and cfg.esim.fixed_root
    assert cfg.motion.retract_reach == min(max(home["reach"], arm.geometry.reach_min), arm.geometry.reach_max)
    assert cfg.motion.stow_lift <= home["lift"] and arm.reachable(cfg.motion.stow_lift, cfg.motion.retract_reach)
    assert cfg.motion.stow_lift >= heights["mount_height"]
    for name in ("tilted_exit_lift", "untilted_exit_lift", "tilted_carry_floor", "handle_lift_floor"):
        assert getattr(cfg.motion, name) <= ceiling, name
    assert cfg.esim.tilted_carry_floor <= ceiling and cfg.esim.elevated_grasp_floor <= ceiling
    # A carry the planner clamps to the arm's range is one the robot arm and the Piper solver both hold.
    retract = cfg.motion.retract_reach
    assert robot_holds(profile, retract, ceiling, tcp) and arm.reachable(ceiling, retract, wrist_pitch=0.0)
    assert not arm.reachable(ceiling + 0.04, retract, wrist_pitch=0.0)  # the cap, not the robot's table, stops it
    # A reach of 0.508 m at lift 0.826 is held by the robot's arm, but outside the capped Piper reach_max,
    # so the planner stays inside the jointly held envelope.
    assert arm.geometry.reach_max == heights["reach_span"][1]
    assert robot_holds(profile, 0.508, 0.826, tcp) and not arm.reachable(0.826, 0.508, wrist_pitch=0.0)


URDF = """<robot name="r">
  <link name="footprint"/>
  <link name="chassis"><collision><origin xyz="0 0 0"/><geometry><box size="0.4 0.3 0.2"/></geometry></collision></link>
  <link name="wheel_l"><collision><origin rpy="1.5707963 0 0"/><geometry><cylinder radius="0.05" length="0.02"/></geometry></collision></link>
  <link name="wheel_r"><collision><origin rpy="1.5707963 0 0"/><geometry><cylinder radius="0.05" length="0.02"/></geometry></collision></link>
  <link name="m"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/>
  <link name="l6"><visual><origin xyz="0 0 0.01"/><geometry><mesh filename="../meshes/m.dae"/></geometry></visual></link>
  <link name="f1"/><link name="f2"/>
  <joint name="c" type="fixed"><parent link="footprint"/><child link="chassis"/><origin xyz="0 0 0.15"/></joint>
  <joint name="wl" type="continuous"><parent link="chassis"/><child link="wheel_l"/><origin xyz="-0.05 0.17 -0.1"/><axis xyz="0 1 0"/></joint>
  <joint name="wr" type="continuous"><parent link="chassis"/><child link="wheel_r"/><origin xyz="-0.05 -0.17 -0.1"/><axis xyz="0 1 0"/></joint>
  <joint name="mj" type="fixed"><parent link="footprint"/><child link="m"/><origin xyz="0.2 0.3 0.8" rpy="0 0 0.1"/></joint>
  <joint name="j1" type="revolute"><parent link="m"/><child link="l1"/><origin xyz="0 0 0.05"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0.25 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><origin xyz="0.25 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><origin xyz="0.05 0 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/><origin xyz="0.05 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="g1" type="prismatic"><parent link="l6"/><child link="f1"/><axis xyz="0 1 0"/><limit lower="0" upper="0.04"/></joint>
  <joint name="g2" type="prismatic"><parent link="l6"/><child link="f2"/><axis xyz="0 -1 0"/><limit lower="0" upper="0.04"/></joint>
</robot>
"""


DAE = """<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="millimeter" meter="0.001"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="g"><mesh>
    <source id="g-pos"><float_array id="g-arr" count="6">0 0 0 10 20 30</float_array></source>
    <vertices id="g-v"><input semantic="POSITION" source="#g-pos"/></vertices>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="s"><node id="n"><translate>100 0 0</translate>
    <instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
</COLLADA>
"""


def test_the_generator_reads_a_robotwin_embodiment(tmp_path, monkeypatch):
    mod = _tool()
    root = tmp_path / "rt"
    edir = root / "assets" / "embodiments" / "aloha-agilex"
    (edir / "urdf").mkdir(parents=True)
    (root / "envs" / "robot").mkdir(parents=True)
    (root / "envs" / "robot" / "robot.py").write_text("# loader\n")
    # the official wrist cameras ride URDF links of their own names (RoboTwin poses them there every render)
    cams = "".join(f'<link name="{c}"/><joint name="{c}_mount" type="fixed"><parent link="l6"/><child link="{c}"/>'
                   f'<origin xyz="0 0 0.05" rpy="0 0 0"/></joint>' for c in ("left_camera", "right_camera"))
    (edir / "urdf" / "r.urdf").write_text(URDF.replace("</robot>", cams + "</robot>"))
    (edir / "srdf").mkdir()
    (edir / "srdf" / "r.srdf").write_text('<robot name="r"><disable_collisions link1="l1" link2="l2" reason="Adjacent"/>'
                                          '<disable_collisions link1="l1" link2="l4" reason="Never"/></robot>')
    (root / "task_config").mkdir()
    (root / "task_config" / "demo_clean.yml").write_text(json.dumps({"camera": {"wrist_camera_type": "D435"}}))
    # the ee joint's frame in its child link as SAPIEN's loader builds it: identity here (no SAPIEN in this venv; the
    # live values are checked against SAPIEN by tools/kin_probes/fk_check.py)
    monkeypatch.setattr(mod, "_sapien_joint_frames", lambda path, joints: ({n: np.eye(4) for n in joints}, "test"))
    cfg = {"urdf_path": "./urdf/r.urdf", "srdf_path": "./srdf/r.srdf", "ee_joints": ["j6", "j6"],
           "move_group": ["l6", "l6"], "gripper_bias": 0.1, "gripper_scale": [0.0, 0.035],
           "arm_joints_name": [["j1", "j2", "j3", "j4", "j5", "j6"]] * 2,
           "gripper_name": [{"base": "g1", "mimic": [["g2", 1.0, 0.0]]}] * 2,
           "global_trans_matrix": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "delta_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
           "robot_pose": [[0, 0, 0, 1, 0, 0, 0]],
           "static_camera_list": [{"name": "head_camera", "type": "D435", "position": [0.1, 0, 1.2],
                                   "forward": [0, 0, -1], "left": [0, 1, 0]},
                                  {"name": "front_camera", "type": "D435", "position": [0.2, 0, 0.9],
                                   "forward": [1, 0, 0], "left": [0, 1, 0]}]}
    (edir / "config.yml").write_text(json.dumps(cfg))
    (edir / "meshes").mkdir()
    (edir / "meshes" / "m.dae").write_text(DAE)
    (root / "task_config" / "_camera_config.yml").write_text(json.dumps({"D435": {"fovy": 37, "w": 320, "h": 240}}))
    monkeypatch.setattr(mod, "RT_REACH", (0.2, 0.3))
    monkeypatch.setattr(mod, "RT_LIFT", (0.7, 0.8))
    a = mod.robotwin_aloha_agilex(root, workers=1)
    b = mod.robotwin_aloha_agilex(root, workers=1)
    assert mod.dump(a) == mod.dump(b)
    base = a["base"]
    assert base["pivot_in_root"] == pytest.approx([-0.05, 0.0]) and base["drive_joints"] == ["wl", "wr"]
    assert base["footprint"] == pytest.approx([0.4, 0.36]) and base["centre"] == pytest.approx([0.05, 0.0])
    assert (base["groundClearance"], base["height"]) == pytest.approx((0.0, 0.25))
    assert base["fixedRoot"] is True and base["fixedHeading"] is True
    assert "m" not in base["collisionLinks"]
    mount = a["arms"][0]["mounts"]["L"]
    assert mount["p"] == pytest.approx([0.25, 0.3, 0.8]) and mount["rpy"][2] == pytest.approx(0.1)
    assert a["gripper"]["openingM"] == pytest.approx(0.07)
    assert a["generated"]["ik"]["reachable"] > 0
    assert {s["role"] for s in a["generated"]["sources"]} == {"embodiment-config", "urdf", "loader", "camera-config",
                                                              "visual-mesh", "srdf", "task-config"}
    links = {link["body"]: link for link in a["links"]}
    assert len(links) == 15 and links["footprint"]["parent"] is None
    assert links["footprint"]["origin"]["p"] == pytest.approx([0.05, 0.0, 0.0])  # the pivot frame's root, -pivot
    assert links["wheel_l"]["joints"] == [{"name": "wl", "type": "revolute", "axis": [0.0, 1.0, 0.0], "anchor": [0.0, 0.0, 0.0]}]
    assert [j["name"] for j in links["l2"]["joints"]] == ["j2"] and links["f1"]["joints"][0]["type"] == "prismatic"
    (box,) = links["l6"]["boxes"]  # mm vertices (0,0,0)-(10,20,30) moved 100 mm along x, the visual 0.01 m up
    assert box["p"] == pytest.approx([0.105, 0.01, 0.025]) and box["size"] == pytest.approx([0.01, 0.02, 0.03])
    # official cameras only (the config's front_camera is not one): the head camera on the root, the wrist cameras
    # on their links; this test asserted the Steward-mounted wide_camera (front_camera) before the official-camera rule
    head, left, right = a["cameras"]
    assert [c["id"] for c in a["cameras"]] == ["head_camera", "left_camera", "right_camera"]
    assert (left["body"], right["body"]) == ("left_camera", "right_camera")
    assert all((c["width"], c["height"], c["fovy"]) == (320, 240, 37.0) for c in (left, right))
    kin = a["kinematics"]
    assert set(kin["groups"]) == {"L", "R"} and kin["groups"]["L"]["fingers"] == ["g1", "g2"]
    assert kin["joints"]["g2"]["mimic"]["joint"] == "g1"
    assert ["l1", "l2"] in kin["collisionExclude"]["pairs"] and ["l1", "l4"] not in kin["collisionExclude"]["pairs"]
    assert head["body"] == "footprint" and head["mount"]["p"] == pytest.approx([0.1, 0.0, 1.2])
    assert head["mount"]["q"] == pytest.approx([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0], abs=1e-6)  # x forward = down
    assert (head["width"], head["height"], head["fovy"]) == (320, 240, 37.0)


def test_the_fixed_root_cannot_turn_and_parks_at_its_home_grasp_point(setup):
    """RoboTwin never moves the aloha root and no joint turns its arms' plane: the profile says so (fixedRoot,
    fixedHeading), the planner and the skills keep the root and its heading, and the held lifts come from the arm's own
    reachable set while the working posture stays the solved deploy tip."""
    profile = load_profile(GENERATED_DIR / f"{BODY}.yaml")
    assert profile["base"]["fixedRoot"] is True and profile["base"]["fixedHeading"] is True
    assert set(profile["arms"][0]["home_tcp"]) >= {"reach", "lift", "joints"}
    cfg, arm = setup.config, setup.arm
    assert cfg.esim.fixed_heading and cfg.motion.fixed_heading
    assert cfg.motion.fixed_heading_capture == cfg.esim.capture_radius
    assert (cfg.motion.working_lift, cfg.motion.working_reach) == (arm.config.working_lift, arm.config.working_reach)
    assert cfg.motion.held_lifts and all(arm.reachable(h, r) for r, lifts in cfg.motion.held_lifts for h in lifts)
