#!/usr/bin/env python3
"""Offline unit & integration tests for Steward Universal Lite Real2Sim HTTP RobotPort bridge."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
import _gl_bootstrap  # noqa: E402, F401

import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from urllib.error import HTTPError  # noqa: E402
from urllib.request import Request, urlopen  # noqa: E402

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO_TESTS_DIR = Path(__file__).resolve().parent
PKG_SRC_DIR = REPO_TESTS_DIR.parent / "src"
if str(PKG_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_SRC_DIR))

from real2sim.control.universal_lite_bridge import (  # noqa: E402
    MJ_TO_OPENCV,
    STEWARD_TO_OPENCV,
    Real2SimLitePortBackend,
    Real2SimLitePortServer,
    generate_steward_profile_for_scene,
    load_scene_with_wrist_camera,
)
from real2sim.scene.mobile_robot_assets import build_mobile_panda_standalone_scene  # noqa: E402


def _find_steward_src() -> Path | None:
    env_override = os.environ.get("STEWARD_SRC", "").strip()
    if env_override:
        p = Path(env_override)
        if (p / "steward" / "ego" / "lite_port_motion.py").is_file():
            return p
    # Sibling checkout relative to workspace parent without hardcoding any user path
    try:
        cand = Path(__file__).resolve().parents[3] / "steward_rsi" / "robocasa_pr_1222" / "repo" / "steward" / "src"
        if (cand / "steward" / "ego" / "lite_port_motion.py").is_file():
            return cand
    except IndexError:
        pass
    return None


def _require_steward_src(tc: unittest.TestCase) -> Path:
    steward_src = _find_steward_src()
    require = os.environ.get("REAL2SIM_REQUIRE_STEWARD_INTEROP", "").strip().lower() in ("1", "true", "yes")
    if steward_src is None:
        msg = "Steward Universal Lite checkout not found (set STEWARD_SRC; set REAL2SIM_REQUIRE_STEWARD_INTEROP=1 to enforce)"
        if require:
            tc.fail(msg)
        tc.skipTest(msg)
    expected_commit = os.environ.get("REAL2SIM_EXPECTED_STEWARD_COMMIT", "").strip()
    if expected_commit:
        repo_dir = steward_src.parent
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        tc.assertEqual(
            head.returncode,
            0,
            f"REAL2SIM_EXPECTED_STEWARD_COMMIT={expected_commit!r} set, but git rev-parse HEAD failed "
            f"for {repo_dir}: {head.stderr.strip()}",
        )
        head_sha = head.stdout.strip()
        anc = subprocess.run(
            ["git", "-C", str(repo_dir), "merge-base", "--is-ancestor", expected_commit, head_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        tc.assertTrue(
            head_sha.startswith(expected_commit) or anc.returncode == 0,
            f"Steward checkout HEAD {head_sha} does not include expected commit {expected_commit}",
        )
    return steward_src


# ---------------------------------------------------------------------------
# Synthetic MuJoCo XML fixtures (self-contained, fast, realistic kinematics)
# ---------------------------------------------------------------------------
SYNTH_LIBERO_FRANKA_XML = """
<mujoco model="synth_libero_franka">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint armature="0.05" damping="1.0"/>
  </default>
  <worldbody>
    <light pos="0.5 0.0 2.2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.82 0.84 0.86 1"/>
    <camera name="main_cam" pos="1.10 0.20 1.20" xyaxes="-0.20 0.98 0.0 -0.45 -0.09 0.89" fovy="50"/>
    <body name="table" pos="0.45 0.0 0.35">
      <geom name="table_top" type="box" size="0.40 0.45 0.04" pos="0 0 0.15" rgba="0.65 0.50 0.35 1"/>
    </body>
    <body name="secret_target_block" pos="0.45 0.05 0.565">
      <freejoint name="secret_target_free"/>
      <geom name="secret_target_geom" type="box" size="0.025 0.025 0.025" mass="0.08" rgba="0.9 0.2 0.2 1"/>
    </body>
    <body name="robot0_base" pos="0.05 -0.05 0.54">
      <geom name="base_ped" type="cylinder" size="0.06 0.04" rgba="0.3 0.3 0.35 1"/>
      <body name="robot0_link0" pos="0 0 0.04">
        <body name="robot0_link1" pos="0 0 0.12">
          <joint name="robot0_joint1" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.14" size="0.03" mass="0.8" rgba="0.9 0.9 0.9 1"/>
          <body name="robot0_link2" pos="0 0 0.14">
            <joint name="robot0_joint2" type="hinge" axis="0 1 0" range="-1.76 1.76"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.24" size="0.028" mass="0.8" rgba="0.9 0.9 0.9 1"/>
            <body name="robot0_link3" pos="0 0 0.24">
              <joint name="robot0_joint3" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.10" size="0.026" mass="0.6" rgba="0.9 0.9 0.9 1"/>
              <body name="robot0_link4" pos="0 0 0.10">
                <joint name="robot0_joint4" type="hinge" axis="0 -1 0" range="-3.07 -0.07"/>
                <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.024" mass="0.6" rgba="0.9 0.9 0.9 1"/>
                <body name="robot0_link5" pos="0.26 0 0">
                  <joint name="robot0_joint5" type="hinge" axis="1 0 0" range="-2.89 2.89"/>
                  <geom type="capsule" fromto="0 0 0 0.08 0 0" size="0.022" mass="0.4" rgba="0.9 0.9 0.9 1"/>
                  <body name="robot0_link6" pos="0.08 0 0">
                    <joint name="robot0_joint6" type="hinge" axis="0 1 0" range="-0.02 3.75"/>
                    <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.02" mass="0.4" rgba="0.9 0.9 0.9 1"/>
                    <body name="robot0_link7" pos="0 0 -0.08">
                      <joint name="robot0_joint7" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                      <body name="arm_hand" pos="0 0 -0.02">
                        <geom name="hand_col" type="box" size="0.03 0.05 0.02" mass="0.3" rgba="0.2 0.2 0.25 1"/>
                        <site name="gripper0_grip_site" pos="0 0 -0.07" quat="0 0.70710678 0.70710678 0" size="0.006"/>
                        <body name="gripper0_leftfinger" pos="0 0.03 -0.045">
                          <joint name="gripper0_finger_joint1" type="slide" axis="0 1 0" range="0.0 0.04"/>
                          <geom name="left_finger_col" type="box" size="0.01 0.008 0.03" mass="0.05" rgba="0.15 0.15 0.2 1"/>
                        </body>
                        <body name="gripper0_rightfinger" pos="0 -0.03 -0.045">
                          <joint name="gripper0_finger_joint2" type="slide" axis="0 -1 0" range="0.0 0.04"/>
                          <geom name="right_finger_col" type="box" size="0.01 0.008 0.03" mass="0.05" rgba="0.15 0.15 0.2 1"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="robot0_joint1" kp="200" kv="20" ctrlrange="-2.89 2.89"/>
    <position name="a2" joint="robot0_joint2" kp="200" kv="20" ctrlrange="-1.76 1.76"/>
    <position name="a3" joint="robot0_joint3" kp="200" kv="20" ctrlrange="-2.89 2.89"/>
    <position name="a4" joint="robot0_joint4" kp="200" kv="20" ctrlrange="-3.07 -0.07"/>
    <position name="a5" joint="robot0_joint5" kp="150" kv="15" ctrlrange="-2.89 2.89"/>
    <position name="a6" joint="robot0_joint6" kp="150" kv="15" ctrlrange="-0.02 3.75"/>
    <position name="a7" joint="robot0_joint7" kp="120" kv="12" ctrlrange="-2.89 2.89"/>
    <position name="grip_l" joint="gripper0_finger_joint1" kp="80" kv="8" ctrlrange="0.0 0.04"/>
    <position name="grip_r" joint="gripper0_finger_joint2" kp="80" kv="8" ctrlrange="0.0 0.04"/>
  </actuator>
  <keyframe>
    <key name="arm_home" qpos="0.45 0.05 0.565 1 0 0 0  0.0 0.25 0.0 -0.90 0.0 0.55 0.0  0.035 0.035"
         ctrl="0.0 0.25 0.0 -0.90 0.0 0.55 0.0 0.035 0.035"/>
  </keyframe>
</mujoco>
"""


SYNTH_ROBOTWIN_DUAL_XML = """
<mujoco model="synth_robotwin_dual">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint armature="0.05" damping="1.0"/>
  </default>
  <worldbody>
    <light pos="0.3 0.0 2.0" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <camera name="head_camera" pos="0.90 0.0 1.45" xyaxes="0 1 0 -0.60 0 0.80" fovy="45"/>
    <geom name="table_box" type="box" pos="0.40 0.0 0.65" size="0.35 0.55 0.04" rgba="0.6 0.55 0.5 1"/>
    <body name="secret_cup" pos="0.40 0.15 0.72">
      <freejoint/>
      <geom type="cylinder" size="0.03 0.03" mass="0.05" rgba="0.2 0.5 0.9 1"/>
    </body>

    <body name="fl_base_link" pos="0.10 0.28 0.70">
      <geom type="cylinder" size="0.04 0.03" rgba="0.2 0.2 0.2 1"/>
      <body name="fl_link1" pos="0 0 0.06">
        <joint name="fl_joint1" type="hinge" axis="0 0 1" range="-2.6 2.6"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.10" size="0.022" mass="0.4"/>
        <body name="fl_link2" pos="0 0 0.10">
          <joint name="fl_joint2" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
          <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.02" mass="0.4"/>
          <body name="fl_link3" pos="0.22 0 0">
            <joint name="fl_joint3" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
            <geom type="capsule" fromto="0 0 0 0.20 0 0" size="0.018" mass="0.3"/>
            <body name="fl_link4" pos="0.20 0 0">
              <joint name="fl_joint4" type="hinge" axis="1 0 0" range="-2.6 2.6"/>
              <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.016" mass="0.2"/>
              <body name="fl_link5" pos="0.05 0 0">
                <joint name="fl_joint5" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
                <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.015" mass="0.15"/>
                <body name="fl_link6" pos="0.05 0 0">
                  <joint name="fl_joint6" type="hinge" axis="1 0 0" range="-2.6 2.6"/>
                  <geom type="box" size="0.02 0.03 0.018" mass="0.12" rgba="0.3 0.3 0.35 1"/>
                  <site name="fl_grip_site" pos="0.06 0 0" size="0.005"/>
                  <body name="fl_finger1" pos="0.04 0.02 0">
                    <joint name="fl_joint7" type="slide" axis="0 1 0" range="0.0 0.045"/>
                    <geom type="box" size="0.025 0.006 0.008" mass="0.03"/>
                  </body>
                  <body name="fl_finger2" pos="0.04 -0.02 0">
                    <joint name="fl_joint8" type="slide" axis="0 -1 0" range="0.0 0.045"/>
                    <geom type="box" size="0.025 0.006 0.008" mass="0.03"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="fr_base_link" pos="0.10 -0.28 0.70">
      <geom type="cylinder" size="0.04 0.03" rgba="0.2 0.2 0.2 1"/>
      <body name="fr_link1" pos="0 0 0.06">
        <joint name="fr_joint1" type="hinge" axis="0 0 1" range="-2.6 2.6"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.10" size="0.022" mass="0.4"/>
        <body name="fr_link2" pos="0 0 0.10">
          <joint name="fr_joint2" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
          <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.02" mass="0.4"/>
          <body name="fr_link3" pos="0.22 0 0">
            <joint name="fr_joint3" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
            <geom type="capsule" fromto="0 0 0 0.20 0 0" size="0.018" mass="0.3"/>
            <body name="fr_link4" pos="0.20 0 0">
              <joint name="fr_joint4" type="hinge" axis="1 0 0" range="-2.6 2.6"/>
              <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.016" mass="0.2"/>
              <body name="fr_link5" pos="0.05 0 0">
                <joint name="fr_joint5" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
                <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.015" mass="0.15"/>
                <body name="fr_link6" pos="0.05 0 0">
                  <joint name="fr_joint6" type="hinge" axis="1 0 0" range="-2.6 2.6"/>
                  <geom type="box" size="0.02 0.03 0.018" mass="0.12" rgba="0.3 0.3 0.35 1"/>
                  <site name="fr_grip_site" pos="0.06 0 0" size="0.005"/>
                  <body name="fr_finger1" pos="0.04 0.02 0">
                    <joint name="fr_joint7" type="slide" axis="0 1 0" range="0.0 0.045"/>
                    <geom type="box" size="0.025 0.006 0.008" mass="0.03"/>
                  </body>
                  <body name="fr_finger2" pos="0.04 -0.02 0">
                    <joint name="fr_joint8" type="slide" axis="0 -1 0" range="0.0 0.045"/>
                    <geom type="box" size="0.025 0.006 0.008" mass="0.03"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="fl_a1" joint="fl_joint1" kp="150" kv="15" ctrlrange="-2.6 2.6"/>
    <position name="fl_a2" joint="fl_joint2" kp="150" kv="15" ctrlrange="-1.8 1.8"/>
    <position name="fl_a3" joint="fl_joint3" kp="150" kv="15" ctrlrange="-2.0 2.0"/>
    <position name="fl_a4" joint="fl_joint4" kp="100" kv="10" ctrlrange="-2.6 2.6"/>
    <position name="fl_a5" joint="fl_joint5" kp="100" kv="10" ctrlrange="-1.8 1.8"/>
    <position name="fl_a6" joint="fl_joint6" kp="80" kv="8" ctrlrange="-2.6 2.6"/>
    <position name="fl_grip1" joint="fl_joint7" kp="60" kv="6" ctrlrange="0.0 0.045"/>
    <position name="fl_grip2" joint="fl_joint8" kp="60" kv="6" ctrlrange="0.0 0.045"/>
    <position name="fr_a1" joint="fr_joint1" kp="150" kv="15" ctrlrange="-2.6 2.6"/>
    <position name="fr_a2" joint="fr_joint2" kp="150" kv="15" ctrlrange="-1.8 1.8"/>
    <position name="fr_a3" joint="fr_joint3" kp="150" kv="15" ctrlrange="-2.0 2.0"/>
    <position name="fr_a4" joint="fr_joint4" kp="100" kv="10" ctrlrange="-2.6 2.6"/>
    <position name="fr_a5" joint="fr_joint5" kp="100" kv="10" ctrlrange="-1.8 1.8"/>
    <position name="fr_a6" joint="fr_joint6" kp="80" kv="8" ctrlrange="-2.6 2.6"/>
    <position name="fr_grip1" joint="fr_joint7" kp="60" kv="6" ctrlrange="0.0 0.045"/>
    <position name="fr_grip2" joint="fr_joint8" kp="60" kv="6" ctrlrange="0.0 0.045"/>
  </actuator>
</mujoco>
"""


SYNTH_ROBOCASA_MOBILE_XML = """
<mujoco model="synth_robocasa_mobile_panda">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint armature="0.05" damping="1.0"/>
  </default>
  <worldbody>
    <light pos="0.6 0.0 2.6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.80 0.82 0.85 1"/>
    <geom name="counter_top" type="box" pos="0.60 0.0 0.45" size="0.35 0.65 0.45" rgba="0.72 0.66 0.58 1"/>
    <body name="secret_mug" pos="0.45 0.0 0.935">
      <freejoint/>
      <geom name="secret_mug_geom" type="box" size="0.035 0.035 0.035" mass="0.15" rgba="0.1 0.7 0.3 1"/>
    </body>

    <body name="mobilebase0_base" pos="0.0 0.0 0.0">
      <joint name="mobilebase0_joint_mobile_x" type="slide" axis="1 0 0" pos="-0.21 0 0" range="-3.0 3.0"/>
      <joint name="mobilebase0_joint_mobile_y" type="slide" axis="0 1 0" pos="-0.21 0 0" range="-3.0 3.0"/>
      <joint name="mobilebase0_joint_mobile_yaw" type="hinge" axis="0 0 1" pos="-0.21 0 0" range="-3.14159 3.14159"/>
      <geom name="base_chassis" type="box" pos="-0.21 0.0 0.20" size="0.25 0.20 0.18" mass="18.0" rgba="0.25 0.28 0.32 1"/>

      <body name="mobilebase0_support" pos="0.0 0.0 0.55">
        <joint name="mobilebase0_joint_torso_height" type="slide" axis="0 0 1" range="0.0 0.34"/>
        <geom name="torso_col" type="box" pos="-0.05 0 0" size="0.10 0.10 0.16" mass="5.0" rgba="0.35 0.38 0.42 1"/>
        <camera name="robot0_agentview_left" pos="-0.45 0.35 0.95" xyaxes="-0.20 -0.98 0.0 0.50 -0.10 0.86" fovy="60"/>
        <camera name="robot0_agentview_right" pos="-0.45 -0.35 0.95" xyaxes="0.20 -0.98 0.0 0.50 0.10 0.86" fovy="60"/>

        <body name="robot0_link0" pos="0.0 0.0 0.16">
          <body name="robot0_link1" pos="0 0 0.12">
            <joint name="robot0_joint1" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.14" size="0.03" mass="0.7" rgba="0.9 0.9 0.9 1"/>
            <body name="robot0_link2" pos="0 0 0.14">
              <joint name="robot0_joint2" type="hinge" axis="0 1 0" range="-1.76 1.76"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.24" size="0.028" mass="0.7" rgba="0.9 0.9 0.9 1"/>
              <body name="robot0_link3" pos="0 0 0.24">
                <joint name="robot0_joint3" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.10" size="0.026" mass="0.5" rgba="0.9 0.9 0.9 1"/>
                <body name="robot0_link4" pos="0 0 0.10">
                  <joint name="robot0_joint4" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
                  <geom type="capsule" fromto="0 0 0 0.28 0 0" size="0.024" mass="0.5" rgba="0.9 0.9 0.9 1"/>
                  <body name="robot0_link5" pos="0.28 0 0">
                    <joint name="robot0_joint5" type="hinge" axis="1 0 0" range="-2.89 2.89"/>
                    <geom type="capsule" fromto="0 0 0 0.08 0 0" size="0.022" mass="0.4" rgba="0.9 0.9 0.9 1"/>
                    <body name="robot0_link6" pos="0.08 0 0">
                      <joint name="robot0_joint6" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
                      <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.02" mass="0.3" rgba="0.9 0.9 0.9 1"/>
                      <body name="robot0_link7" pos="0 0 -0.08">
                        <joint name="robot0_joint7" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                        <body name="robot0_right_hand" pos="0 0 -0.02">
                          <geom name="hand_col" type="box" size="0.03 0.05 0.02" mass="0.3" rgba="0.2 0.2 0.25 1"/>
                          <camera name="robot0_eye_in_hand" pos="0.05 0 0" xyaxes="0 -1 0 1 0 0" fovy="70"/>
                          <site name="gripper0_right_grip_site" pos="0 0 -0.07" quat="0 0.70710678 0.70710678 0" size="0.006"/>
                          <body name="gripper0_right_leftfinger" pos="0 0.03 -0.045">
                            <joint name="gripper0_right_finger_joint1" type="slide" axis="0 1 0" range="0.0 0.04"/>
                            <geom name="left_finger_col" type="box" size="0.012 0.008 0.032" mass="0.06" rgba="0.15 0.15 0.2 1"/>
                          </body>
                          <body name="gripper0_right_rightfinger" pos="0 -0.03 -0.045">
                            <joint name="gripper0_right_finger_joint2" type="slide" axis="0 -1 0" range="0.0 0.04"/>
                            <geom name="right_finger_col" type="box" size="0.012 0.008 0.032" mass="0.06" rgba="0.15 0.15 0.2 1"/>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="base_x_act" joint="mobilebase0_joint_mobile_x" kp="2500" kv="250" ctrlrange="-3.0 3.0"/>
    <position name="base_y_act" joint="mobilebase0_joint_mobile_y" kp="2500" kv="250" ctrlrange="-3.0 3.0"/>
    <position name="base_yaw_act" joint="mobilebase0_joint_mobile_yaw" kp="1200" kv="120" ctrlrange="-3.14159 3.14159"/>
    <position name="torso_act" joint="mobilebase0_joint_torso_height" kp="1000" kv="100" ctrlrange="0.0 0.34"/>
    <position name="a1" joint="robot0_joint1" kp="220" kv="22" ctrlrange="-2.89 2.89"/>
    <position name="a2" joint="robot0_joint2" kp="220" kv="22" ctrlrange="-1.76 1.76"/>
    <position name="a3" joint="robot0_joint3" kp="220" kv="22" ctrlrange="-2.89 2.89"/>
    <position name="a4" joint="robot0_joint4" kp="220" kv="22" ctrlrange="-2.6 2.6"/>
    <position name="a5" joint="robot0_joint5" kp="150" kv="15" ctrlrange="-2.89 2.89"/>
    <position name="a6" joint="robot0_joint6" kp="150" kv="15" ctrlrange="-2.6 2.6"/>
    <position name="a7" joint="robot0_joint7" kp="120" kv="12" ctrlrange="-2.89 2.89"/>
    <position name="grip_l" joint="gripper0_right_finger_joint1" kp="80" kv="8" ctrlrange="0.0 0.04"/>
    <position name="grip_r" joint="gripper0_right_finger_joint2" kp="80" kv="8" ctrlrange="0.0 0.04"/>
  </actuator>
  <keyframe>
    <key name="arm_home"
         qpos="0.45 0.0 0.935 1 0 0 0  0.0 0.0 0.0  0.10  0.0 0.35 0.0 0.35 0.0 -0.70 0.0  0.035 0.035"
         ctrl="0.0 0.0 0.0 0.10  0.0 0.35 0.0 0.35 0.0 -0.70 0.0  0.035 0.035"/>
  </keyframe>
</mujoco>
"""


def _http_call(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, bytes, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=15.0) as resp:
            return int(resp.status), resp.read(), str(resp.headers.get("Content-Type", ""))
    except HTTPError as exc:
        return int(exc.code), exc.read(), str(exc.headers.get("Content-Type", ""))


def _rot_err_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.acos(tr))


class TestUniversalLiteBridge(unittest.TestCase):
    def _write_xml(self, td: Path, name: str, xml: str) -> Path:
        p = td / name
        p.write_text(xml, encoding="utf-8")
        return p

    def test_rig_profile_and_camera_alignment_all_three_groups(self) -> None:
        steward_src = _require_steward_src(self)
        if str(steward_src) not in sys.path:
            sys.path.insert(0, str(steward_src))
        from steward.assets.generated import load_profile
        from steward.ego.grid_arm import GridArm
        from steward.ego.lite_port_motion import Rig, pose as rig_pose

        fixtures = (
            ("libero", "franka_libero.xml", SYNTH_LIBERO_FRANKA_XML, True, False),
            ("robotwin", "aloha_robotwin.xml", SYNTH_ROBOTWIN_DUAL_XML, True, False),
            ("robocasa", "mobile_robocasa.xml", SYNTH_ROBOCASA_MOBILE_XML, False, False),
            ("robocasa", "shipped_mobile_panda.xml", build_mobile_panda_standalone_scene(), False, True),
        )
        max_pos_err_all = 0.0
        max_rot_err_all = 0.0

        with tempfile.TemporaryDirectory(prefix="u_lite_rig_") as td_s:
            td = Path(td_s)
            gen_dir = td / "embodiments" / "generated"
            gen_dir.mkdir(parents=True, exist_ok=True)
            prev_source = os.environ.get("STEWARD_SOURCE")
            os.environ["STEWARD_SOURCE"] = str(td)
            try:
                for expected_group, fname, xml, expect_injected_wrist, is_shipped_mobile in fixtures:
                    xml_path = self._write_xml(td, fname, xml)
                    out_dir = td / f"out_{fname[:-4]}"
                    backend = Real2SimLitePortBackend(
                        xml_path,
                        out_dir,
                        group="auto",
                        write_profile_dir=gen_dir,
                        slug=f"test_{fname[:-4]}",
                    )
                    try:
                        self.assertEqual(backend.group, expected_group)
                        if expect_injected_wrist:
                            self.assertGreater(len(backend.added_cameras), 0)
                        else:
                            self.assertEqual(backend.added_cameras, [])

                        yaml_path = gen_dir / f"{backend.body_id}.yaml"
                        self.assertTrue(yaml_path.is_file())
                        loaded = load_profile(yaml_path)
                        self.assertEqual(loaded["id"], backend.body_id)
                        if expected_group in ("libero", "robocasa"):
                            ga = GridArm(loaded)
                            self.assertGreater(ga.geometry.reach_max, ga.geometry.reach_min)
                            # Kinematics-backed 6-DoF envelope MUST reject unsupported orientations & impossible poses
                            self.assertFalse(
                                ga.reachable(lift=2.2, reach=1.0),
                                f"{fname}: GridArm falsely certified impossible pose (lift=2.2, reach=1.0)",
                            )
                            self.assertFalse(
                                ga.reachable(lift=1.8, reach=0.8),
                                f"{fname}: GridArm falsely certified unachievable tool-down pose (lift=1.8, reach=0.8)",
                            )
                            self.assertFalse(
                                ga.reachable(lift=3.0, reach=2.0),
                                f"{fname}: GridArm falsely certified extreme pose",
                            )
                            self.assertFalse(
                                bool(ga.bitmap.all()),
                                f"{fname}: GridArm bitmap must not be trivially all-True",
                            )

                        rig = Rig(backend.body_id)
                        self.assertGreaterEqual(len(rig.cams), 2)
                        if is_shipped_mobile:
                            # World-fixed recording cameras MUST NOT be falsely attached to moving mobile base
                            self.assertNotIn("main_cam", rig.cams)
                            self.assertNotIn("side_cam", rig.cams)
                            self.assertIn("robot0_agentview_left", rig.cams)
                            self.assertIn("robot0_agentview_right", rig.cams)
                            self.assertIn("robot0_eye_in_hand", rig.cams)

                        # Test alignment at initial state AND after non-trivial articulated + mobile base pose!
                        for stage in ("init", "moved"):
                            if stage == "moved":
                                if expected_group == "robocasa" and backend.info.mobile_base is not None:
                                    mb = backend.info.mobile_base
                                    backend.d.qpos[backend.m.jnt_qposadr[mb.x_joint_id]] = 0.35
                                    backend.d.qpos[backend.m.jnt_qposadr[mb.y_joint_id]] = -0.22
                                    backend.d.qpos[backend.m.jnt_qposadr[mb.yaw_joint_id]] = 0.42
                                    if mb.torso_joint_id is not None:
                                        backend.d.qpos[backend.m.jnt_qposadr[mb.torso_joint_id]] = 0.22
                                for ch in backend.info.arms.values():
                                    for idx, qa in enumerate(ch.qpos_adrs):
                                        lo, hi = float(ch.q_min[idx]), float(ch.q_max[idx])
                                        backend.d.qpos[qa] = float(np.clip(backend.d.qpos[qa] + 0.15 * ((-1) ** idx), lo + 0.05, hi - 0.05))
                                mj.mj_forward(backend.m, backend.d)

                            joints = backend.joints()
                            odom = backend.odometry()
                            for cam_id, cam_cfg in rig.cams.items():
                                T_body = rig.fk(cam_cfg["body"], joints, odom)
                                T_mount = rig_pose(cam_cfg["mount"])
                                T_cam_rig_cv = T_body @ T_mount
                                T_cam_rig_cv[:3, :3] = T_cam_rig_cv[:3, :3] @ STEWARD_TO_OPENCV

                                cid = mj.mj_name2id(backend.m, mj.mjtObj.mjOBJ_CAMERA, cam_id)
                                self.assertGreaterEqual(cid, 0)
                                p_mj = backend.d.cam_xpos[cid]
                                R_mj_cv = backend.d.cam_xmat[cid].reshape(3, 3) @ MJ_TO_OPENCV

                                pos_err = float(np.linalg.norm(T_cam_rig_cv[:3, 3] - p_mj))
                                rot_err = _rot_err_rad(T_cam_rig_cv[:3, :3], R_mj_cv)
                                max_pos_err_all = max(max_pos_err_all, pos_err)
                                max_rot_err_all = max(max_rot_err_all, rot_err)
                                self.assertLess(
                                    pos_err, 1e-6,
                                    f"{fname}/{stage}/{cam_id} pos_err={pos_err:.6e} m",
                                )
                                self.assertLess(
                                    rot_err, 1e-5,
                                    f"{fname}/{stage}/{cam_id} rot_err={rot_err:.6e} rad",
                                )

                            # Verify Rig.tip matches MuJoCo TCP to < 1e-4 m
                            if expected_group == "robotwin":
                                for side in ("L", "R"):
                                    T_tip = rig.tip(f"tcp_{side}", joints, odom)
                                    p_mj_tcp, R_mj_tcp = backend._tcp_world(side)
                                    self.assertLess(float(np.linalg.norm(T_tip[:3, 3] - p_mj_tcp)), 1e-4)
                                    self.assertLess(_rot_err_rad(T_tip[:3, :3], R_mj_tcp), 1e-3)
                                # Also exercise Steward's Rig.ik solver directly!
                                p_tgt = backend._tcp_world("L")[0] + np.array([0.0, 0.0, -0.02])
                                sol_q, sol_err = rig.ik("L", joints, p_tgt, None)
                                self.assertEqual(len(sol_q), 6)
                                self.assertLess(sol_err["position_m"], 0.005)
                            else:
                                T_tip = rig.tip("tcp", joints, odom)
                                p_mj_tcp, R_mj_tcp = backend._tcp_world("arm")
                                self.assertLess(float(np.linalg.norm(T_tip[:3, 3] - p_mj_tcp)), 1e-4)
                                self.assertLess(_rot_err_rad(T_tip[:3, :3], R_mj_tcp), 1e-3)
                    finally:
                        backend.close_renderers()
            finally:
                if prev_source is None:
                    os.environ.pop("STEWARD_SOURCE", None)
                else:
                    os.environ["STEWARD_SOURCE"] = prev_source

        self.assertLess(max_pos_err_all, 1e-4)
        self.assertLess(max_rot_err_all, 1e-3)

    def _assert_no_oracle_leak(self, payload: dict, forbidden_tokens: tuple[str, ...]) -> None:
        blob = json.dumps(payload)
        for tok in forbidden_tokens:
            self.assertNotIn(tok, blob, f"Oracle token {tok!r} leaked into RobotPort payload!")

    def _check_common_routes(self, base_url: str, forbidden: tuple[str, ...]) -> tuple[dict, dict]:
        st, raw, _ = _http_call(f"{base_url}/identity")
        self.assertEqual(st, 200)
        ident = json.loads(raw)
        self.assertEqual(ident["robotId"], "robot-1")
        self.assertIn("embodiment", ident)
        self.assertIn("joints", ident)
        self.assertIn("aliases", ident)
        self._assert_no_oracle_leak(ident, forbidden)

        for route in ("/sensors", "/sensors/proprioception"):
            st, raw, _ = _http_call(f"{base_url}{route}")
            self.assertEqual(st, 200)
            sens = json.loads(raw)
            for req_key in (
                "stamp", "episode", "odometry", "joints", "grippers", "gripper",
                "ee_contact", "steps", "horizon_steps", "remaining_steps", "done",
                "cameras", "imaging", "masks",
            ):
                self.assertIn(req_key, sens, f"{route} missing {req_key}")
            self.assertEqual(sens["imaging"], "rgbd")
            self.assertIs(sens["masks"], False)
            ec = sens["ee_contact"]
            self.assertEqual(
                set(ec.keys()),
                {
                    "net_force_n", "net_force_xyz", "grip_force_n", "in_contact",
                    "left_finger_contact", "right_finger_contact", "finger_contact_both",
                },
            )
            self._assert_no_oracle_leak(sens, forbidden)

        cam0 = sens["cameras"][0]["id"]
        st, raw, _ = _http_call(f"{base_url}/sensors/rgbd?camera={cam0}")
        self.assertEqual(st, 200)
        with np.load(io.BytesIO(raw), allow_pickle=False) as pkt:
            self.assertEqual(set(pkt.files), {"camera", "rgb", "depth", "fovy", "header"})
            self.assertEqual(str(pkt["camera"]), cam0)
            rgb = pkt["rgb"]
            depth = pkt["depth"]
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(rgb.ndim, 3)
            self.assertEqual(rgb.shape[2], 3)
            self.assertEqual(depth.dtype, np.uint16)
            self.assertEqual(depth.shape, rgb.shape[:2])
            self.assertTrue(np.any(depth > 0), f"Camera {cam0} depth had no valid positive pixels")
            hdr = json.loads(str(pkt["header"]))
            self.assertIn("ee_contact", hdr)
            self._assert_no_oracle_leak(hdr, forbidden)

        # Unknown camera -> HTTP 404
        st404, _, _ = _http_call(f"{base_url}/sensors/rgbd?camera=nonexistent_cam")
        self.assertEqual(st404, 404)

        # PNG endpoint
        st, png_bytes, ctype = _http_call(f"{base_url}/camera/rgb?camera={cam0}&width=96&height=72")
        self.assertEqual(st, 200)
        self.assertIn("image/png", ctype)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(png_bytes)) as im:
            self.assertEqual(im.size, (96, 72))

        # Kinematics endpoint
        st, raw, _ = _http_call(f"{base_url}/sensors/kinematics")
        self.assertEqual(st, 200)
        kin = json.loads(raw)
        self.assertEqual(kin["camera_axes"], "opencv_x_right_y_down_z_forward")
        self.assertIn("joint_encoders", kin)
        ref_cam = kin["reference_camera"]
        np.testing.assert_allclose(kin["views"][ref_cam]["camera_to_reference"], np.eye(4), atol=1e-9)
        self._assert_no_oracle_leak(kin, forbidden)

        # Telemetry & clock stubs
        for stub_path, body in (
            ("/telemetry", {"frame": 1}),
            ("/clock/renew", {"hold": "h1"}),
            ("/clock/release", {"hold": "h1"}),
        ):
            st, _, _ = _http_call(f"{base_url}{stub_path}", method="POST", payload=body)
            self.assertEqual(st, 200)

        return ident, sens

    def test_http_server_libero_and_replay_parity(self) -> None:
        forbidden = ("secret_target_block", "destination_xyz", "source_xyz", "eval_details", "success_now")
        with tempfile.TemporaryDirectory(prefix="u_lite_libero_") as td_s:
            td = Path(td_s)
            xml_path = self._write_xml(td, "libero.xml", SYNTH_LIBERO_FRANKA_XML)
            vis_path = td / "vision_spec.json"
            vis_path.write_text(
                json.dumps({"source_xyz": [0.45, 0.05, 0.565], "destination_xyz": [0.45, -0.15, 0.565]}),
                encoding="utf-8",
            )
            out_dir = td / "out"
            backend = Real2SimLitePortBackend(
                xml_path,
                out_dir,
                group="libero",
                vision_json=vis_path,
                instruction="Pick the red block",
                horizon_steps=12,
                image_size=(96, 96),
            )
            with Real2SimLitePortServer(backend, port=0) as srv:
                ident, sens0 = self._check_common_routes(srv.url, forbidden)
                self.assertEqual(ident["instruction"], "Pick the red block")
                self.assertIn("eye_in_hand", ident["cameras"])

                # Bad key -> HTTP 400
                st_bad, _, _ = _http_call(f"{srv.url}/command", method="POST", payload={"bogus_key": 123})
                self.assertEqual(st_bad, 400)

                # Valid 4x4 TCP + gripper latched, stepped at 20 Hz via /clock/wait
                p0, R0 = backend._tcp_world("arm")
                T_tgt = np.eye(4)
                T_tgt[:3, :3] = R0
                T_tgt[:3, 3] = p0 + np.array([0.0, 0.04, -0.04])
                st, raw, _ = _http_call(
                    f"{srv.url}/command",
                    method="POST",
                    payload={"tcp": T_tgt.tolist(), "gripper": "close"},
                )
                self.assertEqual(st, 200)
                self._assert_no_oracle_leak(json.loads(raw), forbidden)

                st, raw, _ = _http_call(f"{srv.url}/clock/wait", method="POST", payload={"seconds": 0.40})
                self.assertEqual(st, 200)
                wres = json.loads(raw)
                self.assertEqual(wres["steps"], 8)
                self._assert_no_oracle_leak(wres, forbidden)

                p1, _ = backend._tcp_world("arm")
                self.assertGreater(float(np.linalg.norm(p1 - p0)), 0.015)
                final_qpos = backend.d.qpos.copy()

                # Exceed horizon -> HTTP 409
                st, _, _ = _http_call(f"{srv.url}/clock/wait", method="POST", payload={"seconds": 0.50})
                self.assertEqual(st, 409)
                st_cmd_over, _, _ = _http_call(f"{srv.url}/command", method="POST", payload={"gripper": "open"})
                self.assertEqual(st_cmd_over, 409)

            # Verify private eval.json + student_ctrl.npz + bit-for-bit replay on original unmodified XML!
            eval_data = json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_data["steps"], 12)
            self.assertEqual(len(eval_data["eval_details"]), 1)

            ctrl_npz = out_dir / "student_ctrl.npz"
            self.assertTrue(ctrl_npz.is_file())
            with np.load(str(ctrl_npz)) as z:
                ctrl = z["ctrl"]
                dt = float(z["dt"])
            self.assertEqual(ctrl.dtype, np.float64)
            self.assertEqual(ctrl.ndim, 2)
            self.assertEqual(ctrl.shape[1], backend.m.nu)
            self.assertGreater(ctrl.shape[0], 0)
            self.assertAlmostEqual(dt, 0.002, places=6)

            # Replay first 8 control ticks (200 physics substeps) on ORIGINAL unmodified XML (without injected wrist cam)
            m_orig = mj.MjModel.from_xml_path(str(xml_path))
            d_orig = mj.MjData(m_orig)
            mj.mj_resetDataKeyframe(m_orig, d_orig, 0)
            mj.mj_forward(m_orig, d_orig)
            for row in ctrl[: 8 * backend.n_substeps]:
                d_orig.ctrl[:] = row
                mj.mj_step(m_orig, d_orig)
            np.testing.assert_allclose(d_orig.qpos, final_qpos, atol=1e-9)

    def test_http_server_robotwin_synchronous_dual_arm(self) -> None:
        forbidden = ("secret_cup", "destination_xyz", "eval_details", "success_now")
        with tempfile.TemporaryDirectory(prefix="u_lite_rt_") as td_s:
            td = Path(td_s)
            xml_path = self._write_xml(td, "robotwin.xml", SYNTH_ROBOTWIN_DUAL_XML)
            out_dir = td / "out"
            backend = Real2SimLitePortBackend(
                xml_path, out_dir, group="robotwin", horizon_steps=5, image_size=(96, 96)
            )
            with Real2SimLitePortServer(backend, port=0) as srv:
                ident, _ = self._check_common_routes(srv.url, forbidden)
                self.assertIn("L_joint1", ident["aliases"])
                self.assertIn("R_joint1", ident["aliases"])
                self.assertIn("left_wrist_cam", ident["cameras"])
                self.assertIn("right_wrist_cam", ident["cameras"])

                # Bad key & non-zero base move -> HTTP 400
                self.assertEqual(_http_call(f"{srv.url}/command", "POST", {"tcp": [0, 0, 0]})[0], 400)
                self.assertEqual(_http_call(f"{srv.url}/command", "POST", {"base": [0.2, 0.0, 0.0]})[0], 400)

                # Synchronous joint + gripper transition using both L_/R_ and fl_/fr_ names
                st, raw, _ = _http_call(
                    f"{srv.url}/command",
                    method="POST",
                    payload={
                        "joints": {"L_joint1": 0.25, "fr_joint2": -0.20},
                        "gripper": {"L": "close", "R": "open"},
                    },
                )
                self.assertEqual(st, 200)
                res = json.loads(raw)
                self.assertTrue(res["ok"])
                self.assertGreater(res["simSteps"], 50)
                self.assertEqual(res["steps"], 1)

                st_s, raw_s, _ = _http_call(f"{srv.url}/sensors/proprioception")
                self.assertEqual(st_s, 200)
                prop = json.loads(raw_s)
                self.assertGreater(abs(prop["joints"]["fl_joint1"]), 0.15)
                self.assertGreater(abs(prop["joints"]["fr_joint2"]), 0.10)

            with np.load(str(out_dir / "student_ctrl.npz")) as z:
                self.assertGreater(z["ctrl"].shape[0], 50)

    def test_http_server_robocasa_mobile_6dof_hold_and_ee_contact(self) -> None:
        forbidden = ("secret_mug", "destination_xyz", "eval_details", "success_now")
        with tempfile.TemporaryDirectory(prefix="u_lite_rc_") as td_s:
            td = Path(td_s)
            xml_path = self._write_xml(td, "robocasa.xml", SYNTH_ROBOCASA_MOBILE_XML)
            out_dir = td / "out"
            backend = Real2SimLitePortBackend(
                xml_path, out_dir, group="robocasa", horizon_steps=80, image_size=(96, 96)
            )
            with Real2SimLitePortServer(backend, port=0) as srv:
                ident, sens0 = self._check_common_routes(srv.url, forbidden)
                self.assertEqual(ident["tcpControl"], "absolute")
                for vk in ("lift", "reach", "wrist_yaw", "wrist_pitch", "wrist_roll"):
                    self.assertIn(vk, sens0["joints"])

                # Bad key -> HTTP 400
                self.assertEqual(_http_call(f"{srv.url}/command", "POST", {"unknown_field": 1})[0], 400)

                # 1. Mobile base drive
                x0, y0, yaw0 = backend.base_pose()
                st, raw, _ = _http_call(
                    f"{srv.url}/command", "POST", {"base": [x0 - 0.10, y0 + 0.08, yaw0 + 0.15]}
                )
                self.assertEqual(st, 200)
                st, _, _ = _http_call(f"{srv.url}/clock/wait", "POST", {"seconds": 0.45})
                self.assertEqual(st, 200)
                x1, y1, yaw1 = backend.base_pose()
                self.assertGreater(math.hypot(x1 - x0, y1 - y0), 0.05)
                self.assertGreater(abs(yaw1 - yaw0), 0.05)

                # 2. Hold all -> immediately clears active targets
                st, raw, _ = _http_call(f"{srv.url}/command", "POST", {"hold": "all"})
                self.assertEqual(st, 200)
                hres = json.loads(raw)
                self.assertTrue(hres["ok"])
                self.assertEqual(hres["held"], "all")
                self.assertEqual(hres["gripper_steps_consumed"], 0)
                self.assertIsNone(backend.base_goal)
                self.assertIsNone(backend.arm_goal)

                # 3. 6-DoF SE(3) TCP command in base frame + gripper close with keep_arm=True
                st_p, raw_p, _ = _http_call(f"{srv.url}/sensors/proprioception")
                self.assertEqual(st_p, 200)
                tcp_b = json.loads(raw_p)["tcpInBase"]
                tgt_p = [tcp_b["p"][0] + 0.03, tcp_b["p"][1], tcp_b["p"][2] - 0.04]
                st, raw, _ = _http_call(
                    f"{srv.url}/command",
                    "POST",
                    {
                        "tcp": {
                            "action": "move_tcp",
                            "frame": "base",
                            "position": tgt_p,
                            "orientation": tcp_b["q"],
                        }
                    },
                )
                self.assertEqual(st, 200)
                st, _, _ = _http_call(f"{srv.url}/clock/wait", "POST", {"seconds": 0.30})
                self.assertEqual(st, 200)

                # Gripper close with keep_arm=True preserves active arm_goal & consumes settle ticks
                st, raw, _ = _http_call(
                    f"{srv.url}/command", "POST", {"gripper": "close", "keep_arm": True}
                )
                self.assertEqual(st, 200)
                gres = json.loads(raw)
                self.assertGreater(gres["gripper_steps_consumed"], 0)
                self.assertIsNotNone(backend.arm_goal)

                # 3b. Planar joints command (lift, reach) on robocasa
                st_pl, raw_pl, _ = _http_call(
                    f"{srv.url}/command",
                    "POST",
                    {"joints": {"lift": float(sens0["joints"]["lift"]) - 0.02, "reach": float(sens0["joints"]["reach"]) + 0.02}},
                )
                self.assertEqual(st_pl, 200)
                self.assertTrue(json.loads(raw_pl)["ok"])
                st_pw, _, _ = _http_call(f"{srv.url}/clock/wait", "POST", {"seconds": 0.20})
                self.assertEqual(st_pw, 200)

                # 4. Physical contact test: drive TCP downward onto the rigid counter_top (z = 0.90)
                # Return base toward counter first so hand reaches cleanly over counter_top (x in [0.25, 0.95])
                _http_call(f"{srv.url}/command", "POST", {"base": [x0, y0, 0.0]})
                _http_call(f"{srv.url}/clock/wait", "POST", {"seconds": 0.45})
                st_p2, raw_p2, _ = _http_call(f"{srv.url}/sensors/proprioception")
                tcp_b2 = json.loads(raw_p2)["tcpInBase"]
                # Command TCP below counter surface (counter top is at z=0.90) to force physical contact
                _http_call(
                    f"{srv.url}/command",
                    "POST",
                    {
                        "tcp": {
                            "action": "move_tcp",
                            "frame": "base",
                            "position": [0.45 + 0.21, 0.0, 0.85],
                            "orientation": tcp_b2["q"],
                        }
                    },
                )
                max_force_n = 0.0
                saw_contact = False
                for _ in range(8):
                    st_w, _, _ = _http_call(f"{srv.url}/clock/wait", "POST", {"seconds": 0.10})
                    if st_w != 200:
                        break
                    _, raw_c, _ = _http_call(f"{srv.url}/sensors/proprioception")
                    ec = json.loads(raw_c)["ee_contact"]
                    max_force_n = max(max_force_n, float(ec["net_force_n"]))
                    if ec["in_contact"]:
                        saw_contact = True
                        break
                self.assertGreater(max_force_n, 0.5, f"Expected nonzero physical contact force, got {max_force_n}")
                self.assertTrue(saw_contact)

            ctrl_npz = out_dir / "student_ctrl.npz"
            self.assertTrue(ctrl_npz.is_file())
            with np.load(str(ctrl_npz)) as z:
                self.assertGreater(z["ctrl"].shape[0], 0)
                self.assertEqual(z["ctrl"].shape[1], backend.m.nu)

    def test_steward_universal_lite_runtime_end_to_end(self) -> None:
        """Verify unmodified Steward UniversalLiteRuntime drives Real2SimLitePortServer across all 3 groups."""
        steward_src = _require_steward_src(self)
        if str(steward_src) not in sys.path:
            sys.path.insert(0, str(steward_src))

        prev_env = {
            k: os.environ.get(k)
            for k in ("STEWARD_SOURCE", "STEWARD_EGO_ENGINE", "STEWARD_ASSEMBLY_PROFILE", "STEWARD_RUNTIME_PLUGINS")
        }
        os.environ["STEWARD_EGO_ENGINE"] = "universal_lite"
        os.environ["STEWARD_ASSEMBLY_PROFILE"] = "off"
        os.environ["STEWARD_RUNTIME_PLUGINS"] = "1"

        import steward.assets.generated as sgen
        import steward.embodiments as semb
        from steward.ego.universal_lite import UniversalLiteRuntime
        from steward.ego.universal_runtime import DirectRobotLink

        prev_gen_dir = sgen.GENERATED_DIR
        added_ids: list[str] = []
        with tempfile.TemporaryDirectory(prefix="u_lite_e2e_") as td_s:
            td = Path(td_s)
            gen_dir = td / "embodiments" / "generated"
            gen_dir.mkdir(parents=True, exist_ok=True)
            os.environ["STEWARD_SOURCE"] = str(td)
            sgen.GENERATED_DIR = gen_dir
            try:
                for grp, fname, xml in (
                    ("libero", "e2e_libero.xml", SYNTH_LIBERO_FRANKA_XML),
                    ("robotwin", "e2e_robotwin.xml", SYNTH_ROBOTWIN_DUAL_XML),
                    ("robocasa", "e2e_robocasa.xml", SYNTH_ROBOCASA_MOBILE_XML),
                ):
                    xp = self._write_xml(td, fname, xml)
                    backend = Real2SimLitePortBackend(
                        xp, td / f"port_{grp}", group=grp, write_profile_dir=gen_dir, slug=f"e2e_{grp}", image_size=(96, 96)
                    )
                    semb.EMBODIMENTS[backend.body_id] = {
                        "label": backend.profile["display"],
                        "description": backend.profile["display"],
                        "profile": f"generated/{backend.body_id}.yaml",
                        "ego": "ego",
                        "runs_mission": False,
                        "skills": True,
                        "generated": True,
                    }
                    added_ids.append(backend.body_id)
                    with Real2SimLitePortServer(backend, port=0) as srv:
                        rt = UniversalLiteRuntime(DirectRobotLink(srv.url), body=backend.body_id, out_dir=td / f"ego_{grp}")
                        try:
                            rt.cells.sam_cells = 1
                            summ = rt.summary()
                            self.assertEqual(summ["engine"], "universal_lite")

                            frame, rob = rt.cells.frame()
                            cam_id = str(frame["camera"])
                            cid = mj.mj_name2id(backend.m, mj.mjtObj.mjOBJ_CAMERA, cam_id)
                            T_mj = np.eye(4)
                            T_mj[:3, :3] = backend.d.cam_xmat[cid].reshape(3, 3) @ MJ_TO_OPENCV
                            T_mj[:3, 3] = backend.d.cam_xpos[cid]
                            T_est = frame["T_odom_camera"]
                            self.assertLess(float(np.linalg.norm(T_est[:3, 3] - T_mj[:3, 3])), 1e-4)
                            self.assertLess(_rot_err_rad(T_est[:3, :3], T_mj[:3, :3]), 1e-3)

                            if grp == "libero":
                                p_cur = rob["tcp"]["p"]
                                wp = {"tcp": {"p": [p_cur[0], p_cur[1] + 0.02, p_cur[2] - 0.02], "q": rob["tcp"]["q"]}, "ticks": 16}
                            elif grp == "robocasa":
                                p_cur = rob["tcp"]["p"]
                                wp = {"tcp": {"p": [p_cur[0] + 0.02, p_cur[1], p_cur[2] - 0.02], "q": rob["tcp"]["q"]}, "ticks": 16}
                            else:
                                p_cur = rob["tcp_left"]["p"]
                                wp = {"tcp_left": [p_cur[0], p_cur[1], p_cur[2] - 0.02], "gripper_left": "close"}

                            rcpt = rt.predict("move_arms", {"waypoints": [wp]})
                            self.assertTrue(rcpt["feasible"], f"{grp} predict failed: {rcpt}")
                            job = rt.run(rcpt["id"])
                            done_job = rt.wait(job["id"], timeout=30.0)
                            self.assertEqual(done_job["state"], "succeeded", f"{grp} job failed: {done_job}")
                            if grp in ("libero", "robocasa"):
                                self.assertIn("waypoint 0 arrived", done_job["log"])
                        finally:
                            rt.stop()
            finally:
                sgen.GENERATED_DIR = prev_gen_dir
                for bid in added_ids:
                    semb.EMBODIMENTS.pop(bid, None)
                for k, v in prev_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_rejected_commands_do_not_mutate_control_state(self) -> None:
        """Atomic validation guard: invalid gripper/fields must never latch arm_goal or base_goal."""
        with tempfile.TemporaryDirectory(prefix="u_lite_atomic_") as td_s:
            td = Path(td_s)

            # 1. Libero: valid 4x4 TCP + invalid gripper must leave arm_goal untouched
            xp_lib = self._write_xml(td, "lib.xml", SYNTH_LIBERO_FRANKA_XML)
            b_lib = Real2SimLitePortBackend(xp_lib, td / "out_lib", group="libero", image_size=(64, 64))
            try:
                with Real2SimLitePortServer(b_lib, port=0) as srv:
                    self.assertIsNone(b_lib.arm_goal)
                    T_bad = np.eye(4, dtype=np.float64)
                    T_bad[:3, 3] = [0.40, 0.05, 0.70]
                    st, _, _ = _http_call(
                        f"{srv.url}/command", "POST", {"tcp": T_bad.tolist(), "gripper": "not_a_state"}
                    )
                    self.assertEqual(st, 400)
                    self.assertIsNone(b_lib.arm_goal)
                    self.assertIsNone(b_lib.closed)
            finally:
                b_lib.close_renderers()

            # 2. RoboCasa: valid base + tcp + invalid gripper must leave base_goal, arm_goal, closed untouched
            xp_rc = self._write_xml(td, "rc.xml", SYNTH_ROBOCASA_MOBILE_XML)
            b_rc = Real2SimLitePortBackend(xp_rc, td / "out_rc", group="robocasa", image_size=(64, 64))
            try:
                with Real2SimLitePortServer(b_rc, port=0) as srv:
                    self.assertIsNone(b_rc.arm_goal)
                    self.assertIsNone(b_rc.base_goal)
                    st, _, _ = _http_call(
                        f"{srv.url}/command",
                        "POST",
                        {
                            "base": [0.25, -0.10, 0.15],
                            "tcp": {
                                "action": "move_tcp",
                                "frame": "base",
                                "position": [0.45, 0.0, 1.0],
                                "orientation": [1.0, 0.0, 0.0, 0.0],
                            },
                            "gripper": "invalid_grip",
                        },
                    )
                    self.assertEqual(st, 400)
                    self.assertIsNone(b_rc.arm_goal)
                    self.assertIsNone(b_rc.base_goal)
                    self.assertIsNone(b_rc.closed)
                    self.assertEqual(b_rc.arm_cmd, {})
            finally:
                b_rc.close_renderers()

            # 3. RoboTwin: valid joints + invalid gripper must leave qpos and closed_sides untouched
            xp_rt = self._write_xml(td, "rt.xml", SYNTH_ROBOTWIN_DUAL_XML)
            b_rt = Real2SimLitePortBackend(xp_rt, td / "out_rt", group="robotwin", image_size=(64, 64))
            try:
                with Real2SimLitePortServer(b_rt, port=0) as srv:
                    q_before = b_rt.d.qpos.copy()
                    st, _, _ = _http_call(
                        f"{srv.url}/command",
                        "POST",
                        {"joints": {"L_joint1": 0.35}, "gripper": {"left": "invalid_grip"}},
                    )
                    self.assertEqual(st, 400)
                    self.assertTrue(np.allclose(b_rt.d.qpos, q_before))
                    self.assertEqual(b_rt.closed_sides, {"L": None, "R": None})
            finally:
                b_rt.close_renderers()

    def test_cli_serve_lite_selects_headless_osmesa_and_serves_rgbd(self) -> None:
        """Verify documented CLI entrypoint configures OSMesa before MuJoCo import when GL env is unset."""
        with tempfile.TemporaryDirectory(prefix="u_lite_cli_") as td_s:
            td = Path(td_s)
            xp = self._write_xml(td, "cli_mobile.xml", build_mobile_panda_standalone_scene())
            out_dir = td / "cli_out"
            env = {k: v for k, v in os.environ.items() if k not in ("MUJOCO_GL", "DISPLAY", "WAYLAND_DISPLAY", "LD_PRELOAD")}
            env["PYTHONPATH"] = str(PKG_SRC_DIR)

            # 1. Importing real2sim.cli with MUJOCO_GL unset on Linux must select osmesa (not glfw)
            probe = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import os, real2sim.cli, mujoco.gl_context as glc; "
                    "print('GL=' + os.environ.get('MUJOCO_GL', '')); "
                    "print('MOD=' + glc.GLContext.__module__)",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(probe.returncode, 0, f"CLI import probe failed: {probe.stderr}")
            lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 2, f"Unexpected probe output: {probe.stdout!r}")
            if sys.platform == "linux":
                self.assertEqual(lines[0], "GL=osmesa")
                self.assertIn("osmesa", lines[1])

            # 2. Launch `python -m real2sim.cli serve-lite` headlessly and fetch live RGB-D frame
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "real2sim.cli",
                    "serve-lite",
                    "--scene-xml",
                    str(xp),
                    "--out",
                    str(out_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--group",
                    "robocasa",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline().strip()
                if not line:
                    err_txt = proc.stderr.read() if proc.stderr else ""
                    self.fail(f"CLI serve-lite failed to print banner: stderr={err_txt}")
                m_url = re.search(r"http://127\.0\.0\.1:\d+", line)
                self.assertIsNotNone(m_url, f"Could not parse server URL from banner: {line!r}")
                url = m_url.group(0)
                st_i, raw_i, _ = _http_call(f"{url}/identity")
                self.assertEqual(st_i, 200)
                ident = json.loads(raw_i)
                self.assertNotIn("main_cam", ident["cameras"])
                self.assertIn("robot0_agentview_left", ident["cameras"])

                st_rgb, raw_rgb, ctype_rgb = _http_call(f"{url}/camera/rgb?camera=robot0_agentview_left")
                self.assertEqual(st_rgb, 200, f"RGB failed over CLI serve-lite: {raw_rgb[:200]!r}")
                self.assertIn("image/png", ctype_rgb)
                im = Image.open(io.BytesIO(raw_rgb))
                self.assertEqual(im.size, (256, 256))

                st_rgbd, raw_rgbd, ctype_rgbd = _http_call(f"{url}/sensors/rgbd?camera=robot0_agentview_left")
                self.assertEqual(st_rgbd, 200, f"RGB-D failed over CLI serve-lite: {raw_rgbd[:200]!r}")
                self.assertIn("application/octet-stream", ctype_rgbd)
                self.assertGreater(len(raw_rgbd), 1000)

                # Step physics for 0.10s over HTTP so student_ctrl.npz records real control frames
                st_w, _, _ = _http_call(f"{url}/clock/wait", "POST", {"seconds": 0.10})
                self.assertEqual(st_w, 200)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

            # 3. Documented CLI round-trip: verify student_ctrl.npz WITHOUT --keyframe must auto-resolve `home`
            ctrl_npz = out_dir / "student_ctrl.npz"
            self.assertTrue(ctrl_npz.is_file(), "CLI serve-lite did not write student_ctrl.npz on shutdown")
            with np.load(str(ctrl_npz), allow_pickle=False) as z:
                self.assertEqual(str(z["keyframe"].item()), "home")
                self.assertGreater(z["ctrl"].shape[0], 0)

            verify_out = td / "cli_verify_out"
            vproc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "real2sim.cli",
                    "verify",
                    str(xp),
                    str(ctrl_npz),
                    str(verify_out),
                    "--settle-seconds",
                    "3.0",
                    "--no-render",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertIn(vproc.returncode, (0, 2), f"CLI verify crashed: stdout={vproc.stdout} stderr={vproc.stderr}")
            vrep = json.loads((verify_out / "verify_report.json").read_text(encoding="utf-8"))
            self.assertEqual(vrep["requested_keyframe"], "home")
            self.assertEqual(vrep["resolved_keyframe"], "home")
            self.assertLess(float(vrep["max_penetration_mm"]), 2.0)
            self.assertLess(float(vrep["max_settle_drift_3s_mm"]), 1.0)
            self.assertTrue(vrep["all_bodies_settle_3s_ok"])

            # 4. Metadata-free ctrl.npz must ALSO auto-resolve `home` via model introspection
            from real2sim.pipeline.run_e2e import _resolve_verify_keyframe

            no_meta_npz = td / "ctrl_no_meta.npz"
            with np.load(str(ctrl_npz), allow_pickle=False) as z:
                np.savez(str(no_meta_npz), ctrl=z["ctrl"], dt=z["dt"])
            self.assertEqual(_resolve_verify_keyframe(xp, no_meta_npz, None), "home")

            # 5. Narrow valid joint limits (home +/- 1e-8) must NEVER widen to [-pi, pi] in envelopes;
            #    empty limit intersections must raise ValueError.
            from real2sim.control.embodiment_ik.base import actuator_joint_and_limits
            import base64

            for xml_src in (SYNTH_LIBERO_FRANKA_XML, SYNTH_ROBOTWIN_DUAL_XML):
                m_nar = mj.MjModel.from_xml_string(xml_src)
                d_nar = mj.MjData(m_nar)
                if m_nar.nkey > 0:
                    mj.mj_resetDataKeyframe(m_nar, d_nar, 0)
                mj.mj_forward(m_nar, d_nar)
                for j in range(m_nar.njnt):
                    if int(m_nar.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE):
                        q0 = float(d_nar.qpos[int(m_nar.jnt_qposadr[j])])
                        m_nar.jnt_limited[j] = 1
                        m_nar.jnt_range[j] = [q0 - 1e-8, q0 + 1e-8]
                prof_nar = generate_steward_profile_for_scene(m_nar, d_nar, slug="narrow_lim")
                env_nar = prof_nar["arms"][0]["envelope"]
                bits = np.unpackbits(np.frombuffer(base64.b64decode(env_nar["reachable"]), dtype=np.uint8))
                self.assertEqual(int(bits.sum()), 0, "Immobile home+/-1e-8 arm falsely certified reachable cells!")

            # Empty intersection between ctrlrange and jnt_range must raise ValueError
            m_emp = mj.MjModel.from_xml_string(SYNTH_LIBERO_FRANKA_XML)
            j0 = int(m_emp.actuator_trnid[0, 0])
            m_emp.jnt_limited[j0] = 1
            m_emp.jnt_range[j0] = [-1.0, -0.5]
            m_emp.actuator_ctrllimited[0] = 1
            m_emp.actuator_ctrlrange[0] = [0.5, 1.0]
            with self.assertRaises(ValueError):
                actuator_joint_and_limits(m_emp, 0)

            # 6. Slash-prefixed dual-arm actuators (`left/...`, `right/...` ALOHA Menagerie naming)
            #    must auto-detect as `robotwin` (not `libero`).
            from real2sim.control.universal_lite_bridge import introspect_scene

            slash_xml = (
                SYNTH_ROBOTWIN_DUAL_XML
                .replace('name="fl_', 'name="left/')
                .replace('name="fr_', 'name="right/')
                .replace('joint="fl_', 'joint="left/')
                .replace('joint="fr_', 'joint="right/')
            )
            m_sl = mj.MjModel.from_xml_string(slash_xml)
            d_sl = mj.MjData(m_sl)
            mj.mj_forward(m_sl, d_sl)
            info_sl = introspect_scene(m_sl, d_sl, group="auto")
            self.assertEqual(info_sl.group, "robotwin")
            self.assertEqual(set(info_sl.arms.keys()), {"L", "R"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
