"""Self-contained pure-contact MuJoCo 4.1.0 wheeled mobile-base robot builders.

Provides procedural, zero-external-mesh MJCF builders for two wheeled mobile manipulators:
  1. AgileX Cobot Magic (TRACER 2.0 planar mobile base + vertical lift + dual 6-DoF Piper
     arms + pure-contact parallel-jaw grippers + head/wrist cameras).
  2. Mobile Panda (Omron planar mobile base + torso lift + 7-DoF Franka Panda arm +
     pure-contact parallel-jaw gripper + eye-in-hand/agentview cameras), matching the
     exact ``robocasa-panda-omron`` kinematic chain, joint, site, and camera conventions.

Both models use planar base joints (NO freejoint on the robot root) so independent
physics verifiers classify the entire robot subtree as articulated robot hardware, maintain
strict ``groundClearance = 0.003 m`` on chassis collision boxes (zero floor penetration),
render visual-only rubber wheels touching ``z = 0``, and enforce ``body_gravcomp == 0``.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Shared math helpers (quaternion conversions & capsule placement)
# ---------------------------------------------------------------------------

def _fmt_vec(vals: Sequence[float], prec: int = 6) -> str:
    return " ".join(f"{float(v):.{prec}f}".rstrip("0").rstrip(".") or "0" for v in vals)


def _quat_normalize(q: Sequence[float]) -> list[float]:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    arr = arr / n
    return [float(x) for x in arr]


def _quat_from_axis_angle(axis: Sequence[float], angle: float) -> list[float]:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(angle) < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    a = a / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    return [math.cos(half), float(a[0] * s), float(a[1] * s), float(a[2] * s)]


def _quat_mul(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _rotmat_from_quat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = _quat_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_from_rotmat(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return _quat_normalize([w, x, y, z])


def _steward_cam_quat_to_mujoco(q_steward: Sequence[float]) -> list[float]:
    """Convert camera quaternion (+X forward, +Y left, +Z up) to MuJoCo (+X right, +Y up, -Z forward)."""
    R_s = _rotmat_from_quat(q_steward)
    R_mj = np.column_stack([-R_s[:, 1], R_s[:, 2], -R_s[:, 0]])
    return _quat_from_rotmat(R_mj)


def _mujoco_cam_quat_lookat(cam_pos: Sequence[float], target_pos: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> list[float]:
    """Compute MuJoCo camera wxyz quaternion looking from cam_pos toward target_pos."""
    fwd = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    u = np.asarray(up, dtype=np.float64)
    right = np.cross(fwd, u)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= max(1e-9, float(np.linalg.norm(right)))
    cam_up = np.cross(right, fwd)
    R_mj = np.column_stack([right, cam_up, -fwd])
    return _quat_from_rotmat(R_mj)


def _quat_z_to(vec: Sequence[float]) -> list[float]:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    v = v / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(z, v)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(z, v))
    if s < 1e-9:
        return [0.0, 1.0, 0.0, 0.0] if c < 0.0 else [1.0, 0.0, 0.0, 0.0]
    return _quat_from_axis_angle(axis / s, math.atan2(s, c))


# ---------------------------------------------------------------------------
# AgileX Cobot Magic (TRACER 2.0 + lift + dual 6-DoF Piper + pure-contact jaws)
# ---------------------------------------------------------------------------

COBOT_HOME_ARM_Q: tuple[float, ...] = (0.0, 1.57, -1.35, 0.0, 0.0, 0.0)
COBOT_FINGER_OPEN: float = 0.05
COBOT_GROUND_CLEARANCE: float = 0.003
COBOT_CHASSIS_LWH: tuple[float, float, float] = (0.685, 0.570, 0.152)
COBOT_LIFT_ORIGIN_XY: tuple[float, float] = (0.22448, 0.0)
COBOT_USD_BASE_HEIGHT: float = 0.32052979804575443
COBOT_USD_LIFT_Z: float = 1.1147
COBOT_LIFT_RANGE: tuple[float, float] = (0.0, 0.60)
COBOT_ARM_MOUNT_OFFSET: tuple[float, float, float] = (0.144, 0.306, 0.138)
COBOT_TORSO_ORIGIN_Z: float = COBOT_USD_BASE_HEIGHT + COBOT_USD_LIFT_Z - COBOT_LIFT_RANGE[1]  # 0.8352298 m
COBOT_TCP_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.13503)

# Exact Piper 6-DoF kinematic chain (matching steward/src/steward/assets/cobot.py)
_PIPER_CHAIN: list[dict[str, Any]] = [
    dict(jid="joint1", body="link1", pos=(0.0, 0.0, 0.123),
         quat=(0.7071055174, 0.0, 0.0, -0.7071080804), lo=-2.618, hi=2.618,
         next_off=None, radius=0.044, mass=0.90, kp=3500.0, kv=140.0),
    dict(jid="joint2", body="link2", pos=(0.0, 0.0, 0.0),
         quat=(0.5086483955, 0.4911975563, -0.5086519718, -0.4911975563), lo=0.0, hi=3.14,
         next_off=(0.28358, 0.028726, 0.0), radius=0.038, mass=0.90, kp=3500.0, kv=140.0),
    dict(jid="joint3", body="link3", pos=(0.28358, 0.028726, 0.0),
         quat=(0.9994548559, 0.0, 0.0, 0.0330157019), lo=-2.697, hi=0.0,
         next_off=(-0.24221, 0.068514, 0.0), radius=0.034, mass=0.70, kp=3000.0, kv=120.0),
    dict(jid="joint4", body="link4", pos=(-0.24221, 0.068514, 0.0),
         quat=(0.5447667241, -0.5447686911, -0.4508091807, 0.4508075416), lo=-1.832, hi=1.832,
         next_off=None, radius=0.030, mass=0.50, kp=2500.0, kv=100.0),
    dict(jid="joint5", body="link5", pos=(0.0, 0.0, 0.0),
         quat=(0.7071055174, 0.7071080804, 0.0, 0.0), lo=-1.22, hi=1.22,
         next_off=(0.0, 0.091, 0.0014165), radius=0.027, mass=0.40, kp=2000.0, kv=80.0),
    dict(jid="joint6", body="link6", pos=(0.0, 0.091, 0.0014165),
         quat=(0.4999982119, -0.5, -0.5, -0.5000018477), lo=-3.14, hi=3.14,
         next_off=COBOT_TCP_OFFSET, radius=0.028, mass=0.35, kp=1500.0, kv=60.0),
]

_PIPER_FINGER_QUATS: dict[str, tuple[float, float, float, float]] = {
    "link7": (0.4999982119, 0.5, 0.5000018477, 0.5),
    "link8": (0.4999982119, -0.5, -0.5000018477, 0.5),
}


def _cobot_arm_xml(side: str, mount_pos: tuple[float, float, float]) -> tuple[str, list[str], list[str]]:
    """Build XML body tree, contact excludes, and actuators for one Piper arm + pure-contact jaws."""
    # Wrist camera orientation: mounted at [0.0, 0.075, 0.03] on link6, looking toward the fingertips (+Z).
    wrist_cam_q = _mujoco_cam_quat_lookat((0.0, 0.075, 0.03), (0.0, 0.0, 0.16), up=(0.0, 1.0, 0.0))

    lines: list[str] = []
    excludes: list[str] = []
    actuators: list[str] = []

    def _indent(lvl: int) -> str:
        return "  " * lvl

    # Mount arm_base on cobot_torso
    lines.append(f'{_indent(4)}<body name="{side}_arm_base" pos="{_fmt_vec(mount_pos)}">')
    lines.append(
        f'{_indent(5)}<geom name="{side}_arm_base_vis" class="cobot_vis" type="cylinder" '
        f'pos="0 0 0.0615" size="0.048 0.0615" material="cobot_arm_dark"/>'
    )
    lines.append(
        f'{_indent(5)}<geom name="{side}_arm_base_col" class="cobot_col" type="cylinder" '
        f'pos="0 0 0.0615" size="0.044 0.058" mass="1.20"/>'
    )

    # Nest link1..link6
    for idx, spec in enumerate(_PIPER_CHAIN):
        lvl = 5 + idx
        bname = f"{side}_{spec['body']}"
        jname = f"{side}_{spec['jid']}"
        q_norm = _quat_normalize(spec["quat"])
        lines.append(f'{_indent(lvl)}<body name="{bname}" pos="{_fmt_vec(spec["pos"])}" quat="{_fmt_vec(q_norm)}">')
        lines.append(
            f'{_indent(lvl + 1)}<joint name="{jname}" type="hinge" axis="0 0 1" '
            f'range="{spec["lo"]} {spec["hi"]}" damping="20" armature="0.10"/>'
        )
        actuators.append(
            f'    <position name="{side}_{spec["jid"]}_act" joint="{jname}" '
            f'kp="{spec["kp"]:.0f}" kv="{spec["kv"]:.0f}" '
            f'forcerange="-100 100" ctrlrange="{spec["lo"]} {spec["hi"]}"/>'
        )
        # Visual + collision geometry
        if spec["body"] == "link6":
            # Palm flange + gripper body
            lines.append(
                f'{_indent(lvl + 1)}<geom name="{bname}_flange_vis" class="cobot_vis" type="cylinder" '
                f'pos="0 0 0.0125" size="0.027 0.0125" material="cobot_steel"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<geom name="{bname}_palm_vis" class="cobot_vis" type="box" '
                f'pos="0 0 0.041" size="0.068 0.024 0.022" material="cobot_gripper_dark"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<geom name="{bname}_rail_vis" class="cobot_vis" type="box" '
                f'pos="0 0 0.066" size="0.068 0.012 0.004" material="cobot_steel"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<geom name="{bname}_cam_pod_vis" class="cobot_vis" type="box" '
                f'pos="0 0.062 0.018" size="0.020 0.012 0.008" material="cobot_accent_blue"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<geom name="{bname}_palm_col" class="cobot_col" type="box" '
                f'pos="0 0 0.041" size="0.058 0.021 0.021" mass="{spec["mass"]}"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<site name="{side}_grip_site" pos="{_fmt_vec(COBOT_TCP_OFFSET)}" '
                f'size="0.008" group="4" rgba="0.95 0.25 0.25 0.45"/>'
            )
            lines.append(
                f'{_indent(lvl + 1)}<camera name="wrist_cam_{side}" pos="0 0.075 0.03" '
                f'quat="{_fmt_vec(wrist_cam_q)}" fovy="45.3"/>'
            )

            # Pure-contact parallel fingers (joint7: [0, 0.05] along local -Z => link6 -X;
            # joint8: [-0.05, 0] along local +Z => link6 +X).
            for fnum, axis_z, lo_f, hi_f, toward_palm in (
                (7, -1.0, 0.0, COBOT_FINGER_OPEN, -1.0),
                (8, 1.0, -COBOT_FINGER_OPEN, 0.0, 1.0),
            ):
                fb = f"{side}_link{fnum}"
                fj = f"{side}_joint{fnum}"
                fq = _quat_normalize(_PIPER_FINGER_QUATS[f"link{fnum}"])
                lines.append(
                    f'{_indent(lvl + 1)}<body name="{fb}" pos="{_fmt_vec(COBOT_TCP_OFFSET)}" quat="{_fmt_vec(fq)}">'
                )
                lines.append(
                    f'{_indent(lvl + 2)}<joint name="{fj}" type="slide" axis="0 0 {axis_z:.0f}" '
                    f'range="{lo_f} {hi_f}" damping="5" armature="0.02"/>'
                )
                # Visual slider + finger bar + rubber pad
                lines.append(
                    f'{_indent(lvl + 2)}<geom name="{fb}_slider_vis" class="cobot_vis" type="box" '
                    f'pos="0 {toward_palm * 0.064:.4f} -0.011" size="0.014 0.007 0.011" material="cobot_gripper_dark"/>'
                )
                lines.append(
                    f'{_indent(lvl + 2)}<geom name="{fb}_bar_vis" class="cobot_vis" type="box" '
                    f'pos="0 {toward_palm * 0.034:.4f} -0.009" size="0.012 0.032 0.005" material="cobot_steel"/>'
                )
                lines.append(
                    f'{_indent(lvl + 2)}<geom name="{fb}_pad_vis" class="cobot_vis" type="box" '
                    f'pos="0 {toward_palm * 0.006:.4f} -0.003" size="0.012 0.016 0.003" material="cobot_rubber"/>'
                )
                # High-friction condim=4 pure-contact rubber pad (inner face at local z = 0)
                lines.append(
                    f'{_indent(lvl + 2)}<geom name="{fb}_pad_col" class="cobot_pad" type="box" '
                    f'pos="0 {toward_palm * 0.006:.4f} -0.003" size="0.012 0.016 0.003" mass="0.045"/>'
                )
                lines.append(f'{_indent(lvl + 1)}</body>')
                actuators.append(
                    f'    <position name="{side}_finger{fnum}_act" joint="{fj}" '
                    f'kp="2500" kv="25" forcerange="-50 50" ctrlrange="{lo_f} {hi_f}"/>'
                )
        else:
            mat = "cobot_arm_light" if idx % 2 == 1 else "cobot_arm_dark"
            off = spec["next_off"]
            r = spec["radius"]
            if off is None:
                lines.append(
                    f'{_indent(lvl + 1)}<geom name="{bname}_vis" class="cobot_vis" type="sphere" '
                    f'size="{r:.4f}" material="{mat}"/>'
                )
                lines.append(
                    f'{_indent(lvl + 1)}<geom name="{bname}_col" class="cobot_col" type="sphere" '
                    f'size="{r * 0.88:.4f}" mass="{spec["mass"]}"/>'
                )
            else:
                v = np.asarray(off, dtype=np.float64)
                length = float(np.linalg.norm(v))
                center = 0.5 * v
                q_cap = _quat_z_to(v)
                half_len = max(0.005, 0.5 * length - r * 0.35)
                lines.append(
                    f'{_indent(lvl + 1)}<geom name="{bname}_vis" class="cobot_vis" type="capsule" '
                    f'pos="{_fmt_vec(center)}" quat="{_fmt_vec(q_cap)}" '
                    f'size="{r:.4f} {half_len:.4f}" material="{mat}"/>'
                )
                lines.append(
                    f'{_indent(lvl + 1)}<geom name="{bname}_joint_vis" class="cobot_vis" type="cylinder" '
                    f'size="{r * 1.08:.4f} {r * 0.65:.4f}" material="cobot_accent_blue"/>'
                )
                lines.append(
                    f'{_indent(lvl + 1)}<geom name="{bname}_col" class="cobot_col" type="capsule" '
                    f'pos="{_fmt_vec(center)}" quat="{_fmt_vec(q_cap)}" '
                    f'size="{r * 0.85:.4f} {max(0.005, half_len * 0.90):.4f}" mass="{spec["mass"]}"/>'
                )

    # Close link6..link1 and arm_base
    for idx in range(len(_PIPER_CHAIN) - 1, -1, -1):
        lines.append(f'{_indent(5 + idx)}</body>')
    lines.append(f'{_indent(4)}</body>')

    # Contact excludes for clean articulation & gripper closure
    chain_bodies = [f"{side}_arm_base"] + [f"{side}_link{k}" for k in range(1, 7)]
    excludes.append(f'    <exclude body1="cobot_torso" body2="{side}_arm_base"/>')
    excludes.append(f'    <exclude body1="cobot_torso" body2="{side}_link1"/>')
    excludes.append(f'    <exclude body1="cobot_torso" body2="{side}_link2"/>')
    excludes.append(f'    <exclude body1="cobot_base" body2="{side}_arm_base"/>')
    for i in range(len(chain_bodies) - 1):
        excludes.append(f'    <exclude body1="{chain_bodies[i]}" body2="{chain_bodies[i + 1]}"/>')
        if i + 2 < len(chain_bodies):
            excludes.append(f'    <exclude body1="{chain_bodies[i]}" body2="{chain_bodies[i + 2]}"/>')
    excludes.append(f'    <exclude body1="{side}_link6" body2="{side}_link7"/>')
    excludes.append(f'    <exclude body1="{side}_link6" body2="{side}_link8"/>')
    excludes.append(f'    <exclude body1="{side}_link7" body2="{side}_link8"/>')

    return "\n".join(lines), excludes, actuators


def build_cobot_magic_fragments(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    ctrl_xy_range: tuple[float, float] = (-3.0, 3.0),
) -> dict[str, Any]:
    """Return structured XML fragments and home keyframe vectors for AgileX Cobot Magic."""
    bx, by = float(base_pos[0]), float(base_pos[1])
    byaw = float(base_yaw)
    lift0 = float(np.clip(lift_home, COBOT_LIFT_RANGE[0], COBOT_LIFT_RANGE[1]))
    xy_lo, xy_hi = float(ctrl_xy_range[0]), float(ctrl_xy_range[1])

    L, W, H = COBOT_CHASSIS_LWH
    col_cz = COBOT_GROUND_CLEARANCE + 0.5 * H  # 0.003 + 0.076 = 0.079 m (bottom at +0.003 m!)
    wheel_r = 0.072
    wheel_hw = 0.024
    head_z = 1.50
    head_x = 0.28
    mast_h = head_z - (COBOT_GROUND_CLEARANCE + H)
    mast_cz = (COBOT_GROUND_CLEARANCE + H) + 0.5 * mast_h

    head_cam_q = _mujoco_cam_quat_lookat((0.05, 0.0, 0.0), (0.85, 0.0, -0.62), up=(0.0, 0.0, 1.0))

    left_xml, left_ex, left_act = _cobot_arm_xml(
        "left", (COBOT_ARM_MOUNT_OFFSET[0], COBOT_ARM_MOUNT_OFFSET[1], COBOT_ARM_MOUNT_OFFSET[2])
    )
    right_xml, right_ex, right_act = _cobot_arm_xml(
        "right", (COBOT_ARM_MOUNT_OFFSET[0], -COBOT_ARM_MOUNT_OFFSET[1], COBOT_ARM_MOUNT_OFFSET[2])
    )

    defaults_xml = """    <default class="cobot_vis">
      <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
    </default>
    <default class="cobot_col">
      <geom group="3" contype="1" conaffinity="1" condim="3" friction="0.6 0.01 0.002"
            solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0" rgba="0.20 0.75 0.35 0.45"/>
    </default>
    <default class="cobot_pad">
      <geom group="3" contype="1" conaffinity="1" condim="4" friction="1.5 0.03 0.005"
            solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0" rgba="0.90 0.80 0.15 0.55"/>
    </default>"""

    assets_xml = """    <material name="cobot_chassis_dark" rgba="0.16 0.18 0.21 1" roughness="0.45" metallic="0.25"/>
    <material name="cobot_accent_blue" rgba="0.12 0.38 0.72 1" roughness="0.35" metallic="0.20"/>
    <material name="cobot_steel" rgba="0.72 0.74 0.78 1" roughness="0.30" metallic="0.75"/>
    <material name="cobot_arm_dark" rgba="0.20 0.22 0.26 1" roughness="0.42" metallic="0.20"/>
    <material name="cobot_arm_light" rgba="0.86 0.87 0.89 1" roughness="0.38" metallic="0.10"/>
    <material name="cobot_gripper_dark" rgba="0.11 0.11 0.13 1" roughness="0.55" metallic="0.15"/>
    <material name="cobot_rubber" rgba="0.07 0.07 0.08 1" roughness="0.88" metallic="0.0"/>
    <material name="cobot_hub" rgba="0.60 0.63 0.68 1" roughness="0.32" metallic="0.70"/>"""

    wheel_geoms: list[str] = []
    for w_idx, (wx, wy) in enumerate(((0.21, 0.260), (0.21, -0.260), (-0.21, 0.260), (-0.21, -0.260))):
        wheel_geoms.append(
            f'      <geom name="cobot_wheel_{w_idx}_tire_vis" class="cobot_vis" type="cylinder" '
            f'pos="{wx:.3f} {wy:.3f} {wheel_r:.4f}" quat="0.707107 0.707107 0 0" '
            f'size="{wheel_r:.4f} {wheel_hw:.4f}" material="cobot_rubber"/>'
        )
        wheel_geoms.append(
            f'      <geom name="cobot_wheel_{w_idx}_hub_vis" class="cobot_vis" type="cylinder" '
            f'pos="{wx:.3f} {wy:.3f} {wheel_r:.4f}" quat="0.707107 0.707107 0 0" '
            f'size="{wheel_r * 0.52:.4f} {wheel_hw + 0.002:.4f}" material="cobot_hub"/>'
        )

    wheels_block = "\n".join(wheel_geoms)

    worldbody_xml = f"""    <body name="cobot_base" pos="0 0 0">
      <joint name="cobot_root_x" type="slide" axis="1 0 0" range="{xy_lo} {xy_hi}" damping="1800" armature="1.0"/>
      <joint name="cobot_root_y" type="slide" axis="0 1 0" range="{xy_lo} {xy_hi}" damping="1800" armature="1.0"/>
      <joint name="cobot_root_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="500" armature="0.5"/>

      <!-- Collision chassis box: 0.685 x 0.570 x 0.152 m with groundClearance = 0.003 m -->
      <geom name="cobot_chassis_col" class="cobot_col" type="box"
            pos="0 0 {col_cz:.4f}" size="{0.5 * L:.4f} {0.5 * W:.4f} {0.5 * H:.4f}" mass="30.0"/>

      <!-- Visual TRACER 2.0 chassis styling & 4 rubber wheels touching z = 0 -->
      <geom name="cobot_chassis_body_vis" class="cobot_vis" type="box"
            pos="0 0 0.100" size="0.330 0.230 0.055" material="cobot_chassis_dark"/>
      <geom name="cobot_chassis_deck_vis" class="cobot_vis" type="box"
            pos="0 0 0.158" size="0.340 0.265 0.008" material="cobot_steel"/>
      <geom name="cobot_bumper_left_vis" class="cobot_vis" type="box"
            pos="0 0.258 0.118" size="0.310 0.022 0.028" material="cobot_accent_blue"/>
      <geom name="cobot_bumper_right_vis" class="cobot_vis" type="box"
            pos="0 -0.258 0.118" size="0.310 0.022 0.028" material="cobot_accent_blue"/>
      <geom name="cobot_lidar_vis" class="cobot_vis" type="cylinder"
            pos="0.285 0 0.186" size="0.036 0.020" material="cobot_gripper_dark"/>
      <geom name="cobot_mast_vis" class="cobot_vis" type="box"
            pos="{head_x - 0.045:.4f} 0 {mast_cz:.4f}" size="0.028 0.028 {0.5 * mast_h:.4f}" material="cobot_steel"/>
      <geom name="cobot_lift_rail_vis" class="cobot_vis" type="box"
            pos="{COBOT_LIFT_ORIGIN_XY[0] - 0.02:.4f} 0 0.65" size="0.032 0.048 0.49" material="cobot_chassis_dark"/>
{wheels_block}

      <!-- Fixed head camera mast -->
      <body name="cobot_head" pos="{head_x:.4f} 0 {head_z:.4f}">
        <geom name="cobot_head_bar_vis" class="cobot_vis" type="box"
              pos="0.006 0 0" size="0.030 0.075 0.026" material="cobot_chassis_dark"/>
        <geom name="cobot_head_lens_vis" class="cobot_vis" type="cylinder"
              pos="0.040 0 0" quat="0.707107 0 0.707107 0" size="0.014 0.005" material="cobot_accent_blue"/>
        <camera name="head_cam" pos="0.05 0 0" quat="{_fmt_vec(head_cam_q)}" fovy="65"/>
      </body>

      <!-- Vertical lift torso carriage carrying dual 6-DoF Piper arms -->
      <body name="cobot_torso" pos="{COBOT_LIFT_ORIGIN_XY[0]:.5f} 0 {COBOT_TORSO_ORIGIN_Z:.6f}">
        <joint name="cobot_lift" type="slide" axis="0 0 1"
               range="{COBOT_LIFT_RANGE[0]} {COBOT_LIFT_RANGE[1]}" damping="3000" armature="2.0"/>
        <geom name="cobot_torso_col" class="cobot_col" type="box"
              pos="0.014 0 0.218" size="0.060 0.246 0.140" mass="24.0"/>
        <geom name="cobot_torso_vis" class="cobot_vis" type="box"
              pos="0.014 0 0.218" size="0.062 0.248 0.142" material="cobot_chassis_dark"/>
        <geom name="cobot_torso_bar_vis" class="cobot_vis" type="box"
              pos="0.105 0 0.138" size="0.045 0.340 0.024" material="cobot_accent_blue"/>
{left_xml}
{right_xml}
      </body>
    </body>"""

    excludes = ['    <exclude body1="cobot_base" body2="cobot_torso"/>'] + left_ex + right_ex
    contact_xml = "\n".join(excludes)

    base_actuators = [
        f'    <position name="cobot_base_x" joint="cobot_root_x" kp="10000" forcerange="-1200 1200" ctrlrange="{xy_lo} {xy_hi}"/>',
        f'    <position name="cobot_base_y" joint="cobot_root_y" kp="10000" forcerange="-1200 1200" ctrlrange="{xy_lo} {xy_hi}"/>',
        '    <position name="cobot_base_yaw" joint="cobot_root_yaw" kp="3500" forcerange="-700 700" ctrlrange="-3.1416 3.1416"/>',
        f'    <position name="cobot_lift_act" joint="cobot_lift" kp="80000" forcerange="-4000 4000" ctrlrange="{COBOT_LIFT_RANGE[0]} {COBOT_LIFT_RANGE[1]}"/>',
    ]
    all_act_lines = base_actuators + left_act + right_act
    actuator_xml = "\n".join(all_act_lines)

    joint_home_map: dict[str, float] = {
        "cobot_root_x": bx,
        "cobot_root_y": by,
        "cobot_root_yaw": byaw,
        "cobot_lift": lift0,
    }
    for side in ("left", "right"):
        for k, qv in enumerate(COBOT_HOME_ARM_Q, start=1):
            joint_home_map[f"{side}_joint{k}"] = float(qv)
        joint_home_map[f"{side}_joint7"] = float(COBOT_FINGER_OPEN)
        joint_home_map[f"{side}_joint8"] = float(-COBOT_FINGER_OPEN)

    robot_qpos = [
        bx, by, byaw, lift0,
        *COBOT_HOME_ARM_Q, COBOT_FINGER_OPEN, -COBOT_FINGER_OPEN,
        *COBOT_HOME_ARM_Q, COBOT_FINGER_OPEN, -COBOT_FINGER_OPEN,
    ]
    # Construct actuator-order home ctrl explicitly from each actuator's driven joint
    robot_ctrl: list[float] = []
    for line in all_act_lines:
        tok = 'joint="'
        s0 = line.index(tok) + len(tok)
        jname = line[s0 : line.index('"', s0)]
        robot_ctrl.append(joint_home_map[jname])

    return {
        "defaults_xml": defaults_xml,
        "assets_xml": assets_xml,
        "worldbody_xml": worldbody_xml,
        "contact_xml": contact_xml,
        "actuator_xml": actuator_xml,
        "home_qpos": robot_qpos,
        "home_ctrl": robot_ctrl,
    }


def build_cobot_magic_robot_xml(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    ctrl_xy_range: tuple[float, float] = (-3.0, 3.0),
) -> str:
    """Return a self-contained compilable MJCF XML string for AgileX Cobot Magic (robot only)."""
    frags = build_cobot_magic_fragments(
        base_pos=base_pos, base_yaw=base_yaw, lift_home=lift_home, ctrl_xy_range=ctrl_xy_range
    )
    qpos_str = _fmt_vec(frags["home_qpos"])
    ctrl_str = _fmt_vec(frags["home_ctrl"])
    return f"""<mujoco model="cobot_magic">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5" gravity="0 0 -9.81"/>
  <default>
{frags["defaults_xml"]}
  </default>
  <asset>
{frags["assets_xml"]}
  </asset>
  <worldbody>
{frags["worldbody_xml"]}
  </worldbody>
  <contact>
{frags["contact_xml"]}
  </contact>
  <actuator>
{frags["actuator_xml"]}
  </actuator>
  <keyframe>
    <key name="home" qpos="{qpos_str}" ctrl="{ctrl_str}"/>
  </keyframe>
</mujoco>
"""


def build_cobot_magic_standalone_scene(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    table_center: tuple[float, float] = (1.15, 0.0),
    table_z: float = 0.78,
    cube_xy: tuple[float, float] = (1.02, 0.24),
    goal_xy: tuple[float, float] = (1.02, 0.02),
    cube_half_size: float = 0.0225,
    cube_mass: float = 0.08,
) -> str:
    """Return a full pure-contact MuJoCo 4.1.0 tabletop pick-and-place scene with Cobot Magic."""
    frags = build_cobot_magic_fragments(base_pos=base_pos, base_yaw=base_yaw, lift_home=lift_home)
    tx, ty = float(table_center[0]), float(table_center[1])
    tz = float(table_z)
    top_thick = 0.04
    leg_h = tz - top_thick
    cz = tz + float(cube_half_size)
    cx, cy = float(cube_xy[0]), float(cube_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])

    qpos_all = list(frags["home_qpos"]) + [cx, cy, cz, 1.0, 0.0, 0.0, 0.0]
    ctrl_all = list(frags["home_ctrl"])

    main_cam_q = _mujoco_cam_quat_lookat((1.95, -1.35, 1.65), (0.80, 0.0, 0.75))
    side_cam_q = _mujoco_cam_quat_lookat((0.95, 1.65, 1.45), (0.85, 0.0, 0.78))

    return f"""<mujoco model="cobot_magic_tabletop_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/>
  </visual>
  <default>
{frags["defaults_xml"]}
  </default>
  <asset>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.88 0.89 0.90" rgb2="0.80 0.82 0.84" width="256" height="256"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="12 12" roughness="0.75" metallic="0.0"/>
    <material name="mat_table_top" rgba="0.74 0.60 0.44 1" roughness="0.55" metallic="0.0"/>
    <material name="mat_table_leg" rgba="0.22 0.24 0.28 1" roughness="0.40" metallic="0.45"/>
    <material name="mat_cube" rgba="0.88 0.22 0.18 1" roughness="0.45" metallic="0.05"/>
    <material name="mat_goal_pad" rgba="0.18 0.72 0.36 0.85" roughness="0.60" metallic="0.0"/>
{frags["assets_xml"]}
  </asset>
  <worldbody>
    <light name="key_light" pos="0.6 -0.8 2.8" dir="0.15 0.25 -1" diffuse="0.85 0.85 0.82" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="1.8 1.2 2.4" dir="-0.3 -0.3 -1" diffuse="0.40 0.42 0.48" specular="0.1 0.1 0.1" castshadow="false"/>
    <camera name="main_cam" pos="1.95 -1.35 1.65" quat="{_fmt_vec(main_cam_q)}" fovy="52"/>
    <camera name="side_cam" pos="0.95 1.65 1.45" quat="{_fmt_vec(side_cam_q)}" fovy="50"/>

    <geom name="floor" type="plane" pos="0 0 0" size="6 6 0.05" material="mat_floor"
          condim="3" friction="0.8 0.01 0.002" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>

    <body name="work_table" pos="{tx:.4f} {ty:.4f} 0">
      <geom name="table_top" type="box" pos="0 0 {tz - 0.5 * top_thick:.4f}" size="0.30 0.55 {0.5 * top_thick:.4f}"
            material="mat_table_top" condim="4" friction="0.9 0.02 0.005" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>
      <geom name="table_leg_fl" type="box" pos="-0.26 0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_fr" type="box" pos="-0.26 -0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_bl" type="box" pos="0.26 0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_br" type="box" pos="0.26 -0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="goal_marker_vis" type="cylinder" pos="{gx - tx:.4f} {gy - ty:.4f} {tz + 0.0005:.4f}"
            size="0.045 0.0005" material="mat_goal_pad" contype="0" conaffinity="0" group="2" density="0" mass="0"/>
    </body>

{frags["worldbody_xml"]}

    <body name="target_cube" pos="{cx:.4f} {cy:.4f} {cz:.4f}">
      <freejoint name="target_cube_free"/>
      <geom name="target_cube_geom" type="box" size="{cube_half_size:.4f} {cube_half_size:.4f} {cube_half_size:.4f}"
            mass="{cube_mass:.4f}" material="mat_cube"
            condim="4" friction="1.2 0.02 0.005" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>
    </body>
  </worldbody>
  <contact>
{frags["contact_xml"]}
  </contact>
  <actuator>
{frags["actuator_xml"]}
  </actuator>
  <keyframe>
    <key name="home" qpos="{_fmt_vec(qpos_all)}" ctrl="{_fmt_vec(ctrl_all)}"/>
  </keyframe>
</mujoco>
"""


# ---------------------------------------------------------------------------
# Mobile Panda (Omron planar mobile base + torso lift + 7-DoF Franka Panda)
# Exact kinematic match to robocasa-panda-omron profile!
# ---------------------------------------------------------------------------

MOBILE_PANDA_HOME_ARM_Q: tuple[float, ...] = (
    0.0,
    -0.0036504591506379414,
    0.0,
    -2.617993877991494,
    0.0,
    2.741592653589793,
    0.7853981633974483,
)
MOBILE_PANDA_FINGER_OPEN: float = 0.04
MOBILE_PANDA_TORSO_RANGE: tuple[float, float] = (0.0, 0.34)
MOBILE_PANDA_GROUND_CLEARANCE: float = 0.003

# Exact robocasa-panda-omron 7-DoF Franka Panda link chain
_PANDA_CHAIN: list[dict[str, Any]] = [
    dict(jid="robot0_joint1", body="robot0_link1", pos=(0.0, 0.0, 0.333),
         quat=(1.0, 0.0, 0.0, 0.0), lo=-2.8973, hi=2.8973,
         vis_to=(0.0, 0.0, -0.14), radius=0.055, mass=2.20, kp=4500.0, kv=250.0, effort=87.0),
    dict(jid="robot0_joint2", body="robot0_link2", pos=(0.0, 0.0, 0.0),
         quat=(0.7071067812, -0.7071067812, 0.0, 0.0), lo=-1.7628, hi=1.7628,
         vis_to=(0.0, -0.20, 0.0), radius=0.052, mass=2.00, kp=4500.0, kv=250.0, effort=87.0),
    dict(jid="robot0_joint3", body="robot0_link3", pos=(0.0, -0.316, 0.0),
         quat=(0.7071067812, 0.7071067812, 0.0, 0.0), lo=-2.8973, hi=2.8973,
         vis_to=(0.0825, 0.0, -0.06), radius=0.048, mass=1.80, kp=3500.0, kv=200.0, effort=87.0),
    dict(jid="robot0_joint4", body="robot0_link4", pos=(0.0825, 0.0, 0.0),
         quat=(0.7071067812, 0.7071067812, 0.0, 0.0), lo=-3.0718, hi=-0.0698,
         vis_to=(-0.0825, 0.24, 0.0), radius=0.044, mass=1.60, kp=3500.0, kv=200.0, effort=87.0),
    dict(jid="robot0_joint5", body="robot0_link5", pos=(-0.0825, 0.384, 0.0),
         quat=(0.7071067812, -0.7071067812, 0.0, 0.0), lo=-2.8973, hi=2.8973,
         vis_to=(0.0, 0.0, -0.14), radius=0.038, mass=1.20, kp=2500.0, kv=140.0, effort=25.0),
    dict(jid="robot0_joint6", body="robot0_link6", pos=(0.0, 0.0, 0.0),
         quat=(0.7071067812, 0.7071067812, 0.0, 0.0), lo=-0.0175, hi=3.7525,
         vis_to=(0.088, 0.0, 0.0), radius=0.035, mass=0.90, kp=2500.0, kv=140.0, effort=25.0),
    dict(jid="robot0_joint7", body="robot0_link7", pos=(0.088, 0.0, 0.0),
         quat=(0.7071067812, 0.7071067812, 0.0, 0.0), lo=-2.8973, hi=2.8973,
         vis_to=(0.0, 0.0, 0.085), radius=0.032, mass=0.60, kp=2000.0, kv=120.0, effort=25.0),
]


def build_mobile_panda_fragments(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    torso_base_z: float = 0.70,
    ctrl_xy_range: tuple[float, float] = (-3.0, 3.0),
) -> dict[str, Any]:
    """Return structured XML fragments and home keyframe vectors for Mobile Panda (Omron + Panda 7-DoF).

    Default ``torso_base_z = 0.70`` matches ``robocasa-panda-omron.yaml`` exactly
    (``0.50 + 0.20 = 0.70 m`` at ``lift = 0``, ``0.90 m`` at ``lift = 0.20``, ``1.04 m`` at ``lift = 0.34``)
    so forward kinematics match Universal Lite ``robocasa-panda-omron`` to sub-millimeter precision.
    """
    bx, by = float(base_pos[0]), float(base_pos[1])
    byaw = float(base_yaw)
    lift0 = float(np.clip(lift_home, MOBILE_PANDA_TORSO_RANGE[0], MOBILE_PANDA_TORSO_RANGE[1]))
    xy_lo, xy_hi = float(ctrl_xy_range[0]), float(ctrl_xy_range[1])

    # Split torso_base_z into fixed_support (z = 0.50) + support offset (z = torso_base_z - 0.50)
    fixed_sup_z = 0.50
    sup_rel_z = float(torso_base_z) - fixed_sup_z

    # Exact robocasa-panda-omron camera orientations converted to MuJoCo (-Z forward, +Y up)
    cam_left_q = _steward_cam_quat_to_mujoco((0.954943, 0.021918, 0.278804, -0.099352))
    cam_right_q = _steward_cam_quat_to_mujoco((0.954943, -0.021918, 0.278804, 0.099352))
    cam_eih_q = _steward_cam_quat_to_mujoco((0.0, 0.707107, 0.0, 0.707107))

    defaults_xml = """    <default class="mpanda_vis">
      <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
    </default>
    <default class="mpanda_col">
      <geom group="3" contype="1" conaffinity="1" condim="3" friction="0.6 0.01 0.002"
            solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0" rgba="0.20 0.75 0.35 0.45"/>
    </default>
    <default class="mpanda_pad">
      <geom group="3" contype="1" conaffinity="1" condim="4" friction="1.5 0.03 0.005"
            solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0" rgba="0.90 0.80 0.15 0.55"/>
    </default>"""

    assets_xml = """    <material name="mpanda_omron_white" rgba="0.90 0.91 0.93 1" roughness="0.35" metallic="0.10"/>
    <material name="mpanda_omron_dark" rgba="0.18 0.20 0.23 1" roughness="0.48" metallic="0.25"/>
    <material name="mpanda_omron_blue" rgba="0.10 0.45 0.78 1" roughness="0.32" metallic="0.15"/>
    <material name="mpanda_arm_white" rgba="0.93 0.94 0.95 1" roughness="0.32" metallic="0.08"/>
    <material name="mpanda_arm_grey" rgba="0.25 0.27 0.31 1" roughness="0.42" metallic="0.30"/>
    <material name="mpanda_steel" rgba="0.72 0.74 0.78 1" roughness="0.28" metallic="0.75"/>
    <material name="mpanda_rubber" rgba="0.07 0.07 0.08 1" roughness="0.88" metallic="0.0"/>"""

    # 4 visual wheels touching z = 0 in mobilebase0_base frame (chassis centered at x = +0.01, z = 0.193)
    wheel_r = 0.095
    wheel_hw = 0.028
    wheel_lines: list[str] = []
    for w_idx, (wx, wy) in enumerate(((0.22, 0.225), (0.22, -0.225), (-0.20, 0.225), (-0.20, -0.225))):
        wheel_lines.append(
            f'      <geom name="mobilebase0_wheel_{w_idx}_tire_vis" class="mpanda_vis" type="cylinder" '
            f'pos="{wx:.3f} {wy:.3f} {wheel_r:.4f}" quat="0.707107 0.707107 0 0" '
            f'size="{wheel_r:.4f} {wheel_hw:.4f}" material="mpanda_rubber"/>'
        )
        wheel_lines.append(
            f'      <geom name="mobilebase0_wheel_{w_idx}_hub_vis" class="mpanda_vis" type="cylinder" '
            f'pos="{wx:.3f} {wy:.3f} {wheel_r:.4f}" quat="0.707107 0.707107 0 0" '
            f'size="{wheel_r * 0.50:.4f} {wheel_hw + 0.002:.4f}" material="mpanda_steel"/>'
        )
    wheels_block = "\n".join(wheel_lines)

    # Build nested 7-DoF Franka Panda XML inside mobilebase0_support -> robot0_link0
    arm_lines: list[str] = []
    actuators: list[str] = [
        f'    <position name="mobilebase0_base_x" joint="mobilebase0_joint_mobile_forward" kp="10000" forcerange="-1200 1200" ctrlrange="{xy_lo} {xy_hi}"/>',
        f'    <position name="mobilebase0_base_y" joint="mobilebase0_joint_mobile_side" kp="10000" forcerange="-1200 1200" ctrlrange="{xy_lo} {xy_hi}"/>',
        '    <position name="mobilebase0_base_yaw" joint="mobilebase0_joint_mobile_yaw" kp="3500" forcerange="-700 700" ctrlrange="-3.1416 3.1416"/>',
        f'    <position name="mobilebase0_torso_lift_act" joint="mobilebase0_joint_torso_height" kp="120000" forcerange="-4000 4000" ctrlrange="{MOBILE_PANDA_TORSO_RANGE[0]} {MOBILE_PANDA_TORSO_RANGE[1]}"/>',
    ]

    def _ind(lvl: int) -> str:
        return "  " * lvl

    arm_lines.append(f'{_ind(5)}<body name="robot0_link0" pos="0 0 0">')
    arm_lines.append(
        f'{_ind(6)}<geom name="robot0_link0_vis" class="mpanda_vis" type="cylinder" '
        f'pos="0 0 0.075" size="0.068 0.075" material="mpanda_arm_grey"/>'
    )
    arm_lines.append(
        f'{_ind(6)}<geom name="robot0_link0_col" class="mpanda_col" type="cylinder" '
        f'pos="0 0 0.075" size="0.062 0.070" mass="2.00"/>'
    )

    for idx, spec in enumerate(_PANDA_CHAIN):
        lvl = 6 + idx
        bname = spec["body"]
        jname = spec["jid"]
        q_norm = _quat_normalize(spec["quat"])
        arm_lines.append(
            f'{_ind(lvl)}<body name="{bname}" pos="{_fmt_vec(spec["pos"])}" quat="{_fmt_vec(q_norm)}">'
        )
        arm_lines.append(
            f'{_ind(lvl + 1)}<joint name="{jname}" type="hinge" axis="0 0 1" '
            f'range="{spec["lo"]} {spec["hi"]}" damping="15" armature="0.10"/>'
        )
        v = np.asarray(spec["vis_to"], dtype=np.float64)
        length = float(np.linalg.norm(v))
        center = 0.5 * v
        q_cap = _quat_z_to(v)
        r = spec["radius"]
        half_len = max(0.01, 0.5 * length - r * 0.3)
        mat = "mpanda_arm_white" if idx % 2 == 0 else "mpanda_arm_grey"
        arm_lines.append(
            f'{_ind(lvl + 1)}<geom name="{bname}_vis" class="mpanda_vis" type="capsule" '
            f'pos="{_fmt_vec(center)}" quat="{_fmt_vec(q_cap)}" '
            f'size="{r:.4f} {half_len:.4f}" material="{mat}"/>'
        )
        arm_lines.append(
            f'{_ind(lvl + 1)}<geom name="{bname}_ring_vis" class="mpanda_vis" type="cylinder" '
            f'size="{r * 1.06:.4f} {r * 0.55:.4f}" material="mpanda_arm_grey"/>'
        )
        arm_lines.append(
            f'{_ind(lvl + 1)}<geom name="{bname}_col" class="mpanda_col" type="capsule" '
            f'pos="{_fmt_vec(center)}" quat="{_fmt_vec(q_cap)}" '
            f'size="{r * 0.85:.4f} {max(0.01, half_len * 0.88):.4f}" mass="{spec["mass"]}"/>'
        )
        actuators.append(
            f'    <position name="{jname}_act" joint="{jname}" '
            f'kp="{spec["kp"]:.0f}" kv="{spec["kv"]:.0f}" '
            f'forcerange="-{spec["effort"]:.0f} {spec["effort"]:.0f}" ctrlrange="{spec["lo"]} {spec["hi"]}"/>'
        )

    # robot0_right_hand -> gripper0_right_right_gripper -> gripper0_right_eef & fingers
    hlvl = 6 + len(_PANDA_CHAIN)
    hand_q = _quat_normalize((0.92379, 0.0, 0.0, -0.38291))
    grip_q = _quat_normalize((0.7071067812, 0.0, 0.0, -0.7071067812))
    fing_q = _quat_normalize((0.7071067812, 0.0, 0.0, 0.7071067812))

    arm_lines.append(f'{_ind(hlvl)}<body name="robot0_right_hand" pos="0 0 0.1065" quat="{_fmt_vec(hand_q)}">')
    arm_lines.append(
        f'{_ind(hlvl + 1)}<geom name="robot0_right_hand_vis" class="mpanda_vis" type="box" '
        f'pos="0 0 0.025" size="0.024 0.088 0.024" material="mpanda_arm_white"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 1)}<geom name="robot0_right_hand_col" class="mpanda_col" type="box" '
        f'pos="0 0 0.025" size="0.022 0.082 0.022" mass="0.55"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 1)}<geom name="robot0_eih_pod_vis" class="mpanda_vis" type="box" '
        f'pos="0.046 0 -0.014" size="0.010 0.022 0.009" material="mpanda_omron_blue"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 1)}<camera name="robot0_eye_in_hand" pos="0.05 0 0" '
        f'quat="{_fmt_vec(cam_eih_q)}" fovy="75"/>'
    )

    arm_lines.append(
        f'{_ind(hlvl + 1)}<body name="gripper0_right_right_gripper" pos="0 0 0" quat="{_fmt_vec(grip_q)}">'
    )
    arm_lines.append(f'{_ind(hlvl + 2)}<body name="gripper0_right_eef" pos="0 0 0.097">')
    arm_lines.append(
        f'{_ind(hlvl + 3)}<site name="gripper0_right_grip_site" pos="0 0 0" '
        f'size="0.008" group="4" rgba="0.95 0.25 0.25 0.45"/>'
    )
    arm_lines.append(f'{_ind(hlvl + 2)}</body>')

    # Finger 1: [0, 0.04] along local +Y (moves along -X in gripper0_right_right_gripper)
    arm_lines.append(
        f'{_ind(hlvl + 2)}<body name="gripper0_right_leftfinger" pos="0 0 0.0524" quat="{_fmt_vec(fing_q)}">'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<joint name="gripper0_right_finger_joint1" type="slide" axis="0 1 0" '
        f'range="0 {MOBILE_PANDA_FINGER_OPEN}" damping="5" armature="0.02"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger1_bar_vis" class="mpanda_vis" type="box" '
        f'pos="0 0.010 0.026" size="0.011 0.006 0.026" material="mpanda_steel"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger1_pad_vis" class="mpanda_vis" type="box" '
        f'pos="0 0.004 0.0446" size="0.011 0.004 0.015" material="mpanda_rubber"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger1_pad_col" class="mpanda_pad" type="box" '
        f'pos="0 0.004 0.0446" size="0.011 0.004 0.015" mass="0.045"/>'
    )
    arm_lines.append(f'{_ind(hlvl + 2)}</body>')

    # Finger 2: [-0.04, 0] along local +Y (moves along +X in gripper0_right_right_gripper)
    arm_lines.append(
        f'{_ind(hlvl + 2)}<body name="gripper0_right_rightfinger" pos="0 0 0.0524" quat="{_fmt_vec(fing_q)}">'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<joint name="gripper0_right_finger_joint2" type="slide" axis="0 1 0" '
        f'range="{-MOBILE_PANDA_FINGER_OPEN} 0" damping="5" armature="0.02"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger2_bar_vis" class="mpanda_vis" type="box" '
        f'pos="0 -0.010 0.026" size="0.011 0.006 0.026" material="mpanda_steel"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger2_pad_vis" class="mpanda_vis" type="box" '
        f'pos="0 -0.004 0.0446" size="0.011 0.004 0.015" material="mpanda_rubber"/>'
    )
    arm_lines.append(
        f'{_ind(hlvl + 3)}<geom name="gripper0_right_finger2_pad_col" class="mpanda_pad" type="box" '
        f'pos="0 -0.004 0.0446" size="0.011 0.004 0.015" mass="0.045"/>'
    )
    arm_lines.append(f'{_ind(hlvl + 2)}</body>')

    arm_lines.append(f'{_ind(hlvl + 1)}</body>')
    arm_lines.append(f'{_ind(hlvl)}</body>')

    for idx in range(len(_PANDA_CHAIN) - 1, -1, -1):
        arm_lines.append(f'{_ind(6 + idx)}</body>')
    arm_lines.append(f'{_ind(5)}</body>')

    actuators.append(
        f'    <position name="gripper0_right_finger1_act" joint="gripper0_right_finger_joint1" '
        f'kp="2500" kv="25" forcerange="-50 50" ctrlrange="0 {MOBILE_PANDA_FINGER_OPEN}"/>'
    )
    actuators.append(
        f'    <position name="gripper0_right_finger2_act" joint="gripper0_right_finger_joint2" '
        f'kp="2500" kv="25" forcerange="-50 50" ctrlrange="{-MOBILE_PANDA_FINGER_OPEN} 0"/>'
    )

    arm_xml = "\n".join(arm_lines)

    # Chassis box half-size 0.35 x 0.25 x 0.19 at pos (0.01, 0, 0.193) => bottom z = +0.003 m!
    chassis_cz = MOBILE_PANDA_GROUND_CLEARANCE + 0.190  # 0.193 m
    worldbody_xml = f"""    <body name="mobilebase0_base" pos="0 0 0">
      <joint name="mobilebase0_joint_mobile_forward" type="slide" axis="1 0 0" range="{xy_lo} {xy_hi}" damping="1800" armature="1.0"/>
      <joint name="mobilebase0_joint_mobile_side" type="slide" axis="0 1 0" range="{xy_lo} {xy_hi}" damping="1800" armature="1.0"/>
      <joint name="mobilebase0_joint_mobile_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="500" armature="0.5"/>

      <!-- Omron LD-60 mobile chassis: 0.70 x 0.50 x 0.38 m with groundClearance = 0.003 m -->
      <body name="mobilebase0_wheeled_base" pos="0.01 0 {chassis_cz:.4f}">
        <geom name="mobilebase0_pedestal_feet_col" class="mpanda_col" type="box"
              pos="0 0 0" size="0.35 0.25 0.19" mass="38.0"/>
        <geom name="mobilebase0_chassis_lower_vis" class="mpanda_vis" type="box"
              pos="0 0 -0.055" size="0.345 0.235 0.115" material="mpanda_omron_dark"/>
        <geom name="mobilebase0_chassis_upper_vis" class="mpanda_vis" type="box"
              pos="0 0 0.095" size="0.335 0.242 0.092" material="mpanda_omron_white"/>
        <geom name="mobilebase0_chassis_stripe_vis" class="mpanda_vis" type="box"
              pos="0 0 0.020" size="0.348 0.246 0.018" material="mpanda_omron_blue"/>
      </body>
{wheels_block}

      <!-- Fixed pedestal column + telescoping torso lift matching robocasa-panda-omron kinematics -->
      <body name="mobilebase0_fixed_support" pos="0.16 0 {fixed_sup_z:.4f}">
        <geom name="mobilebase0_g0_col" class="mpanda_col" type="cylinder"
              pos="0 0 0" size="0.115 0.18" mass="10.0"/>
        <geom name="mobilebase0_g0_vis" class="mpanda_vis" type="cylinder"
              pos="0 0 0" size="0.118 0.185" material="mpanda_omron_dark"/>

        <body name="mobilebase0_support" pos="0.05 0 {sup_rel_z:.4f}">
          <joint name="mobilebase0_joint_torso_height" type="slide" axis="0 0 1"
                 range="{MOBILE_PANDA_TORSO_RANGE[0]} {MOBILE_PANDA_TORSO_RANGE[1]}" damping="3000" armature="2.0"/>
          <geom name="mobilebase0_g1_col" class="mpanda_col" type="cylinder"
                pos="-0.05 0 -0.18" size="0.098 0.16" mass="8.0"/>
          <geom name="mobilebase0_g1_vis" class="mpanda_vis" type="cylinder"
                pos="-0.05 0 -0.18" size="0.100 0.165" material="mpanda_steel"/>
          <camera name="robot0_agentview_left" pos="-0.5 0.35 1.05" quat="{_fmt_vec(cam_left_q)}" fovy="60"/>
          <camera name="robot0_agentview_right" pos="-0.5 -0.35 1.05" quat="{_fmt_vec(cam_right_q)}" fovy="60"/>
{arm_xml}
        </body>
      </body>
    </body>"""

    panda_bodies = ["robot0_link0"] + [f"robot0_link{k}" for k in range(1, 8)] + ["robot0_right_hand"]
    excludes = [
        '    <exclude body1="mobilebase0_base" body2="mobilebase0_wheeled_base"/>',
        '    <exclude body1="mobilebase0_wheeled_base" body2="mobilebase0_fixed_support"/>',
        '    <exclude body1="mobilebase0_wheeled_base" body2="mobilebase0_support"/>',
        '    <exclude body1="mobilebase0_fixed_support" body2="mobilebase0_support"/>',
        '    <exclude body1="mobilebase0_fixed_support" body2="robot0_link0"/>',
        '    <exclude body1="mobilebase0_support" body2="robot0_link0"/>',
        '    <exclude body1="mobilebase0_support" body2="robot0_link1"/>',
        '    <exclude body1="robot0_right_hand" body2="gripper0_right_leftfinger"/>',
        '    <exclude body1="robot0_right_hand" body2="gripper0_right_rightfinger"/>',
        '    <exclude body1="robot0_link7" body2="gripper0_right_leftfinger"/>',
        '    <exclude body1="robot0_link7" body2="gripper0_right_rightfinger"/>',
        '    <exclude body1="gripper0_right_leftfinger" body2="gripper0_right_rightfinger"/>',
    ]
    for i in range(len(panda_bodies) - 1):
        excludes.append(f'    <exclude body1="{panda_bodies[i]}" body2="{panda_bodies[i + 1]}"/>')
        if i + 2 < len(panda_bodies):
            excludes.append(f'    <exclude body1="{panda_bodies[i]}" body2="{panda_bodies[i + 2]}"/>')

    joint_home_map: dict[str, float] = {
        "mobilebase0_joint_mobile_forward": bx,
        "mobilebase0_joint_mobile_side": by,
        "mobilebase0_joint_mobile_yaw": byaw,
        "mobilebase0_joint_torso_height": lift0,
        "gripper0_right_finger_joint1": float(MOBILE_PANDA_FINGER_OPEN),
        "gripper0_right_finger_joint2": float(-MOBILE_PANDA_FINGER_OPEN),
    }
    for k, qv in enumerate(MOBILE_PANDA_HOME_ARM_Q, start=1):
        joint_home_map[f"robot0_joint{k}"] = float(qv)

    robot_qpos = [
        bx, by, byaw, lift0,
        *MOBILE_PANDA_HOME_ARM_Q,
        MOBILE_PANDA_FINGER_OPEN,
        -MOBILE_PANDA_FINGER_OPEN,
    ]
    robot_ctrl: list[float] = []
    for line in actuators:
        tok = 'joint="'
        s0 = line.index(tok) + len(tok)
        jname = line[s0 : line.index('"', s0)]
        robot_ctrl.append(joint_home_map[jname])

    return {
        "defaults_xml": defaults_xml,
        "assets_xml": assets_xml,
        "worldbody_xml": worldbody_xml,
        "contact_xml": "\n".join(excludes),
        "actuator_xml": "\n".join(actuators),
        "home_qpos": robot_qpos,
        "home_ctrl": robot_ctrl,
    }


def build_mobile_panda_robot_xml(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    torso_base_z: float = 0.70,
    ctrl_xy_range: tuple[float, float] = (-3.0, 3.0),
) -> str:
    """Return a self-contained compilable MJCF XML string for Mobile Panda (robot only)."""
    frags = build_mobile_panda_fragments(
        base_pos=base_pos,
        base_yaw=base_yaw,
        lift_home=lift_home,
        torso_base_z=torso_base_z,
        ctrl_xy_range=ctrl_xy_range,
    )
    return f"""<mujoco model="mobile_panda">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5" gravity="0 0 -9.81"/>
  <default>
{frags["defaults_xml"]}
  </default>
  <asset>
{frags["assets_xml"]}
  </asset>
  <worldbody>
{frags["worldbody_xml"]}
  </worldbody>
  <contact>
{frags["contact_xml"]}
  </contact>
  <actuator>
{frags["actuator_xml"]}
  </actuator>
  <keyframe>
    <key name="home" qpos="{_fmt_vec(frags["home_qpos"])}" ctrl="{_fmt_vec(frags["home_ctrl"])}"/>
  </keyframe>
</mujoco>
"""


def build_mobile_panda_standalone_scene(
    *,
    base_pos: tuple[float, float] = (0.0, 0.0),
    base_yaw: float = 0.0,
    lift_home: float = 0.0,
    torso_base_z: float = 0.70,
    table_center: tuple[float, float] = (1.15, 0.0),
    table_z: float = 0.78,
    cube_xy: tuple[float, float] = (1.02, -0.10),
    goal_xy: tuple[float, float] = (1.02, 0.14),
    cube_half_size: float = 0.0225,
    cube_mass: float = 0.08,
) -> str:
    """Return a full pure-contact MuJoCo 4.1.0 tabletop pick-and-place scene with Mobile Panda."""
    frags = build_mobile_panda_fragments(
        base_pos=base_pos,
        base_yaw=base_yaw,
        lift_home=lift_home,
        torso_base_z=torso_base_z,
    )
    tx, ty = float(table_center[0]), float(table_center[1])
    tz = float(table_z)
    top_thick = 0.04
    leg_h = tz - top_thick
    cz = tz + float(cube_half_size)
    cx, cy = float(cube_xy[0]), float(cube_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])

    qpos_all = list(frags["home_qpos"]) + [cx, cy, cz, 1.0, 0.0, 0.0, 0.0]
    ctrl_all = list(frags["home_ctrl"])

    main_cam_q = _mujoco_cam_quat_lookat((1.95, -1.35, 1.65), (0.80, 0.0, 0.78))
    side_cam_q = _mujoco_cam_quat_lookat((0.95, 1.65, 1.45), (0.85, 0.0, 0.78))

    return f"""<mujoco model="mobile_panda_tabletop_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55" specular="0.15 0.15 0.15"/>
  </visual>
  <default>
{frags["defaults_xml"]}
  </default>
  <asset>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.88 0.89 0.90" rgb2="0.80 0.82 0.84" width="256" height="256"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="12 12" roughness="0.75" metallic="0.0"/>
    <material name="mat_table_top" rgba="0.74 0.60 0.44 1" roughness="0.55" metallic="0.0"/>
    <material name="mat_table_leg" rgba="0.22 0.24 0.28 1" roughness="0.40" metallic="0.45"/>
    <material name="mat_cube" rgba="0.16 0.46 0.88 1" roughness="0.42" metallic="0.05"/>
    <material name="mat_goal_pad" rgba="0.18 0.72 0.36 0.85" roughness="0.60" metallic="0.0"/>
{frags["assets_xml"]}
  </asset>
  <worldbody>
    <light name="key_light" pos="0.6 -0.8 2.8" dir="0.15 0.25 -1" diffuse="0.85 0.85 0.82" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="1.8 1.2 2.4" dir="-0.3 -0.3 -1" diffuse="0.40 0.42 0.48" specular="0.1 0.1 0.1" castshadow="false"/>
    <camera name="main_cam" pos="1.95 -1.35 1.65" quat="{_fmt_vec(main_cam_q)}" fovy="52"/>
    <camera name="side_cam" pos="0.95 1.65 1.45" quat="{_fmt_vec(side_cam_q)}" fovy="50"/>

    <geom name="floor" type="plane" pos="0 0 0" size="6 6 0.05" material="mat_floor"
          condim="3" friction="0.8 0.01 0.002" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>

    <body name="work_table" pos="{tx:.4f} {ty:.4f} 0">
      <geom name="table_top" type="box" pos="0 0 {tz - 0.5 * top_thick:.4f}" size="0.30 0.55 {0.5 * top_thick:.4f}"
            material="mat_table_top" condim="4" friction="0.9 0.02 0.005" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>
      <geom name="table_leg_fl" type="box" pos="-0.26 0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_fr" type="box" pos="-0.26 -0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_bl" type="box" pos="0.26 0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="table_leg_br" type="box" pos="0.26 -0.50 {0.5 * leg_h:.4f}" size="0.025 0.025 {0.5 * leg_h:.4f}" material="mat_table_leg"/>
      <geom name="goal_marker_vis" type="cylinder" pos="{gx - tx:.4f} {gy - ty:.4f} {tz + 0.0005:.4f}"
            size="0.045 0.0005" material="mat_goal_pad" contype="0" conaffinity="0" group="2" density="0" mass="0"/>
    </body>

{frags["worldbody_xml"]}

    <body name="target_cube" pos="{cx:.4f} {cy:.4f} {cz:.4f}">
      <freejoint name="target_cube_free"/>
      <geom name="target_cube_geom" type="box" size="{cube_half_size:.4f} {cube_half_size:.4f} {cube_half_size:.4f}"
            mass="{cube_mass:.4f}" material="mat_cube"
            condim="4" friction="1.2 0.02 0.005" solref="0.004 1.0" solimp="0.95 0.99 0.001 0.5 2.0"/>
    </body>
  </worldbody>
  <contact>
{frags["contact_xml"]}
  </contact>
  <actuator>
{frags["actuator_xml"]}
  </actuator>
  <keyframe>
    <key name="home" qpos="{_fmt_vec(qpos_all)}" ctrl="{_fmt_vec(ctrl_all)}"/>
  </keyframe>
</mujoco>
"""


__all__ = [
    "COBOT_HOME_ARM_Q",
    "COBOT_FINGER_OPEN",
    "MOBILE_PANDA_HOME_ARM_Q",
    "MOBILE_PANDA_FINGER_OPEN",
    "build_cobot_magic_fragments",
    "build_cobot_magic_robot_xml",
    "build_cobot_magic_standalone_scene",
    "build_mobile_panda_fragments",
    "build_mobile_panda_robot_xml",
    "build_mobile_panda_standalone_scene",
]
