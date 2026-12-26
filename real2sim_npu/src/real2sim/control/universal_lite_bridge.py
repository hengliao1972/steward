"""Steward Universal Lite HTTP RobotPort bridge, profile generator, and Student rollout recorder for Real2Sim.

Provides a standalone, zero-oracle-leakage HTTP RobotPort server and Steward embodiment YAML
generator so unmodified Steward Universal Lite (``STEWARD_EGO_ENGINE=universal_lite``,
``STEWARD_ASSEMBLY_PROFILE=off``, ``STEWARD_RUNTIME_PLUGINS=1``) can perceive and control
Real2Sim MuJoCo scenes across mobile single-arm (``robocasa``), fixed single-arm (``libero``),
and fixed dual-arm (``robotwin``) embodiments, while recording every real MuJoCo ``data.ctrl``
step to ``<out>/student_ctrl.npz`` for independent replay verification.
"""
from __future__ import annotations

import ctypes
import os
import sys


def _prepare_headless_gl() -> None:
    """Configure headless OSMesa rendering safely before importing NumPy/MuJoCo on Linux."""
    if sys.platform == "linux":
        for candidate in (
            "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
            "/usr/lib/aarch64-linux-gnu/libstdc++.so.6",
        ):
            if os.path.isfile(candidate):
                try:
                    ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break
        os.environ.setdefault("MUJOCO_GL", "osmesa")


_prepare_headless_gl()

import argparse  # noqa: E402
import atexit  # noqa: E402
import base64  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Sequence  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from real2sim.control.embodiment_ik.base import (  # noqa: E402
    actuator_ctrl_limits,
    actuator_joint_and_limits,
    dls_nullspace_step,
    rot_error_vec,
    smoothstep5,
)

# ---------------------------------------------------------------------------
# Coordinate-frame & protocol constants (aligned with Steward Universal Lite)
# ---------------------------------------------------------------------------
# Steward native camera mount frame: +X forward, +Y left, +Z up.
# MuJoCo camera frame: +X right, +Y up, -Z forward.
# OpenCV camera frame: +X right, +Y down, +Z forward.
# R_world_steward = R_world_mujoco @ MOUNT_TO_MJ.T
# R_world_opencv  = R_world_steward @ STEWARD_TO_OPENCV == R_world_mujoco @ diag(1, -1, -1)
MOUNT_TO_MJ = np.array(
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
STEWARD_TO_OPENCV = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)
MJ_TO_OPENCV = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

TOOL_DOWN_DEFAULT = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)

WORLD_LINK_NAME = "real2sim_world"
VALID_GROUPS = ("robocasa", "libero", "robotwin")
PLANAR_JOINTS = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
ROBOTWIN_LIFT_HOME = -0.45
ROBOTWIN_LIFT_TOL = 1e-3
ROBOTWIN_BASE_TOL = 1e-3
CONTROL_HZ = 20.0
CONTROL_DT = 1.0 / CONTROL_HZ
GRIP_SETTLE_STEPS = 20
FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.004
ARM_AT_TARGET_M = 0.003
ARM_AT_TARGET_RAD = 0.02
BASE_AT_TARGET_M = 0.005
BASE_AT_TARGET_RAD = 0.01

_CONVEYOR_TOKENS = ("belt", "conv", "roller")
_GRIPPER_TOKENS = ("grip", "finger", "jaw", "claw", "actuator8")
_MOBILE_TOKENS = ("mobile", "omni", "wheel", "chassis", "base_x", "base_y", "base_yaw", "planar")
_WRIST_CAM_TOKENS = ("eye_in_hand", "wrist", "hand_cam", "gripper_cam", "left_camera", "right_camera")
_LEFT_PREFIXES = ("arm_left/", "left/", "fl_", "left_", "l_")
_RIGHT_PREFIXES = ("arm_right/", "right/", "fr_", "right_", "r_")


class UnsupportedCommand(ValueError):
    """Command cannot be translated to the active robot port (HTTP 400)."""


class EpisodeOver(RuntimeError):
    """Episode horizon has been reached (HTTP 409)."""


# ---------------------------------------------------------------------------
# Rigid-body math helpers (MuJoCo [w, x, y, z] quaternion convention)
# ---------------------------------------------------------------------------
def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_to_quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    if q[0] < 0.0:
        q = -q
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return [float(v) for v in q]


def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    qa = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(qa))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qa = qa / n
    mat9 = np.zeros(9, dtype=np.float64)
    mj.mju_quat2Mat(mat9, np.ascontiguousarray(qa, dtype=np.float64))
    return mat9.reshape(3, 3)


def _rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    if q[0] < 0.0:
        q = -q
    n = float(np.linalg.norm(q[1:]))
    if n < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return (q[1:] / n) * (2.0 * math.atan2(n, float(q[0])))


def _rigid(p: Sequence[float] = (0.0, 0.0, 0.0), R: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=np.float64)
    return T


def _odom_base_matrix(odom: dict[str, Any]) -> np.ndarray:
    return _rigid(
        [float(odom.get("x", 0.0)), float(odom.get("y", 0.0)), 0.0],
        _rot_z(float(odom.get("yaw", 0.0))),
    )


def _joint_displacement_matrix(jtype: str, axis: np.ndarray, anchor: np.ndarray, val: float) -> np.ndarray:
    if abs(val) < 1e-15:
        return np.eye(4, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    if jtype == "prismatic":
        return _rigid(ax * val, None)
    an = float(np.linalg.norm(ax))
    if an < 1e-12:
        return np.eye(4, dtype=np.float64)
    u = ax / an
    q = np.array([math.cos(val * 0.5), *(u * math.sin(val * 0.5))], dtype=np.float64)
    R = _quat_to_mat(q)
    a = np.asarray(anchor, dtype=np.float64)
    return _rigid(a - R @ a, R)


def _rot_to_rpy(R: np.ndarray) -> list[float]:
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-9:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = 0.0
    return [round(roll, 6), round(pitch, 6), round(yaw, 6)]


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "scene")).strip("_-")
    return cleaned or "scene"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Scene kinematic introspection (mobile single-arm / fixed single-arm / dual-arm)
# ---------------------------------------------------------------------------
@dataclass
class ArmChainInfo:
    side: str  # "arm" for single-arm, "L" / "R" for dual-arm
    joint_ids: list[int]
    joint_names: list[str]
    qpos_adrs: list[int]
    dof_adrs: list[int]
    act_ids: list[int]
    q_min: np.ndarray
    q_max: np.ndarray
    q_home: np.ndarray
    mount_body_id: int
    ee_body_id: int
    tcp_site_id: int | None
    tcp_local_pos: np.ndarray
    tcp_local_mat: np.ndarray
    gripper_act_ids: list[int] = field(default_factory=list)
    gripper_open_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    gripper_close_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    finger_joint_ids: list[int] = field(default_factory=list)
    finger_joint_names: list[str] = field(default_factory=list)
    ee_geom_ids: set[int] = field(default_factory=set)
    left_finger_geom_ids: set[int] = field(default_factory=set)
    right_finger_geom_ids: set[int] = field(default_factory=set)


@dataclass
class MobileBaseInfo:
    base_body_id: int
    base_body_name: str
    pivot: list[float]  # [px, py] in base_body frame
    floor_z: float
    x_joint_id: int | None = None
    y_joint_id: int | None = None
    yaw_joint_id: int | None = None
    x_act_id: int | None = None
    y_act_id: int | None = None
    yaw_act_id: int | None = None
    torso_joint_id: int | None = None
    torso_joint_name: str | None = None
    torso_act_id: int | None = None


@dataclass
class SceneKinematicsInfo:
    group: str  # "robocasa", "libero", "robotwin"
    robot_body_ids: set[int]
    robot_geom_ids: set[int]
    mobile_base: MobileBaseInfo | None
    arms: dict[str, ArmChainInfo]  # {"arm": ...} or {"L": ..., "R": ...}
    default_keyframe: str | None
    body_names: dict[int, str]
    all_reported_joint_ids: list[int]
    all_reported_joint_names: list[str]
    all_ee_geom_ids: set[int]
    all_left_finger_geom_ids: set[int]
    all_right_finger_geom_ids: set[int]


def _body_name(m: mj.MjModel, bid: int) -> str:
    if bid == 0:
        return WORLD_LINK_NAME
    return mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"


def _joint_name(m: mj.MjModel, jid: int) -> str:
    return mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"


def _body_children(m: mj.MjModel) -> dict[int, list[int]]:
    ch: dict[int, list[int]] = {b: [] for b in range(m.nbody)}
    for b in range(1, m.nbody):
        ch[int(m.body_parentid[b])].append(b)
    return ch


def _body_subtree(children: dict[int, list[int]], root: int) -> set[int]:
    out: set[int] = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur not in out:
            out.add(cur)
            stack.extend(children.get(cur, ()))
    return out


def _body_depth(m: mj.MjModel, bid: int) -> int:
    depth = 0
    cur = bid
    while cur > 0:
        depth += 1
        cur = int(m.body_parentid[cur])
    return depth


def _body_ancestors(m: mj.MjModel, bid: int) -> list[int]:
    chain: list[int] = []
    cur = bid
    while cur > 0:
        chain.append(cur)
        cur = int(m.body_parentid[cur])
    chain.reverse()
    return chain


def _actuator_kind(m: mj.MjModel, aid: int) -> str:
    btype = int(m.actuator_biastype[aid])
    if btype == int(mj.mjtBias.mjBIAS_AFFINE):
        b1 = float(m.actuator_biasprm[aid, 1])
        b2 = float(m.actuator_biasprm[aid, 2])
        if b1 < -1e-6:
            return "position"
        if b2 < -1e-6:
            return "velocity"
    return "motor"


def _joint_to_actuators(m: mj.MjModel) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for a in range(m.nu):
        an = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
        if any(tok in an for tok in _CONVEYOR_TOKENS):
            continue
        if int(m.actuator_trntype[a]) in (
            int(mj.mjtTrn.mjTRN_JOINT),
            int(mj.mjtTrn.mjTRN_JOINTINPARENT),
        ):
            jid = int(m.actuator_trnid[a, 0])
            if 0 <= jid < m.njnt:
                mapping.setdefault(jid, []).append(a)
    return mapping


def _find_default_keyframe(m: mj.MjModel) -> str | None:
    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, i) or "" for i in range(m.nkey)]
    for pref in ("stand", "arm_home", "home"):
        if pref in names:
            return pref
    return names[0] if names else None


def _reset_data_default(m: mj.MjModel, d: mj.MjData, keyframe: str | None = None) -> str | None:
    mj.mj_resetData(m, d)
    used_kf: str | None = None
    kf = keyframe if keyframe is not None else _find_default_keyframe(m)
    if kf:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, kf)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
            used_kf = kf
    elif m.nkey > 0:
        mj.mj_resetDataKeyframe(m, d, 0)
        used_kf = mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) or None
    mj.mj_forward(m, d)
    return used_kf


def _detect_mobile_base(m: mj.MjModel, d: mj.MjData, jnt_acts: dict[int, list[int]]) -> MobileBaseInfo | None:
    """Detect a planar wheeled/omni mobile base (2 horizontal slides + 1 vertical yaw hinge)."""
    children = _body_children(m)
    actuated_bodies = {int(m.jnt_bodyid[j]) for j in jnt_acts if 0 <= j < m.njnt}

    # Case 1: Single body carrying (slide_x, slide_y, hinge_yaw) joints (PandaOmron / RoboCasa style)
    for b in range(1, m.nbody):
        jadr = int(m.body_jntadr[b])
        jnum = int(m.body_jntnum[b])
        if jnum < 3:
            continue
        jids = list(range(jadr, jadr + jnum))
        slides_x = [
            j for j in jids
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE)
            and abs(float(m.jnt_axis[j, 0])) > 0.9
            and abs(float(m.jnt_axis[j, 2])) < 0.1
        ]
        slides_y = [
            j for j in jids
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE)
            and abs(float(m.jnt_axis[j, 1])) > 0.9
            and abs(float(m.jnt_axis[j, 2])) < 0.1
        ]
        yaws = [
            j for j in jids
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE)
            and abs(float(m.jnt_axis[j, 2])) > 0.9
        ]
        if slides_x and slides_y and yaws:
            sub = _body_subtree(children, b)
            # Ensure an actuated arm lives under this base
            arm_desc = [
                j for j in range(m.njnt)
                if int(m.jnt_bodyid[j]) in sub
                and int(m.jnt_bodyid[j]) != b
                and int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE)
                and j in jnt_acts
            ]
            if len(arm_desc) >= 4:
                jx, jy, jyaw = slides_x[0], slides_y[0], yaws[0]
                pivot = [float(m.jnt_pos[jyaw, 0]), float(m.jnt_pos[jyaw, 1])]
                return MobileBaseInfo(
                    base_body_id=b,
                    base_body_name=_body_name(m, b),
                    pivot=pivot,
                    floor_z=float(d.xpos[b, 2]),
                    x_joint_id=jx,
                    y_joint_id=jy,
                    yaw_joint_id=jyaw,
                    x_act_id=jnt_acts.get(jx, [None])[0],
                    y_act_id=jnt_acts.get(jy, [None])[0],
                    yaw_act_id=jnt_acts.get(jyaw, [None])[0],
                )

    # Case 2: Chained planar base bodies (base_x -> base_y -> base_yaw)
    for b in range(1, m.nbody):
        jadr = int(m.body_jntadr[b])
        jnum = int(m.body_jntnum[b])
        if jnum != 1:
            continue
        jyaw = jadr
        if not (int(m.jnt_type[jyaw]) == int(mj.mjtJoint.mjJNT_HINGE) and abs(float(m.jnt_axis[jyaw, 2])) > 0.9):
            continue
        bname_l = _body_name(m, b).lower()
        jname_l = _joint_name(m, jyaw).lower()
        p1 = int(m.body_parentid[b])
        p2 = int(m.body_parentid[p1]) if p1 > 0 else 0
        if p1 <= 0 or p2 <= 0:
            continue
        if int(m.body_jntnum[p1]) != 1 or int(m.body_jntnum[p2]) != 1:
            continue
        jp1, jp2 = int(m.body_jntadr[p1]), int(m.body_jntadr[p2])
        if int(m.jnt_type[jp1]) != int(mj.mjtJoint.mjJNT_SLIDE) or int(m.jnt_type[jp2]) != int(mj.mjtJoint.mjJNT_SLIDE):
            continue
        ax1, ax2 = m.jnt_axis[jp1], m.jnt_axis[jp2]
        if abs(float(ax1[2])) > 0.1 or abs(float(ax2[2])) > 0.1:
            continue
        if abs(float(np.dot(ax1[:2], ax2[:2]))) > 0.2:
            continue
        if not (any(tok in bname_l or tok in jname_l for tok in _MOBILE_TOKENS) or b in actuated_bodies):
            continue
        jx = jp2 if abs(float(ax2[0])) > abs(float(ax1[0])) else jp1
        jy = jp1 if jx == jp2 else jp2
        sub = _body_subtree(children, b)
        arm_desc = [
            j for j in range(m.njnt)
            if int(m.jnt_bodyid[j]) in sub
            and int(m.jnt_bodyid[j]) != b
            and int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE)
            and j in jnt_acts
        ]
        if len(arm_desc) >= 4:
            pivot = [float(m.jnt_pos[jyaw, 0]), float(m.jnt_pos[jyaw, 1])]
            return MobileBaseInfo(
                base_body_id=b,
                base_body_name=_body_name(m, b),
                pivot=pivot,
                floor_z=float(d.xpos[b, 2]),
                x_joint_id=jx,
                y_joint_id=jy,
                yaw_joint_id=jyaw,
                x_act_id=jnt_acts.get(jx, [None])[0],
                y_act_id=jnt_acts.get(jy, [None])[0],
                yaw_act_id=jnt_acts.get(jyaw, [None])[0],
            )

    return None


def _is_gripper_actuator(m: mj.MjModel, aid: int) -> bool:
    an = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, aid) or "").lower()
    if any(tok in an for tok in _CONVEYOR_TOKENS):
        return False
    trntype = int(m.actuator_trntype[aid])
    if trntype not in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
        return True
    jid = int(m.actuator_trnid[aid, 0])
    jn = _joint_name(m, jid).lower() if 0 <= jid < m.njnt else ""
    if any(tok in an or tok in jn for tok in _GRIPPER_TOKENS):
        return True
    if 0 <= jid < m.njnt and int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_SLIDE):
        bn = _body_name(m, int(m.jnt_bodyid[jid])).lower()
        if any(tok in bn for tok in ("finger", "jaw", "grip", "hand", "link7", "link8")):
            return True
    return False


def _discover_arm_and_ee(
    m: mj.MjModel,
    d: mj.MjData,
    *,
    side: str,
    arm_act_ids: list[int],
    grip_act_ids: list[int],
    group: str,
    prefixes: tuple[str, ...] = (),
) -> ArmChainInfo:
    children = _body_children(m)
    # Sort arm actuators along kinematic depth from root to tip
    entries: list[tuple[int, int, int, float, float]] = []
    seen_jids: set[int] = set()
    for aid in arm_act_ids:
        jid, lo, hi = actuator_joint_and_limits(m, aid)
        if jid in seen_jids:
            continue
        seen_jids.add(jid)
        entries.append((_body_depth(m, int(m.jnt_bodyid[jid])), aid, jid, lo, hi))
    entries.sort(key=lambda item: (item[0], item[1]))

    jids = [e[2] for e in entries]
    aids = [e[1] for e in entries]
    los = np.array([e[3] for e in entries], dtype=np.float64)
    his = np.array([e[4] for e in entries], dtype=np.float64)
    qadrs = [int(m.jnt_qposadr[j]) for j in jids]
    dadrs = [int(m.jnt_dofadr[j]) for j in jids]
    jnames = [_joint_name(m, j) for j in jids]
    q_home = np.array([float(d.qpos[qa]) for qa in qadrs], dtype=np.float64)

    mount_bid = int(m.jnt_bodyid[jids[0]]) if jids else 1
    parent_of_mount = int(m.body_parentid[mount_bid])
    if parent_of_mount > 0:
        p_name = _body_name(m, parent_of_mount).lower()
        if any(tok in p_name for tok in ("link0", "base", "mount")):
            mount_bid = parent_of_mount

    tip_jnt_bid = int(m.jnt_bodyid[jids[-1]]) if jids else mount_bid
    tip_sub = _body_subtree(children, tip_jnt_bid)

    # Locate declared TCP site inside tip subtree
    site_candidates: list[str] = []
    if prefixes:
        for pfx in prefixes:
            for tail in ("grip_site", "gripper", "pinch", "tcp", "tcp_site", "ee_site"):
                site_candidates.append(f"{pfx}{tail}")
    site_candidates.extend(
        [
            "gripper0_right_grip_site",
            "gripper0_grip_site",
            "grip_site",
            "arm_pinch",
            "pinch",
            "arm_gripperframe",
            "gripperframe",
            "arm_tcp",
            "tcp_site",
            "tcp",
            "ee_site",
        ]
    )
    tcp_site_id: int | None = None
    for sname in site_candidates:
        sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, sname)
        if sid >= 0 and int(m.site_bodyid[sid]) in tip_sub:
            tcp_site_id = int(sid)
            break
    if tcp_site_id is None:
        # Fallback: any site in tip_sub with tcp/grip/pinch in name
        for sid in range(m.nsite):
            if int(m.site_bodyid[sid]) not in tip_sub:
                continue
            sn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, sid) or "").lower()
            if any(tok in sn for tok in ("grip", "pinch", "tcp", "ee")):
                tcp_site_id = int(sid)
                break

    # Locate EE body (prefer hand/gripper parent body so finger geoms are descendants)
    ee_bid = -1
    if tcp_site_id is not None:
        ee_bid = int(m.site_bodyid[tcp_site_id])
    else:
        for bid in sorted(tip_sub, key=lambda b: _body_depth(m, b)):
            bn = _body_name(m, bid).lower()
            if any(tok in bn for tok in ("right_hand", "arm_hand", "panda_hand", "hand", "gripper", "eef", "link6", "link7")):
                if not any(tok in bn for tok in ("finger", "pad", "tip")):
                    ee_bid = bid
        if ee_bid < 0:
            ee_bid = tip_jnt_bid

    # Compute exact local TCP position & orientation on ee_body
    if tcp_site_id is not None:
        tcp_local_pos = m.site_pos[tcp_site_id].astype(np.float64).copy()
        tcp_local_mat = _quat_to_mat(m.site_quat[tcp_site_id])
    else:
        # Infer from finger bodies if available, else standard flange offset
        ee_sub = _body_subtree(children, ee_bid)
        finger_bids = [
            b for b in ee_sub
            if b != ee_bid and any(tok in _body_name(m, b).lower() for tok in ("finger", "jaw", "link7", "link8"))
        ]
        if finger_bids:
            R_ee = d.xmat[ee_bid].reshape(3, 3)
            p_ee = d.xpos[ee_bid]
            pts_loc = [R_ee.T @ (d.xpos[fb] - p_ee) for fb in finger_bids]
            mean_loc = np.mean(pts_loc, axis=0)
            # Extend slightly along dominant axis from palm to fingertips
            dom = int(np.argmax(np.abs(mean_loc)))
            if float(np.linalg.norm(mean_loc)) > 0.02:
                tcp_local_pos = mean_loc.copy()
                tcp_local_pos[dom] += math.copysign(0.04, float(mean_loc[dom]))
            else:
                tcp_local_pos = np.array([0.0, 0.0, 0.103], dtype=np.float64)
        else:
            tcp_local_pos = np.array([0.12, 0.0, 0.0] if group == "robotwin" else [0.0, 0.0, 0.103], dtype=np.float64)
        tcp_local_mat = np.eye(3, dtype=np.float64)

    # For robotwin dual-arm, ensure TCP local +X points along fingers if no explicit site rotation aligned it
    if group == "robotwin" and tcp_site_id is None:
        if abs(float(tcp_local_pos[2])) > abs(float(tcp_local_pos[0])) + 0.01:
            # Local +Z points down fingers (e.g. Piper) -> rotate -90 deg about Y so local +X points down fingers
            tcp_local_mat = _rot_y(-math.pi * 0.5)

    # Collect gripper subtree body/geom/finger sets (start from ee_body or its gripper parent if ee_body is an eef leaf)
    grip_root_bid = ee_bid
    if not children.get(ee_bid) and int(m.body_parentid[ee_bid]) in tip_sub:
        parent_bid = int(m.body_parentid[ee_bid])
        if any(tok in _body_name(m, parent_bid).lower() for tok in ("hand", "grip", "wrist", "link6", "link7")):
            grip_root_bid = parent_bid
    parent_of_grip = int(m.body_parentid[grip_root_bid])
    if parent_of_grip in tip_sub and "hand" in _body_name(m, parent_of_grip).lower():
        grip_root_bid = parent_of_grip
    ee_sub = _body_subtree(children, grip_root_bid)

    finger_jids: list[int] = []
    for j in range(m.njnt):
        jb = int(m.jnt_bodyid[j])
        if jb not in ee_sub or jb == grip_root_bid or j in seen_jids:
            continue
        if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)):
            finger_jids.append(j)
    finger_jnames = [_joint_name(m, j) for j in finger_jids]

    # Classify EE and left/right finger geoms for pure-physics contact force reporting
    ee_geoms: set[int] = set()
    left_f_geoms: set[int] = set()
    right_f_geoms: set[int] = set()
    finger_bodies_list: list[int] = sorted(
        {int(m.jnt_bodyid[j]) for j in finger_jids}
        | {
            b for b in ee_sub
            if b != grip_root_bid and any(tok in _body_name(m, b).lower() for tok in ("finger", "jaw", "pad"))
        }
    )
    for gid in range(m.ngeom):
        gb = int(m.geom_bodyid[gid])
        if gb not in ee_sub:
            continue
        ee_geoms.add(gid)
        # Inspect local body/geom name stripped of arm prefix so "arm_left/right_finger" classifies cleanly
        bn_l = _body_name(m, gb).lower()
        gn_l = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        for pfx in _LEFT_PREFIXES + _RIGHT_PREFIXES:
            if bn_l.startswith(pfx):
                bn_l = bn_l[len(pfx):]
            if gn_l.startswith(pfx):
                gn_l = gn_l[len(pfx):]
        is_left_tok = any(tok in bn_l or tok in gn_l for tok in ("leftfinger", "left_finger", "finger1", "finger_1", "jaw1", "link7"))
        is_right_tok = any(tok in bn_l or tok in gn_l for tok in ("rightfinger", "right_finger", "finger2", "finger_2", "jaw2", "link8"))
        if is_left_tok and not is_right_tok:
            left_f_geoms.add(gid)
        elif is_right_tok and not is_left_tok:
            right_f_geoms.add(gid)

    # Fallback finger partitioning if finger bodies use generic names
    if not left_f_geoms and not right_f_geoms and len(finger_bodies_list) >= 2:
        f_sub_0 = _body_subtree(children, finger_bodies_list[0])
        f_sub_1 = _body_subtree(children, finger_bodies_list[1])
        for gid in ee_geoms:
            gb = int(m.geom_bodyid[gid])
            if gb in f_sub_0:
                left_f_geoms.add(gid)
            elif gb in f_sub_1:
                right_f_geoms.add(gid)

    g_open: list[float] = []
    g_close: list[float] = []
    for aid in grip_act_ids:
        lo, hi = actuator_ctrl_limits(m, aid)
        # Heuristic: for Panda/ALOHA/Piper grippers, higher ctrl opens; for inverted slide range [-0.04, 0], smaller opens
        if abs(lo) > abs(hi) * 2.0 and hi <= 1e-4:
            g_open.append(lo)
            g_close.append(hi)
        else:
            g_open.append(hi)
            g_close.append(lo)

    return ArmChainInfo(
        side=side,
        joint_ids=jids,
        joint_names=jnames,
        qpos_adrs=qadrs,
        dof_adrs=dadrs,
        act_ids=aids,
        q_min=los,
        q_max=his,
        q_home=q_home,
        mount_body_id=mount_bid,
        ee_body_id=ee_bid,
        tcp_site_id=tcp_site_id,
        tcp_local_pos=tcp_local_pos,
        tcp_local_mat=tcp_local_mat,
        gripper_act_ids=list(grip_act_ids),
        gripper_open_ctrl=np.array(g_open, dtype=np.float64),
        gripper_close_ctrl=np.array(g_close, dtype=np.float64),
        finger_joint_ids=finger_jids,
        finger_joint_names=finger_jnames,
        ee_geom_ids=ee_geoms,
        left_finger_geom_ids=left_f_geoms,
        right_finger_geom_ids=right_f_geoms,
    )


def introspect_scene(m: mj.MjModel, d: mj.MjData, *, group: str = "auto") -> SceneKinematicsInfo:
    """Inspect a compiled MuJoCo model to discover base, arms, grippers, joints, and robot geoms."""
    if group not in ("auto", *VALID_GROUPS):
        raise ValueError(f"Unsupported group {group!r}; expected 'auto' or one of {VALID_GROUPS}")

    children = _body_children(m)
    jnt_acts = _joint_to_actuators(m)
    mobile_base = _detect_mobile_base(m, d, jnt_acts)

    # Identify dual-arm actuators by standard left/right prefixes
    non_conv_acts = [
        a for a in range(m.nu)
        if not any(tok in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower() for tok in _CONVEYOR_TOKENS)
    ]
    left_all = [
        a for a in non_conv_acts
        if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower().startswith(_LEFT_PREFIXES)
    ]
    right_all = [
        a for a in non_conv_acts
        if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower().startswith(_RIGHT_PREFIXES)
    ]
    left_arm_acts = [a for a in left_all if not _is_gripper_actuator(m, a)]
    right_arm_acts = [a for a in right_all if not _is_gripper_actuator(m, a)]
    is_dual = len(left_arm_acts) >= 5 and len(right_arm_acts) >= 5

    if group == "auto":
        if mobile_base is not None and not is_dual:
            resolved_group = "robocasa"
        elif is_dual:
            resolved_group = "robotwin"
        else:
            resolved_group = "libero"
    else:
        resolved_group = group

    if resolved_group == "robotwin" and not is_dual:
        raise ValueError("group='robotwin' requires a dual-arm scene with paired left/right arm actuators")

    base_jids: set[int] = set()
    base_aids: set[int] = set()
    if mobile_base is not None:
        for jid in (mobile_base.x_joint_id, mobile_base.y_joint_id, mobile_base.yaw_joint_id):
            if jid is not None:
                base_jids.add(jid)
        for aid in (mobile_base.x_act_id, mobile_base.y_act_id, mobile_base.yaw_act_id):
            if aid is not None:
                base_aids.add(aid)

    arms: dict[str, ArmChainInfo] = {}
    if resolved_group == "robotwin":
        left_grip_acts = [a for a in left_all if _is_gripper_actuator(m, a)]
        right_grip_acts = [a for a in right_all if _is_gripper_actuator(m, a)]
        arms["L"] = _discover_arm_and_ee(
            m, d, side="L", arm_act_ids=left_arm_acts, grip_act_ids=left_grip_acts,
            group=resolved_group, prefixes=_LEFT_PREFIXES,
        )
        arms["R"] = _discover_arm_and_ee(
            m, d, side="R", arm_act_ids=right_arm_acts, grip_act_ids=right_grip_acts,
            group=resolved_group, prefixes=_RIGHT_PREFIXES,
        )
    else:
        # Single-arm (robocasa or libero)
        torso_jid: int | None = None
        torso_aid: int | None = None
        arm_acts: list[int] = []
        grip_acts: list[int] = []
        for a in non_conv_acts:
            if a in base_aids:
                continue
            if _is_gripper_actuator(m, a):
                grip_acts.append(a)
                continue
            if int(m.actuator_trntype[a]) not in (
                int(mj.mjtTrn.mjTRN_JOINT),
                int(mj.mjtTrn.mjTRN_JOINTINPARENT),
            ):
                grip_acts.append(a)
                continue
            jid = int(m.actuator_trnid[a, 0])
            if jid in base_jids:
                continue
            if (
                int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_SLIDE)
                and abs(float(m.jnt_axis[jid, 2])) > 0.9
                and torso_jid is None
            ):
                torso_jid = jid
                torso_aid = a
                continue
            if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_HINGE):
                arm_acts.append(a)
        if not arm_acts:
            raise ValueError("No actuated arm hinge joints found in MuJoCo scene")
        if mobile_base is not None and torso_jid is not None:
            mobile_base.torso_joint_id = torso_jid
            mobile_base.torso_joint_name = _joint_name(m, torso_jid)
            mobile_base.torso_act_id = torso_aid
        arms["arm"] = _discover_arm_and_ee(
            m, d, side="arm", arm_act_ids=arm_acts, grip_act_ids=grip_acts,
            group=resolved_group,
        )

    # Collect complete set of robot bodies (ancestors of actuated bodies + subtrees)
    robot_bodies: set[int] = set()
    if mobile_base is not None:
        robot_bodies.update(_body_subtree(children, mobile_base.base_body_id))
    else:
        for ch in arms.values():
            for jid in ch.joint_ids:
                jb = int(m.jnt_bodyid[jid])
                robot_bodies.update(_body_ancestors(m, jb))
                robot_bodies.update(_body_subtree(children, jb))
            robot_bodies.update(_body_ancestors(m, ch.ee_body_id))
            robot_bodies.update(_body_subtree(children, ch.ee_body_id))
    robot_bodies.discard(0)

    robot_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in robot_bodies}
    all_ee_geoms = set().union(*(ch.ee_geom_ids for ch in arms.values()))
    all_lf_geoms = set().union(*(ch.left_finger_geom_ids for ch in arms.values()))
    all_rf_geoms = set().union(*(ch.right_finger_geom_ids for ch in arms.values()))

    reported_jids: list[int] = []
    if mobile_base is not None and mobile_base.torso_joint_id is not None:
        reported_jids.append(mobile_base.torso_joint_id)
    for ch in arms.values():
        for jid in ch.joint_ids + ch.finger_joint_ids:
            if jid not in reported_jids:
                reported_jids.append(jid)
    # Include any passive hinge/slide joints inside robot_bodies (excluding mobile base planar joints)
    for j in range(m.njnt):
        jb = int(m.jnt_bodyid[j])
        if jb not in robot_bodies or j in base_jids or j in reported_jids:
            continue
        if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            reported_jids.append(j)
    reported_jnames = [_joint_name(m, j) for j in reported_jids]
    body_names = {b: _body_name(m, b) for b in range(m.nbody)}

    return SceneKinematicsInfo(
        group=resolved_group,
        robot_body_ids=robot_bodies,
        robot_geom_ids=robot_geoms,
        mobile_base=mobile_base,
        arms=arms,
        default_keyframe=_find_default_keyframe(m),
        body_names=body_names,
        all_reported_joint_ids=reported_jids,
        all_reported_joint_names=reported_jnames,
        all_ee_geom_ids=all_ee_geoms,
        all_left_finger_geom_ids=all_lf_geoms,
        all_right_finger_geom_ids=all_rf_geoms,
    )


# ---------------------------------------------------------------------------
# Automatic wrist-camera injection (physics-invariant: <camera> only!)
# ---------------------------------------------------------------------------
def _wrist_camera_pose_on_body(tcp_local_pos: np.ndarray, tcp_local_mat: np.ndarray, group: str) -> tuple[list[float], list[float]]:
    """Compute local (pos, quat_wxyz) for a standard MuJoCo wrist camera looking along finger approach."""
    if float(np.linalg.norm(tcp_local_pos)) > 0.015:
        fwd = tcp_local_pos / float(np.linalg.norm(tcp_local_pos))
    else:
        fwd = tcp_local_mat[:, 0] if group == "robotwin" else tcp_local_mat[:, 2]
        fn = float(np.linalg.norm(fwd))
        fwd = fwd / fn if fn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Pick an upright radial offset axis perpendicular to fwd (matches Panda eye_in_hand [0.05, 0, 0])
    for cand in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])):
        proj = cand - float(np.dot(cand, fwd)) * fwd
        pn = float(np.linalg.norm(proj))
        if pn > 0.25:
            up = proj / pn
            break
    else:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # MuJoCo camera: +X right, +Y up, -Z forward => X x Y = -fwd
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)
    up /= max(1e-9, float(np.linalg.norm(up)))
    R_mj = np.column_stack([right, up, -fwd])
    pos = (0.05 * up).tolist()
    return [round(float(v), 6) for v in pos], _mat_to_quat(R_mj)


def load_scene_with_wrist_camera(
    scene_xml: str | Path,
    *,
    group: str = "auto",
    keyframe: str | None = None,
) -> tuple[mj.MjModel, mj.MjData, list[str]]:
    """Compile ``scene_xml`` and mount a standard wrist camera on any arm lacking one.

    Adding only ``<camera>`` tags preserves ``nq``, ``nv``, ``nu``, mass, inertia, and contacts
    identically so recorded ``student_ctrl.npz`` replays identically on the frozen original XML.
    """
    xml_path = Path(scene_xml).resolve()
    m0 = mj.MjModel.from_xml_path(str(xml_path))
    d0 = mj.MjData(m0)
    _reset_data_default(m0, d0, keyframe=keyframe)
    info = introspect_scene(m0, d0, group=group)
    children = _body_children(m0)

    # Check existing cameras per arm
    cams_to_add: list[tuple[str, str, list[float], list[float], float]] = []
    existing_names = {mj.mj_id2name(m0, mj.mjtObj.mjOBJ_CAMERA, c) or "" for c in range(m0.ncam)}
    existing_cam_bodies = {int(m0.cam_bodyid[c]) for c in range(m0.ncam)}

    for side, ch in info.arms.items():
        # Include immediate wrist parent (e.g., hand body above eef) when checking existing wrist cams
        check_bodies = _body_subtree(children, ch.ee_body_id)
        p_ee = int(m0.body_parentid[ch.ee_body_id])
        if p_ee > 0 and p_ee in info.robot_body_ids:
            check_bodies.add(p_ee)
            check_bodies.update(_body_subtree(children, p_ee))
        has_wrist = bool(check_bodies & existing_cam_bodies)
        if not has_wrist:
            for cname in existing_names:
                cl = cname.lower()
                if side == "arm" and any(tok in cl for tok in _WRIST_CAM_TOKENS):
                    has_wrist = True
                    break
                if side == "L" and ("left" in cl or cl.startswith(("l_", "fl_"))) and ("wrist" in cl or "camera" in cl or "hand" in cl):
                    has_wrist = True
                    break
                if side == "R" and ("right" in cl or cl.startswith(("r_", "fr_"))) and ("wrist" in cl or "camera" in cl or "hand" in cl):
                    has_wrist = True
                    break
        if has_wrist:
            continue
        mount_bid = ch.ee_body_id
        mount_bname = _body_name(m0, mount_bid)
        if side == "arm":
            cam_name = "eye_in_hand" if "eye_in_hand" not in existing_names else "wrist_cam"
        elif side == "L":
            cam_name = "left_wrist_cam"
        else:
            cam_name = "right_wrist_cam"
        pos, quat = _wrist_camera_pose_on_body(ch.tcp_local_pos, ch.tcp_local_mat, info.group)
        cams_to_add.append((mount_bname, cam_name, pos, quat, 68.0))

    # For mobile-base robots, ensure at least one robot-mounted overview camera exists so
    # world-fixed external recording cameras never need to be attached to the moving base.
    if info.group == "robocasa" and info.mobile_base is not None:
        has_robot_overview = False
        for c in range(m0.ncam):
            cbid = int(m0.cam_bodyid[c])
            if cbid <= 0 or cbid not in info.robot_body_ids:
                continue
            cname = (mj.mj_id2name(m0, mj.mjtObj.mjOBJ_CAMERA, c) or "").lower()
            is_wrist = any(tok in cname for tok in _WRIST_CAM_TOKENS) or any(
                cbid == ch.ee_body_id or cbid == int(m0.body_parentid[ch.ee_body_id])
                for ch in info.arms.values()
            )
            if not is_wrist:
                has_robot_overview = True
                break
        if not has_robot_overview:
            mb = info.mobile_base
            host_bid = (
                int(m0.jnt_bodyid[mb.torso_joint_id])
                if mb.torso_joint_id is not None
                else mb.base_body_id
            )
            host_bname = _body_name(m0, host_bid)
            cam_name = "robot0_agentview" if "robot0_agentview" not in existing_names else "base_agentview"
            # Elevated rearward/forward-downward overview pose mounted rigidly on torso/base
            fwd = np.array([0.85, 0.0, -0.52], dtype=np.float64)
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            R_mj = np.column_stack([right, up, -fwd])
            cams_to_add.append((host_bname, cam_name, [-0.45, 0.0, 0.95], _mat_to_quat(R_mj), 62.0))

    if not cams_to_add:
        return m0, d0, []

    added: list[str] = []
    try:
        spec = mj.MjSpec.from_file(str(xml_path))
        for bname, cname, pos, quat, fovy in cams_to_add:
            body = spec.body(bname)
            if body is None:
                continue
            cam = body.add_camera()
            cam.name = cname
            cam.pos = pos
            cam.quat = quat
            cam.fovy = float(fovy)
            added.append(cname)
        if added:
            m1 = spec.compile()
            d1 = mj.MjData(m1)
            _reset_data_default(m1, d1, keyframe=keyframe)
            return m1, d1, added
    except Exception:
        # Fallback cleanly to original model if MjSpec cannot recompile custom XML extensions
        pass
    return m0, d0, []


# ---------------------------------------------------------------------------
# Steward Embodiment YAML Profile Generator
# ---------------------------------------------------------------------------
def _encode_bitmap(bitmap: np.ndarray) -> str:
    return base64.b64encode(np.packbits(np.asarray(bitmap, dtype=bool).ravel()).tobytes()).decode("ascii")


def _extract_link_boxes(m: mj.MjModel, bid: int) -> list[dict[str, Any]]:
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
    visual = [g for g in geoms if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))] or geoms
    boxes: list[dict[str, Any]] = []
    for g in visual:
        Rg = _quat_to_mat(m.geom_quat[g])
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        size = np.maximum(2.0 * h, 1e-4)
        p = m.geom_pos[g] + Rg @ c
        boxes.append(
            {
                "geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}",
                "p": [round(float(v), 6) for v in p],
                "q": [round(float(v), 6) for v in m.geom_quat[g]],
                "size": [round(float(v), 6) for v in size],
            }
        )
    return boxes


def _build_links_and_fk(
    m: mj.MjModel,
    d: mj.MjData,
    info: SceneKinematicsInfo,
) -> tuple[list[dict[str, Any]], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Build exact Steward ``links`` list (topologically sorted) and verify body world poses."""
    r8 = lambda vec: [round(float(x), 8) for x in vec]  # noqa: E731
    jtype_map = {
        int(mj.mjtJoint.mjJNT_HINGE): "revolute",
        int(mj.mjtJoint.mjJNT_SLIDE): "prismatic",
    }
    base_jids: set[int] = set()
    if info.mobile_base is not None:
        for jid in (
            info.mobile_base.x_joint_id,
            info.mobile_base.y_joint_id,
            info.mobile_base.yaw_joint_id,
        ):
            if jid is not None:
                base_jids.add(jid)

    links: list[dict[str, Any]] = []
    included_bodies: set[int] = set()

    if info.group == "robocasa" and info.mobile_base is not None:
        root_bid = info.mobile_base.base_body_id
        p_b = d.xpos[root_bid].copy()
        R_b = d.xmat[root_bid].reshape(3, 3).copy()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        R_local = _rot_z(-yaw) @ R_b
        px, py = info.mobile_base.pivot
        root_origin = {
            "p": r8([-px, -py, float(p_b[2])]),
            "q": r8(_mat_to_quat(R_local)),
        }
        links.append(
            {
                "body": _body_name(m, root_bid),
                "parent": None,
                "origin": root_origin,
                "joints": [],
                "boxes": _extract_link_boxes(m, root_bid),
            }
        )
        included_bodies.add(root_bid)
        subtree_bids = sorted(info.robot_body_ids - {root_bid}, key=lambda b: (_body_depth(m, b), b))
    else:
        # Fixed-base (libero / robotwin): odometry is always (0,0,0) -> root link = MuJoCo worldbody
        links.append(
            {
                "body": WORLD_LINK_NAME,
                "parent": None,
                "origin": {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]},
                "joints": [],
                "boxes": [],
            }
        )
        included_bodies.add(0)
        subtree_bids = sorted(info.robot_body_ids, key=lambda b: (_body_depth(m, b), b))

    for bid in subtree_bids:
        parent_bid = int(m.body_parentid[bid])
        if parent_bid not in included_bodies:
            # Ensure intermediate static ancestor is attached to root
            ancestors = _body_ancestors(m, parent_bid)
            for ab in ancestors:
                if ab in included_bodies:
                    continue
                ap = int(m.body_parentid[ab])
                links.append(
                    {
                        "body": _body_name(m, ab),
                        "parent": _body_name(m, ap) if ap in included_bodies else links[0]["body"],
                        "origin": {"p": r8(m.body_pos[ab]), "q": r8(m.body_quat[ab])},
                        "joints": [],
                        "boxes": [],
                    }
                )
                included_bodies.add(ab)

        jadr = int(m.body_jntadr[bid])
        jnum = int(m.body_jntnum[bid])
        j_list: list[dict[str, Any]] = []
        has_skipped_base_jnt = any(j in base_jids for j in range(jadr, jadr + jnum))
        if has_skipped_base_jnt:
            T_p = _rigid(d.xpos[parent_bid], d.xmat[parent_bid].reshape(3, 3)) if parent_bid > 0 else np.eye(4)
            T_b = _rigid(d.xpos[bid], d.xmat[bid].reshape(3, 3))
            T_origin = np.linalg.inv(T_p) @ T_b
        else:
            T_origin = _rigid(m.body_pos[bid], _quat_to_mat(m.body_quat[bid]))
        for j in range(jadr, jadr + jnum):
            if j in base_jids:
                continue
            jt = int(m.jnt_type[j])
            if jt not in jtype_map:
                continue
            jtype_str = jtype_map[jt]
            axis = m.jnt_axis[j].astype(np.float64)
            anchor = m.jnt_pos[j].astype(np.float64)
            qref = float(m.qpos0[int(m.jnt_qposadr[j])])
            if abs(qref) > 1e-12 and jnum == 1:
                # Absorb non-zero MuJoCo reference qpos0 into body origin so Rig.fk(q) matches MuJoCo(q - qpos0)
                T_origin = T_origin @ _joint_displacement_matrix(jtype_str, axis, anchor, -qref)
            j_list.append(
                {
                    "name": _joint_name(m, j),
                    "type": jtype_str,
                    "axis": r8(axis),
                    "anchor": r8(anchor),
                }
            )

        links.append(
            {
                "body": _body_name(m, bid),
                "parent": _body_name(m, parent_bid),
                "origin": {
                    "p": r8(T_origin[:3, 3]),
                    "q": r8(_mat_to_quat(T_origin[:3, :3])),
                },
                "joints": j_list,
                "boxes": _extract_link_boxes(m, bid),
            }
        )
        included_bodies.add(bid)

    body_poses: dict[int, tuple[np.ndarray, np.ndarray]] = {
        0: (np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
    }
    for bid in included_bodies:
        if bid > 0:
            body_poses[bid] = (d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy())
    return links, body_poses


def _order_camera_ids(m: mj.MjModel, info: SceneKinematicsInfo) -> list[int]:
    """Order cameras so workspace overview cameras precede wrist close-up cameras.

    For mobile-base robots (``robocasa``), only robot-mounted cameras are exported because
    Steward's ``Rig.fk(body, joints, odom)`` composes every link with ``base_pose(odom)``;
    attaching world-fixed recording cameras to the moving base would corrupt extrinsics after
    base motion. Fixed-base robots (``libero`` / ``robotwin``) have ``world`` as root link and
    preserve exact alignment for both world-fixed overview cameras and wrist cameras.
    """
    is_mobile = info.group == "robocasa" and info.mobile_base is not None
    overview: list[int] = []
    robot_mounted: list[int] = []
    wrist: list[int] = []
    for cid in range(m.ncam):
        cname = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}").lower()
        cbid = int(m.cam_bodyid[cid])
        if is_mobile and (cbid <= 0 or cbid not in info.robot_body_ids):
            continue
        is_wrist = any(tok in cname for tok in _WRIST_CAM_TOKENS) or any(
            cbid == ch.ee_body_id or cbid == int(m.body_parentid[ch.ee_body_id])
            for ch in info.arms.values()
            if cbid > 0
        )
        if is_wrist:
            wrist.append(cid)
        elif info.group == "robocasa" and cbid in info.robot_body_ids:
            robot_mounted.append(cid)
        else:
            overview.append(cid)
    if info.group == "robocasa":
        return robot_mounted + overview + wrist
    # Prefer main_cam / head_camera / agentview first among overview cameras
    def _ov_rank(cid: int) -> tuple[int, int]:
        cn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, cid) or "").lower()
        for idx, pref in enumerate(("main_cam", "head_camera", "head_cam", "agentview", "robot0_agentview_left")):
            if cn == pref or pref in cn:
                return (idx, cid)
        return (99, cid)
    overview.sort(key=_ov_rank)
    return overview + robot_mounted + wrist


def _build_cameras_section(
    m: mj.MjModel,
    d: mj.MjData,
    info: SceneKinematicsInfo,
    links: list[dict[str, Any]],
    image_size: tuple[int, int],
) -> list[dict[str, Any]]:
    r8 = lambda vec: [round(float(x), 8) for x in vec]  # noqa: E731
    link_names = {lk["body"] for lk in links}
    is_mobile = info.group == "robocasa" and info.mobile_base is not None
    root_body_name = links[0]["body"]
    root_bid = info.mobile_base.base_body_id if is_mobile and info.mobile_base is not None else 0
    w, h = int(image_size[0]), int(image_size[1])

    out: list[dict[str, Any]] = []
    for cid in _order_camera_ids(m, info):
        cname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
        cbid = int(m.cam_bodyid[cid])
        host_bname = _body_name(m, cbid)
        if host_bname in link_names and cbid > 0:
            host_bid = cbid
        elif is_mobile:
            # Never attach world-fixed or off-robot cameras to a moving mobile base
            continue
        else:
            host_bid = root_bid
            host_bname = root_body_name

        if host_bid == 0:
            p_host = np.zeros(3, dtype=np.float64)
            R_host = np.eye(3, dtype=np.float64)
        else:
            p_host = d.xpos[host_bid].copy()
            R_host = d.xmat[host_bid].reshape(3, 3).copy()

        p_cam = d.cam_xpos[cid].copy()
        R_cam_mj = d.cam_xmat[cid].reshape(3, 3).copy()
        p_mount = R_host.T @ (p_cam - p_host)
        R_mount = R_host.T @ R_cam_mj @ MOUNT_TO_MJ.T
        q_mount = _mat_to_quat(R_mount)

        out.append(
            {
                "id": cname,
                "model": cname,
                "body": host_bname,
                "mount": {"p": r8(p_mount), "q": r8(q_mount)},
                "fovy": round(float(m.cam_fovy[cid]), 4),
                "width": w,
                "height": h,
            }
        )
    return out


def _chain_kinematic_reach_bound(m: mj.MjModel, d: mj.MjData, ch: ArmChainInfo) -> tuple[np.ndarray, float]:
    """Return ``(shoulder_pos_world, kinematic_arm_length_m)`` from compiled MuJoCo link geometry."""
    sh_jid = ch.joint_ids[1] if len(ch.joint_ids) > 1 else ch.joint_ids[0]
    sh_bid = int(m.jnt_bodyid[sh_jid])
    p_sh = d.xpos[sh_bid].copy()
    pts = [p_sh]
    for jid in ch.joint_ids[1:]:
        bid = int(m.jnt_bodyid[jid])
        pts.append(d.xpos[bid].copy())
    p_ee = d.xpos[ch.ee_body_id].copy()
    pts.append(p_ee)
    p_tcp = p_ee + d.xmat[ch.ee_body_id].reshape(3, 3) @ ch.tcp_local_pos
    pts.append(p_tcp)
    seg_sum = sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(len(pts) - 1))
    direct = float(np.linalg.norm(p_tcp - p_sh))
    return p_sh, max(seg_sum, direct, 0.20)


def _solve_grid_point_ik(
    m: mj.MjModel,
    dk: mj.MjData,
    qpos_base: np.ndarray,
    qadrs: list[int],
    dadrs: list[int],
    qmin: np.ndarray,
    qmax: np.ndarray,
    q_seed: np.ndarray,
    ee_bid: int,
    tcp_local_pos: np.ndarray,
    tcp_local_mat: np.ndarray,
    p_target: np.ndarray,
    R_target: np.ndarray | None = None,
    *,
    max_iters: int = 36,
    pos_tol: float = 0.002,
    rot_tol: float = 0.034907,
) -> tuple[bool, np.ndarray]:
    """Fast MuJoCo 6-DoF SE(3) DLS-IK reachability test inside actual joint limits."""
    dk.qpos[:] = qpos_base
    dk.qvel[:] = 0.0
    q = np.clip(q_seed.copy(), qmin, qmax)
    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    ori_w = 0.35
    lam2 = 0.025 ** 2
    for _ in range(max_iters):
        for i, qa in enumerate(qadrs):
            dk.qpos[qa] = q[i]
        mj.mj_kinematics(m, dk)
        mj.mj_comPos(m, dk)
        R_ee = dk.xmat[ee_bid].reshape(3, 3)
        p_cur = dk.xpos[ee_bid] + R_ee @ tcp_local_pos
        err_p = p_target - p_cur
        pos_err = float(np.linalg.norm(err_p))
        if R_target is not None:
            R_cur = R_ee @ tcp_local_mat
            err_r = rot_error_vec(R_cur, R_target)
            rot_err = float(np.linalg.norm(err_r))
            if pos_err <= pos_tol and rot_err <= rot_tol:
                return True, q
            mj.mj_jac(m, dk, jacp, jacr, p_cur, ee_bid)
            J = np.vstack([jacp[:, dadrs], ori_w * jacr[:, dadrs]])
            err = np.concatenate([err_p, ori_w * err_r])
            JJt = J @ J.T + lam2 * np.eye(6, dtype=np.float64)
        else:
            if pos_err <= pos_tol:
                return True, q
            mj.mj_jac(m, dk, jacp, None, p_cur, ee_bid)
            J = jacp[:, dadrs]
            err = err_p
            JJt = J @ J.T + (0.04 ** 2) * np.eye(3, dtype=np.float64)
        dq = J.T @ np.linalg.solve(JJt, err)
        step_n = float(np.linalg.norm(dq))
        if step_n > 0.35:
            dq *= 0.35 / step_n
        q_next = np.clip(q + dq, qmin, qmax)
        if float(np.linalg.norm(q_next - q)) < 1e-6:
            break
        q = q_next
    for i, qa in enumerate(qadrs):
        dk.qpos[qa] = q[i]
    mj.mj_kinematics(m, dk)
    R_ee = dk.xmat[ee_bid].reshape(3, 3)
    p_cur = dk.xpos[ee_bid] + R_ee @ tcp_local_pos
    pos_ok = float(np.linalg.norm(p_target - p_cur)) <= pos_tol
    if R_target is None:
        return pos_ok, (q if pos_ok else q_seed)
    rot_ok = float(np.linalg.norm(rot_error_vec(R_ee @ tcp_local_mat, R_target))) <= rot_tol
    ok = bool(pos_ok and rot_ok)
    return ok, (q if ok else q_seed)


def _single_arm_envelope(
    m: mj.MjModel,
    d: mj.MjData,
    info: SceneKinematicsInfo,
    ch: ArmChainInfo,
    *,
    is_mobile: bool,
    tool_offset: float,
    lateral: float,
    shift: float,
    floor_z: float,
    home_reach: float,
    home_lift: float,
    p_base: np.ndarray,
    R_base: np.ndarray,
    torso_range: tuple[float, float] | None,
) -> dict[str, Any]:
    """Build a kinematics-backed 6-DoF GridArm reachability envelope validated at declared tolerances."""
    pos_tol_m = 0.002
    rot_tol_rad = 0.034907
    yaws = [-round(math.pi * 0.5, 6), 0.0, round(math.pi * 0.5, 6)]
    rolls = [-round(math.pi * 0.5, 6), 0.0, round(math.pi * 0.5, 6), round(math.pi, 6)]
    pitches = [0.0]

    p_sh, arm_len = _chain_kinematic_reach_bound(m, d, ch)
    qpos_base = d.qpos.copy()

    # Include torso lift joint in IK reachability test when present
    qadrs: list[int] = []
    dadrs: list[int] = []
    qmin_l: list[float] = []
    qmax_l: list[float] = []
    qhome_l: list[float] = []
    t_lo = t_hi = t_home = 0.0
    if is_mobile and info.mobile_base is not None and info.mobile_base.torso_joint_id is not None:
        tj = info.mobile_base.torso_joint_id
        t_lo, t_hi = torso_range if torso_range is not None else (0.0, 0.34)
        t_home = float(d.qpos[int(m.jnt_qposadr[tj])])
        qadrs.append(int(m.jnt_qposadr[tj]))
        dadrs.append(int(m.jnt_dofadr[tj]))
        qmin_l.append(t_lo)
        qmax_l.append(t_hi)
        qhome_l.append(t_home)

    for jid, lo, hi, q0 in zip(ch.joint_ids, ch.q_min, ch.q_max, ch.q_home):
        qadrs.append(int(m.jnt_qposadr[jid]))
        dadrs.append(int(m.jnt_dofadr[jid]))
        qmin_l.append(float(lo))
        qmax_l.append(float(hi))
        qhome_l.append(float(q0))
    qmin = np.asarray(qmin_l, dtype=np.float64)
    qmax = np.asarray(qmax_l, dtype=np.float64)
    qhome = np.clip(np.asarray(qhome_l, dtype=np.float64), qmin, qmax)

    z_sh_lo = float(p_sh[2]) + (t_lo - t_home)
    z_sh_hi = float(p_sh[2]) + (t_hi - t_home)

    r_step, l_step = 0.10, 0.10
    r_lo = 0.0
    r_hi = round(math.ceil(max(home_reach + 0.10, arm_len + 0.10) / r_step) * r_step, 4)
    l_lo = round(math.floor(max(0.0, min(home_lift - 0.10, z_sh_lo - floor_z - arm_len)) / l_step) * l_step, 4)
    l_hi = round(math.ceil(max(home_lift + 0.10, z_sh_hi - floor_z + arm_len + 0.05) / l_step) * l_step, 4)
    nr = int(round((r_hi - r_lo) / r_step)) + 1
    nl = int(round((l_hi - l_lo) / l_step)) + 1

    dk = mj.MjData(m)
    p_mount = d.xpos[ch.mount_body_id].copy()
    p_tcp_home = d.xpos[ch.ee_body_id] + d.xmat[ch.ee_body_id].reshape(3, 3) @ ch.tcp_local_pos
    dir_xy = p_tcp_home[:2] - p_mount[:2]
    dir_n = float(np.linalg.norm(dir_xy))
    unit_xy = (dir_xy / dir_n) if dir_n > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

    # Stage 1: position-only pre-filter to identify candidate (reach, lift) cells
    cand_targets: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for ir in range(nr):
        r_val = r_lo + ir * r_step
        q_warm = qhome.copy()
        for il in range(nl):
            l_val = l_lo + il * l_step
            if is_mobile:
                p_tgt = p_base + R_base @ np.array([tool_offset + r_val - shift, lateral, 0.0], dtype=np.float64)
                p_tgt[2] = floor_z + l_val
            else:
                p_tgt = np.array(
                    [p_mount[0] + r_val * unit_xy[0], p_mount[1] + r_val * unit_xy[1], l_val],
                    dtype=np.float64,
                )
            dz = 0.0 if (z_sh_lo <= p_tgt[2] <= z_sh_hi) else min(abs(p_tgt[2] - z_sh_lo), abs(p_tgt[2] - z_sh_hi))
            d_xy = math.hypot(float(p_tgt[0] - p_sh[0]), float(p_tgt[1] - p_sh[1]))
            if math.hypot(d_xy, dz) > arm_len + 0.02:
                continue
            ok_p, q_p = _solve_grid_point_ik(
                m, dk, qpos_base, qadrs, dadrs, qmin, qmax, q_warm,
                ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                R_target=None, max_iters=22, pos_tol=0.015,
            )
            if not ok_p and not np.allclose(q_warm, qhome):
                ok_p, q_p = _solve_grid_point_ik(
                    m, dk, qpos_base, qadrs, dadrs, qmin, qmax, qhome,
                    ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                    R_target=None, max_iters=22, pos_tol=0.015,
                )
            if ok_p:
                cand_targets[(ir, il)] = (p_tgt, q_p.copy())
                q_warm = q_p

    # Stage 2: solve full 6-DoF SE(3) IK for every advertised (yaw, roll, pitch) at declared tolerances
    bitmap = np.zeros((len(yaws), len(rolls), len(pitches), nr, nl), dtype=bool)
    for iy, yv in enumerate(yaws):
        for irr, rv in enumerate(rolls):
            for ip, pv in enumerate(pitches):
                R_tgt = R_base @ _rot_z(yv) @ _rot_y(-pv) @ _rot_x(rv) @ TOOL_DOWN_DEFAULT
                for ir in range(nr):
                    q_warm = qhome.copy()
                    for il in range(nl):
                        item = cand_targets.get((ir, il))
                        if item is None:
                            continue
                        p_tgt, q_pos_seed = item
                        ok, q_sol = _solve_grid_point_ik(
                            m, dk, qpos_base, qadrs, dadrs, qmin, qmax, q_warm,
                            ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                            R_target=R_tgt, max_iters=36, pos_tol=pos_tol_m, rot_tol=rot_tol_rad,
                        )
                        if not ok:
                            ok, q_sol = _solve_grid_point_ik(
                                m, dk, qpos_base, qadrs, dadrs, qmin, qmax, q_pos_seed,
                                ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                                R_target=R_tgt, max_iters=36, pos_tol=pos_tol_m, rot_tol=rot_tol_rad,
                            )
                        if ok:
                            bitmap[iy, irr, ip, ir, il] = True
                            q_warm = q_sol

    any_2d = np.any(bitmap, axis=(0, 1, 2))
    columns: list[list[float]] = []
    for ir in range(nr):
        hit = np.flatnonzero(any_2d[ir])
        if hit.size > 0:
            columns.append([
                round(r_lo + ir * r_step, 4),
                round(l_lo + int(hit[0]) * l_step, 4),
                round(l_lo + int(hit[-1]) * l_step, 4),
            ])
    return {
        "grid": {
            "yaw": yaws,
            "roll": rolls,
            "pitch": pitches,
            "reach": [r_lo, r_hi, r_step],
            "lift": [l_lo, l_hi, l_step],
        },
        "reachable": _encode_bitmap(bitmap),
        "columns": columns,
    }


def _piper_envelope(
    m: mj.MjModel,
    d: mj.MjData,
    ch: ArmChainInfo,
    *,
    mount_pos: np.ndarray,
    home_reach: float,
    home_lift: float,
) -> dict[str, Any]:
    """Build a kinematics-backed 6-DoF (reach, lift) envelope for dual-arm RoboTwin robots."""
    pos_tol_m = 0.002
    rot_tol_rad = 0.034907
    p_sh, arm_len = _chain_kinematic_reach_bound(m, d, ch)
    qpos_base = d.qpos.copy()
    qadrs = [int(m.jnt_qposadr[j]) for j in ch.joint_ids]
    dadrs = [int(m.jnt_dofadr[j]) for j in ch.joint_ids]
    qmin = np.asarray(ch.q_min, dtype=np.float64)
    qmax = np.asarray(ch.q_max, dtype=np.float64)
    qhome = np.clip(np.asarray(ch.q_home, dtype=np.float64), qmin, qmax)

    # Flange downward orientation: local +X down (0,0,-1), local +Y along +Y (jaw opening)
    R_flange_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)

    r_step, l_step = 0.10, 0.10
    r_lo = round(math.floor(min(-0.05, home_reach - 0.15) / r_step) * r_step, 4)
    r_hi = round(math.ceil(max(home_reach + 0.10, arm_len + 0.10) / r_step) * r_step, 4)
    l_lo = round(math.floor(max(0.0, min(home_lift - 0.15, float(p_sh[2]) - arm_len)) / l_step) * l_step, 4)
    l_hi = round(math.ceil(max(home_lift + 0.15, float(p_sh[2]) + arm_len + 0.05) / l_step) * l_step, 4)
    nr = int(round((r_hi - r_lo) / r_step)) + 1
    nl = int(round((l_hi - l_lo) / l_step)) + 1

    dk = mj.MjData(m)
    bitmap = np.zeros((nr, nl), dtype=bool)
    for ir in range(nr):
        r_val = r_lo + ir * r_step
        q_warm = qhome.copy()
        for il in range(nl):
            l_val = l_lo + il * l_step
            p_tgt = np.array([float(mount_pos[0]) + r_val, float(mount_pos[1]), l_val], dtype=np.float64)
            if float(np.linalg.norm(p_tgt - p_sh)) > arm_len + 0.02:
                continue
            ok, q_sol = _solve_grid_point_ik(
                m, dk, qpos_base, qadrs, dadrs, qmin, qmax, q_warm,
                ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                R_target=R_flange_down, max_iters=36, pos_tol=pos_tol_m, rot_tol=rot_tol_rad,
            )
            if not ok and not np.allclose(q_warm, qhome):
                ok, q_sol = _solve_grid_point_ik(
                    m, dk, qpos_base, qadrs, dadrs, qmin, qmax, qhome,
                    ch.ee_body_id, ch.tcp_local_pos, ch.tcp_local_mat, p_tgt,
                    R_target=R_flange_down, max_iters=36, pos_tol=pos_tol_m, rot_tol=rot_tol_rad,
                )
            if ok:
                bitmap[ir, il] = True
                q_warm = q_sol

    columns: list[list[float]] = []
    for ir in range(nr):
        hit = np.flatnonzero(bitmap[ir])
        if hit.size > 0:
            columns.append([
                round(r_lo + ir * r_step, 4),
                round(l_lo + int(hit[0]) * l_step, 4),
                round(l_lo + int(hit[-1]) * l_step, 4),
            ])
    return {
        "point": "flange, approach axis down",
        "grid": {"reach": [r_lo, r_hi, r_step], "lift": [l_lo, l_hi, l_step]},
        "reachable": _encode_bitmap(bitmap),
        "columns": columns,
    }


def _estimate_gripper_opening(m: mj.MjModel, ch: ArmChainInfo) -> float:
    total = 0.0
    for jid in ch.finger_joint_ids:
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_SLIDE) and bool(m.jnt_limited[jid]):
            total += abs(float(m.jnt_range[jid, 1] - m.jnt_range[jid, 0]))
    if total > 0.005:
        return round(total, 5)
    return 0.08


def generate_steward_profile_for_scene(
    m: mj.MjModel,
    d: mj.MjData,
    *,
    group: str = "auto",
    slug: str = "scene",
    scene_path: str | Path | None = None,
    write_profile_dir: str | Path | None = None,
    image_size: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """Export a valid Steward Universal Lite embodiment YAML (JSON-formatted) from a MuJoCo scene."""
    mj.mj_forward(m, d)
    info = introspect_scene(m, d, group=group)
    clean_slug = _sanitize_slug(slug)
    body_id = f"{info.group}-real2sim-{clean_slug}"

    links, _ = _build_links_and_fk(m, d, info)
    cameras = _build_cameras_section(m, d, info, links, image_size=image_size)

    src_entry: dict[str, Any]
    if scene_path is not None and Path(scene_path).is_file():
        sp = Path(scene_path)
        src_entry = {"role": "scene", "path": sp.name, "sha256": _sha256_file(sp)}
    else:
        src_entry = {
            "role": "scene",
            "path": f"{clean_slug}.xml",
            "sha256": hashlib.sha256(f"{body_id}:{m.nbody}:{m.njnt}:{m.nu}".encode()).hexdigest(),
        }

    # Kinematics joint metadata
    jtype_map = {
        int(mj.mjtJoint.mjJNT_HINGE): "revolute",
        int(mj.mjtJoint.mjJNT_SLIDE): "prismatic",
    }
    kin_joints: dict[str, Any] = {}
    for jid in info.all_reported_joint_ids:
        jname = _joint_name(m, jid)
        jt = int(m.jnt_type[jid])
        limited = bool(m.jnt_limited[jid])
        kin_joints[jname] = {
            "type": jtype_map.get(jt, "revolute"),
            "limits": [round(float(m.jnt_range[jid, 0]), 6), round(float(m.jnt_range[jid, 1]), 6)] if limited else None,
            "limitKind": "bounded" if limited else ("continuous" if jt == int(mj.mjtJoint.mjJNT_HINGE) else "unbounded"),
            "ref": round(float(m.qpos0[int(m.jnt_qposadr[jid])]), 9),
            "velocity": None,
        }

    r8 = lambda vec: [round(float(x), 8) for x in vec]  # noqa: E731

    if info.group == "robotwin":
        arm_l, arm_r = info.arms["L"], info.arms["R"]
        mounts: dict[str, Any] = {}
        shoulders: dict[str, Any] = {}
        tcp_map: dict[str, Any] = {}
        limits_all: dict[str, list[float]] = {}
        home_all: dict[str, float] = {}
        grip_arms: dict[str, Any] = {}

        for side, ch in (("L", arm_l), ("R", arm_r)):
            p_m = d.xpos[ch.mount_body_id]
            R_m = d.xmat[ch.mount_body_id].reshape(3, 3)
            mounts[side] = {
                "link": _body_name(m, ch.mount_body_id),
                "p": [round(float(v), 6) for v in p_m],
                "rpy": _rot_to_rpy(R_m),
            }
            sh_jid = ch.joint_ids[1] if len(ch.joint_ids) > 1 else ch.joint_ids[0]
            shoulders[side] = {
                "joint": _joint_name(m, sh_jid),
                "p": [round(float(v), 6) for v in d.xpos[int(m.jnt_bodyid[sh_jid])]],
            }
            tcp_map[f"tcp_{side}"] = {
                "link": _body_name(m, ch.ee_body_id),
                "p": r8(ch.tcp_local_pos),
                "q": r8(_mat_to_quat(ch.tcp_local_mat)),
                "source": (
                    f"site {mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, ch.tcp_site_id)}"
                    if ch.tcp_site_id is not None
                    else f"body {_body_name(m, ch.ee_body_id)} inferred TCP"
                ),
            }
            for jn, lo, hi, q0 in zip(ch.joint_names, ch.q_min, ch.q_max, ch.q_home):
                limits_all[jn] = [round(float(lo), 6), round(float(hi), 6)]
                home_all[jn] = round(float(q0), 6)
            grip_arms[side] = {
                "flange": _body_name(m, ch.ee_body_id),
                "fingers": list(ch.finger_joint_names),
                "opening_cmd_m": _estimate_gripper_opening(m, ch),
            }

        mount_z = float(mounts["L"]["p"][2])
        p_tcp_l = d.xpos[arm_l.ee_body_id] + d.xmat[arm_l.ee_body_id].reshape(3, 3) @ arm_l.tcp_local_pos
        home_reach = max(0.05, float(p_tcp_l[0] - mounts["L"]["p"][0]))
        home_lift = max(0.05, float(p_tcp_l[2]))

        base_section = {
            "pivot": [0.0, 0.0],
            "footprint": [0.60, 0.80],
            "centre": [0.0, 0.0],
            "height": max(0.20, round(mount_z, 4)),
            "groundClearance": 0.0,
            "mobile": False,
            "fixedRoot": True,
            "fixedHeading": True,
            "frame": WORLD_LINK_NAME,
            "yaw_joint": None,
            "standing": [],
        }
        arms_section = [
            {
                "id": "arm",
                "model": "piper",
                "mounts": mounts,
                "chains": {"L": list(arm_l.joint_names), "R": list(arm_r.joint_names)},
                "limits": limits_all,
                "home": home_all,
                "shoulders": shoulders,
                "tool_offset": round(float(mounts["L"]["p"][0]), 5),
                "lateral": round(float(mounts["L"]["p"][1]), 5),
                "home_tcp": {
                    "reach": round(home_reach, 5),
                    "lift": round(home_lift, 5),
                    "joints": {jn: round(float(q0), 6) for jn, q0 in zip(arm_l.joint_names, arm_l.q_home)},
                },
                "flange": {
                    "link": _body_name(m, arm_l.ee_body_id),
                    "approach_in_link": [1.0, 0.0, 0.0],
                    "grasp_bias_m": round(float(np.linalg.norm(arm_l.tcp_local_pos)), 4),
                },
                "envelope": _piper_envelope(
                    m,
                    d,
                    arm_l,
                    mount_pos=d.xpos[arm_l.mount_body_id].copy(),
                    home_reach=home_reach,
                    home_lift=home_lift,
                ),
                "deploy": {
                    "mount_height": round(mount_z, 5),
                    "reach": round(home_reach, 5),
                    "lift": round(home_lift, 5),
                },
                "heights": {
                    "mount_height": round(mount_z, 5),
                    "reach_span": [0.05, 0.65],
                    "lift_span": [max(0.0, round(mount_z - 0.35, 4)), round(mount_z + 0.45, 4)],
                    "ceiling": round(mount_z + 0.45, 4),
                    "recovery_lift_max": round(mount_z + 0.45, 4),
                    "stow_lift": round(home_lift, 4),
                    "approach_floor": round(home_lift, 4),
                    "drawer_entry_lift": round(home_lift, 4),
                },
            }
        ]
        gripper_section = {
            "openingM": max(_estimate_gripper_opening(m, arm_l), _estimate_gripper_opening(m, arm_r)),
            "openingSource": "finger joint ranges",
            "arms": grip_arms,
        }
        kin_groups = {
            "L": {"joints": list(arm_l.joint_names), "tcp": "tcp_L", "base": False, "fingers": list(arm_l.finger_joint_names)},
            "R": {"joints": list(arm_r.joint_names), "tcp": "tcp_R", "base": False, "fingers": list(arm_r.finger_joint_names)},
        }
        torso_section = None
        kin_base = None
    else:
        ch = info.arms["arm"]
        is_mobile = info.group == "robocasa" and info.mobile_base is not None
        if is_mobile and info.mobile_base is not None:
            mb = info.mobile_base
            p_base = d.xpos[mb.base_body_id]
            R_base = d.xmat[mb.base_body_id].reshape(3, 3)
            pivot = list(mb.pivot)
            shift = -float(pivot[0])
            p_mount_in_base = R_base.T @ (d.xpos[ch.mount_body_id] - p_base)
            tool_offset = round(float(p_mount_in_base[0]) + shift, 5)
            lateral = round(float(p_mount_in_base[1]) - float(pivot[1]), 5)
            p_tcp_w = d.xpos[ch.ee_body_id] + d.xmat[ch.ee_body_id].reshape(3, 3) @ ch.tcp_local_pos
            p_tcp_b = R_base.T @ (p_tcp_w - p_base)
            home_reach = max(0.05, float(p_tcp_b[0] + shift - tool_offset))
            home_lift = max(0.10, float(p_tcp_w[2] - mb.floor_z))
            base_frame = mb.base_body_name
            yaw_jname = _joint_name(m, mb.yaw_joint_id) if mb.yaw_joint_id is not None else None
            kin_base = (
                {
                    "planar": {
                        "x": _joint_name(m, mb.x_joint_id),
                        "y": _joint_name(m, mb.y_joint_id),
                        "yaw": yaw_jname,
                    },
                    "frame": f"planar base frame at pivot of {mb.base_body_name}",
                }
                if (mb.x_joint_id is not None and mb.y_joint_id is not None and yaw_jname is not None)
                else None
            )
            torso_range_tuple: tuple[float, float] | None = None
            if mb.torso_joint_id is not None and mb.torso_joint_name is not None:
                tj = mb.torso_joint_id
                t_lo, t_hi = (float(m.jnt_range[tj, 0]), float(m.jnt_range[tj, 1])) if m.jnt_limited[tj] else (0.0, 0.34)
                torso_range_tuple = (t_lo, t_hi)
                torso_section = {
                    "joint": mb.torso_joint_name,
                    "range_m": [round(t_lo, 4), round(t_hi, 4)],
                    "home_m": round(float(d.qpos[int(m.jnt_qposadr[tj])]), 5),
                }
            else:
                torso_section = None
            floor_z_env = float(mb.floor_z)
            shift_env = shift
            p_base_env = p_base.copy()
            R_base_env = R_base.copy()
        else:
            pivot = [0.0, 0.0]
            p_mount_in_base = d.xpos[ch.mount_body_id].copy()
            tool_offset = round(float(p_mount_in_base[0]), 5)
            lateral = round(float(p_mount_in_base[1]), 5)
            p_tcp_w = d.xpos[ch.ee_body_id] + d.xmat[ch.ee_body_id].reshape(3, 3) @ ch.tcp_local_pos
            home_reach = max(0.05, float(np.linalg.norm(p_tcp_w[:2] - p_mount_in_base[:2])))
            home_lift = max(0.05, float(p_tcp_w[2]))
            base_frame = WORLD_LINK_NAME
            yaw_jname = None
            kin_base = None
            torso_section = None
            torso_range_tuple = None
            floor_z_env = 0.0
            shift_env = 0.0
            p_base_env = np.zeros(3, dtype=np.float64)
            R_base_env = np.eye(3, dtype=np.float64)

        limits_map: dict[str, list[float]] = {}
        home_map: dict[str, float] = {}
        if torso_section is not None:
            limits_map[torso_section["joint"]] = list(torso_section["range_m"])
            home_map[torso_section["joint"]] = float(torso_section["home_m"])
        for jn, lo, hi, q0 in zip(ch.joint_names, ch.q_min, ch.q_max, ch.q_home):
            limits_map[jn] = [round(float(lo), 6), round(float(hi), 6)]
            home_map[jn] = round(float(q0), 6)

        base_section = {
            "pivot": [round(float(pivot[0]), 6), round(float(pivot[1]), 6)],
            "footprint": [0.70, 0.50] if is_mobile else [0.50, 0.50],
            "centre": [round(float(pivot[0]), 6), round(float(pivot[1]), 6)],
            "height": 0.70 if is_mobile else max(0.18, round(float(p_mount_in_base[2]), 4)),
            "groundClearance": 0.002 if is_mobile else 0.0,
            "mobile": bool(is_mobile),
            "fixedRoot": not is_mobile,
            "fixedHeading": not is_mobile,
            "frame": base_frame,
            "yaw_joint": yaw_jname,
            "standing": [],
        }

        tcp_map = {
            "tcp": {
                "link": _body_name(m, ch.ee_body_id),
                "p": r8(ch.tcp_local_pos),
                "q": r8(_mat_to_quat(ch.tcp_local_mat)),
                "source": (
                    f"site {mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, ch.tcp_site_id)}"
                    if ch.tcp_site_id is not None
                    else f"body {_body_name(m, ch.ee_body_id)} inferred TCP"
                ),
            }
        }
        arms_section = [
            {
                "id": "arm",
                "model": "grid",
                "chain": list(ch.joint_names),
                "limits": limits_map,
                "home": home_map,
                "mount": {
                    "body": _body_name(m, ch.mount_body_id),
                    "p_in_base": [round(float(v), 6) for v in p_mount_in_base],
                    "tool_offset": tool_offset,
                    "lateral": lateral,
                },
                "tcp": {
                    "site": (
                        mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, ch.tcp_site_id)
                        if ch.tcp_site_id is not None
                        else f"{_body_name(m, ch.ee_body_id)}_tcp"
                    ),
                    "tool_down": TOOL_DOWN_DEFAULT.tolist(),
                },
                "tool_offset": tool_offset,
                "lateral": lateral,
                "home_tcp": {
                    "reach": round(home_reach, 5),
                    "lift": round(home_lift, 5),
                    "joints": dict(home_map),
                },
                "lift_reference": f"grasp-site height above {base_frame}",
                "travel": {
                    "lift": round(home_lift, 5),
                    "reach": round(home_reach, 5),
                    "joints": dict(home_map),
                    "min": [-0.35, -0.25, max(0.0, round(home_lift - 0.3, 4))],
                    "max": [0.35, 0.25, round(home_lift + 0.3, 4)],
                },
                "envelope": _single_arm_envelope(
                    m,
                    d,
                    info,
                    ch,
                    is_mobile=is_mobile,
                    tool_offset=tool_offset,
                    lateral=lateral,
                    shift=shift_env,
                    floor_z=floor_z_env,
                    home_reach=home_reach,
                    home_lift=home_lift,
                    p_base=p_base_env,
                    R_base=R_base_env,
                    torso_range=torso_range_tuple,
                ),
            }
        ]
        gripper_section = {
            "openingM": _estimate_gripper_opening(m, ch),
            "openingSource": (
                "finger joint ranges " + ", ".join(ch.finger_joint_names)
                if ch.finger_joint_names
                else "default parallel gripper"
            ),
        }
        grp_joints = ([torso_section["joint"]] if torso_section else []) + list(ch.joint_names)
        kin_groups = {
            "arm": {
                "joints": grp_joints,
                "tcp": "tcp",
                "base": bool(is_mobile),
                "fingers": list(ch.finger_joint_names),
            }
        }

    profile = {
        "id": body_id,
        "display": f"Real2Sim {info.group} ({clean_slug})",
        "generated": {
            "generator": "real2sim.control.universal_lite_bridge",
            "generator_version": 3,
            "sources": [src_entry],
            "mujoco": mj.__version__,
            "numpy": np.__version__,
            "ik": {"pos_tol_m": 0.002, "rot_tol_rad": 0.034907},
        },
        "base": base_section,
        "torso": torso_section,
        "arms": arms_section,
        "gripper": gripper_section,
        "links": links,
        "cameras": cameras,
        "kinematics": {
            "frame": f"base: {base_section['frame']}",
            "joints": kin_joints,
            "base": kin_base,
            "groups": kin_groups,
            "tcp": tcp_map,
            "home": dict(arms_section[0]["home"]),
            "collision": {},
            "collisionExclude": {"pairs": [], "source": "mujoco"},
        },
    }

    if write_profile_dir is not None:
        out_dir = Path(write_profile_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{body_id}.yaml").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


# ---------------------------------------------------------------------------
# Private Evaluator Channel (writes <out>/eval.json ONLY; never exposed on port)
# ---------------------------------------------------------------------------
class _PrivateEvalTracker:
    """Tracks episode metrics and optional vision-spec goal checks privately for ``<out>/eval.json``."""

    def __init__(
        self,
        m: mj.MjModel,
        d: mj.MjData,
        robot_body_ids: set[int],
        out_dir: Path,
        *,
        episode: str,
        group: str,
        embodiment: str,
        instruction: str,
        horizon_steps: int,
        vision_json: str | Path | None = None,
    ):
        self._m = m
        self._d = d
        self._out_dir = out_dir
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._episode = episode
        self._group = group
        self._embodiment = embodiment
        self._instruction = instruction
        self._horizon_steps = int(horizon_steps)
        self._success_now = False
        self._success_step: int | None = None

        # Discover non-robot free bodies for private goal evaluation only
        self._free_bodies: list[tuple[int, str]] = []
        for j in range(m.njnt):
            if int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_FREE):
                continue
            bid = int(m.jnt_bodyid[j])
            if bid <= 0 or bid in robot_body_ids:
                continue
            self._free_bodies.append((bid, _body_name(m, bid)))
        self._init_pos = {name: d.xpos[bid].copy() for bid, name in self._free_bodies}

        self._vision_objects: list[dict[str, Any]] = []
        if vision_json is not None and Path(vision_json).is_file():
            try:
                raw = json.loads(Path(vision_json).read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    objs = raw.get("objects")
                    if isinstance(objs, list) and objs:
                        self._vision_objects = [o for o in objs if isinstance(o, dict)]
                    elif "source_xyz" in raw and "destination_xyz" in raw:
                        self._vision_objects = [raw]
            except Exception:
                self._vision_objects = []

    def _evaluate_goals(self) -> tuple[bool, list[dict[str, Any]]]:
        if not self._vision_objects or not self._free_bodies:
            return False, []
        details: list[dict[str, Any]] = []
        used: set[str] = set()
        all_ok = True
        for idx, obj in enumerate(self._vision_objects):
            src = obj.get("source_xyz")
            dst = obj.get("destination_xyz")
            if not (isinstance(src, (list, tuple)) and isinstance(dst, (list, tuple)) and len(src) >= 2 and len(dst) >= 2):
                all_ok = False
                continue
            src_xy = np.asarray(src[:2], dtype=np.float64)
            dst_xy = np.asarray(dst[:2], dtype=np.float64)
            best_bid, best_name, best_d = -1, None, 1e9
            for bid, name in self._free_bodies:
                if name in used:
                    continue
                dist = float(np.linalg.norm(self._init_pos[name][:2] - src_xy))
                if dist < best_d:
                    best_d, best_bid, best_name = dist, bid, name
            if best_name is None:
                all_ok = False
                details.append({"obj_index": idx, "matched_body": None, "ok": False})
                continue
            used.add(best_name)
            cur = self._d.xpos[best_bid].copy()
            xy_err_mm = float(np.linalg.norm(cur[:2] - dst_xy) * 1000.0)
            disp_mm = float(np.linalg.norm(cur[:2] - self._init_pos[best_name][:2]) * 1000.0)
            ok = xy_err_mm <= 40.0
            if not ok:
                all_ok = False
            details.append(
                {
                    "obj_index": idx,
                    "matched_body": best_name,
                    "goal_xy_err_mm": round(xy_err_mm, 2),
                    "disp_xy_mm": round(disp_mm, 2),
                    "ok": ok,
                }
            )
        return bool(all_ok and details), details

    def write(self, *, steps: int, ctrl_steps: int, sim_t: float) -> None:
        ok, details = self._evaluate_goals()
        self._success_now = ok
        if ok and self._success_step is None:
            self._success_step = int(steps)
        rec = {
            "episode": self._episode,
            "group": self._group,
            "embodiment": self._embodiment,
            "instruction": self._instruction,
            "steps": int(steps),
            "horizon_steps": self._horizon_steps,
            "ctrl_steps": int(ctrl_steps),
            "sim_t": round(float(sim_t), 4),
            "success_now": self._success_now,
            "success": self._success_step is not None,
            "success_step": self._success_step,
            "eval_details": details,
        }
        tmp = self._out_dir / "eval.json.tmp"
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._out_dir / "eval.json")


# ---------------------------------------------------------------------------
# Pure-Physics Steward Universal Lite Backend & HTTP RobotPort Server
# ---------------------------------------------------------------------------
class Real2SimLitePortBackend:
    """Zero-oracle-leakage MuJoCo physics backend implementing Steward Universal Lite RobotPort."""

    def __init__(
        self,
        scene_xml: str | Path,
        out_dir: str | Path,
        *,
        group: str = "auto",
        vision_json: str | Path | None = None,
        instruction: str = "",
        horizon_steps: int = 600,
        write_profile_dir: str | Path | None = None,
        slug: str | None = None,
        image_size: tuple[int, int] = (256, 256),
        keyframe: str | None = None,
    ):
        self.scene_xml = Path(scene_xml).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.instruction = str(instruction or "")
        self.horizon_steps = int(horizon_steps)
        self.image_size = (int(image_size[0]), int(image_size[1]))

        raw_slug = slug or (
            self.scene_xml.parent.name
            if self.scene_xml.stem in ("scene", "model")
            else self.scene_xml.stem
        )
        self.slug = _sanitize_slug(raw_slug)

        self.m, self.d, self.added_cameras = load_scene_with_wrist_camera(
            self.scene_xml, group=group, keyframe=keyframe
        )
        self.keyframe_used = _reset_data_default(self.m, self.d, keyframe=keyframe)
        self.info = introspect_scene(self.m, self.d, group=group)
        self.group = self.info.group
        self.profile = generate_steward_profile_for_scene(
            self.m,
            self.d,
            group=self.group,
            slug=self.slug,
            scene_path=self.scene_xml,
            write_profile_dir=write_profile_dir,
            image_size=self.image_size,
        )
        self.body_id = str(self.profile["id"])
        self.episode = f"real2sim-{self.group}-{self.slug}"

        # Camera registry (in profile order)
        self.cameras: dict[str, tuple[int, int]] = {
            str(cam["id"]): (int(cam["width"]), int(cam["height"]))
            for cam in self.profile["cameras"]
        }
        self._renderers: dict[tuple[int, int], mj.Renderer] = {}

        # Physics stepping & control state
        self.sim_dt = float(self.m.opt.timestep)
        self.dt = CONTROL_DT
        self.n_substeps = max(1, int(round(self.dt / self.sim_dt)))
        self.steps = 0
        self.sim_steps = 0
        self._toff = 0.0  # idle clock offset for synchronous robotwin port
        self.telemetry_frames = 0
        self.ctrl_log: list[np.ndarray] = []

        # Joint/alias lookup tables
        self._joint_aliases: dict[str, str] = {}
        self._grip_aliases: dict[str, str] = {}
        self._init_aliases()

        # Initialize actuator hold targets from reset state without touching d.qpos
        self._act_kinds = [_actuator_kind(self.m, a) for a in range(self.m.nu)]
        self._ctrl_hold = self._initial_ctrl_vector()
        self.d.ctrl[:] = self._ctrl_hold

        # Latched goals
        self.base_goal: tuple[float, float, float] | None = None
        self.arm_goal: tuple[np.ndarray, np.ndarray] | None = None
        self._cached_ik_goal: tuple[np.ndarray, np.ndarray] | None = None
        self._cached_ik_q: np.ndarray | None = None
        self.arm_cmd: dict[str, float] = {}
        self.closed: bool | None = None
        self.closed_sides: dict[str, bool | None] = {"L": None, "R": None}
        self.grip_steps = GRIP_SETTLE_STEPS
        self.gap_prev = self._gripper_opening()

        # Single-arm kinematics shorthand (for robocasa / libero)
        self._arm0 = self.info.arms.get("arm")
        arm0_prof = self.profile["arms"][0]
        self.shift = -float(self.profile["base"]["pivot"][0])
        self.tool_offset = float(arm0_prof.get("tool_offset", 0.0))
        self.lateral = float(self.profile["base"]["pivot"][1]) + float(arm0_prof.get("lateral", 0.0))
        self.tool_down = np.asarray(
            (arm0_prof.get("tcp") or {}).get("tool_down", TOOL_DOWN_DEFAULT),
            dtype=np.float64,
        )
        self.floor_z = float(self.info.mobile_base.floor_z) if self.info.mobile_base is not None else 0.0

        # Active IK chain for single-arm (optionally including torso lift joint)
        self._ik_jids: list[int] = []
        self._ik_qadrs: list[int] = []
        self._ik_dadrs: list[int] = []
        self._ik_aids: list[int] = []
        self._ik_qmin = np.zeros(0, dtype=np.float64)
        self._ik_qmax = np.zeros(0, dtype=np.float64)
        self._ik_qcomfort = np.zeros(0, dtype=np.float64)
        self._ik_weights = np.zeros(0, dtype=np.float64)
        self._init_single_arm_ik_chain()

        # Private evaluator channel (NEVER exposed on HTTP port)
        self._eval = _PrivateEvalTracker(
            self.m,
            self.d,
            self.info.robot_body_ids,
            self.out_dir,
            episode=self.episode,
            group=self.group,
            embodiment=self.body_id,
            instruction=self.instruction,
            horizon_steps=self.horizon_steps,
            vision_json=vision_json,
        )
        self._eval.write(steps=0, ctrl_steps=0, sim_t=float(self.d.time))
        self._finalized = False

    def _init_aliases(self) -> None:
        if self.group == "robotwin":
            for side, alt_pfx in (("L", "fl"), ("R", "fr")):
                ch = self.info.arms[side]
                for idx, jn in enumerate(ch.joint_names):
                    for alias in (f"{side}_joint{idx + 1}", f"{alt_pfx}_joint{idx + 1}"):
                        if alias != jn:
                            self._joint_aliases[alias] = jn
                flange = _body_name(self.m, ch.ee_body_id)
                tag = "L" if side == "L" else "R"
                for key in (
                    side,
                    side.lower(),
                    "left" if side == "L" else "right",
                    f"{side}_link6",
                    f"{alt_pfx}_link6",
                    flange,
                ):
                    self._grip_aliases[key] = tag
        else:
            ch = self.info.arms["arm"]
            for idx, jn in enumerate(ch.joint_names):
                alias = f"joint{idx + 1}"
                if alias != jn:
                    self._joint_aliases[alias] = jn

    def _initial_ctrl_vector(self) -> np.ndarray:
        u = np.zeros(self.m.nu, dtype=np.float64)
        for a in range(self.m.nu):
            kind = self._act_kinds[a]
            lo, hi = actuator_ctrl_limits(self.m, a)
            if kind == "position" and int(self.m.actuator_trntype[a]) in (
                int(mj.mjtTrn.mjTRN_JOINT),
                int(mj.mjtTrn.mjTRN_JOINTINPARENT),
            ):
                jid = int(self.m.actuator_trnid[a, 0])
                if 0 <= jid < self.m.njnt:
                    u[a] = float(np.clip(self.d.qpos[int(self.m.jnt_qposadr[jid])], lo, hi))
                    continue
            if abs(float(self.d.ctrl[a])) > 1e-12:
                u[a] = float(np.clip(self.d.ctrl[a], lo, hi))
            elif _is_gripper_actuator(self.m, a):
                u[a] = float(np.clip(self.d.ctrl[a], lo, hi))
            else:
                u[a] = 0.0
        return u

    def _init_single_arm_ik_chain(self) -> None:
        if self._arm0 is None:
            return
        jids: list[int] = []
        aids: list[int] = []
        los: list[float] = []
        his: list[float] = []
        weights: list[float] = []
        if (
            self.info.mobile_base is not None
            and self.info.mobile_base.torso_joint_id is not None
            and self.info.mobile_base.torso_act_id is not None
        ):
            tjid, tlo, thi = actuator_joint_and_limits(self.m, self.info.mobile_base.torso_act_id)
            jids.append(tjid)
            aids.append(self.info.mobile_base.torso_act_id)
            los.append(tlo)
            his.append(thi)
            weights.append(2.5)  # prefer arm articulation before shifting torso lift
        for jid, aid, lo, hi in zip(
            self._arm0.joint_ids, self._arm0.act_ids, self._arm0.q_min, self._arm0.q_max
        ):
            jids.append(jid)
            aids.append(aid)
            los.append(float(lo))
            his.append(float(hi))
            weights.append(1.0)
        self._ik_jids = jids
        self._ik_aids = aids
        self._ik_qadrs = [int(self.m.jnt_qposadr[j]) for j in jids]
        self._ik_dadrs = [int(self.m.jnt_dofadr[j]) for j in jids]
        self._ik_qmin = np.array(los, dtype=np.float64)
        self._ik_qmax = np.array(his, dtype=np.float64)
        self._ik_qcomfort = np.array([float(self.d.qpos[qa]) for qa in self._ik_qadrs], dtype=np.float64)
        self._ik_weights = np.array(weights, dtype=np.float64)

    # ------------------------------------------------------------------ kinematics & state
    @property
    def stamp(self) -> float:
        return float(self.d.time) + float(self._toff)

    def _episode_done(self) -> bool:
        return int(self.steps) >= int(self.horizon_steps)

    def step_metadata(self) -> dict[str, Any]:
        remaining = max(0, int(self.horizon_steps) - int(self.steps))
        return {
            "steps": int(self.steps),
            "horizon_steps": int(self.horizon_steps),
            "remaining_steps": remaining,
            "done": self._episode_done(),
        }

    def _base_frame(self) -> tuple[np.ndarray, np.ndarray]:
        if self.info.mobile_base is not None:
            bid = self.info.mobile_base.base_body_id
            return self.d.xpos[bid].copy(), self.d.xmat[bid].reshape(3, 3).copy()
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)

    def base_pose(self) -> tuple[float, float, float]:
        if self.group != "robocasa" or self.info.mobile_base is None:
            return 0.0, 0.0, 0.0
        p, R = self._base_frame()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        px, py = self.info.mobile_base.pivot
        c, s = math.cos(yaw), math.sin(yaw)
        ox = float(p[0]) + px * c - py * s
        oy = float(p[1]) + px * s + py * c
        return ox, oy, yaw

    def odometry(self) -> dict[str, Any]:
        x, y, yaw = self.base_pose()
        return {"x": x, "y": y, "yaw": yaw, "sigma": {"pos": 0.0, "yaw": 0.0}}

    def _tcp_world(self, side: str = "arm") -> tuple[np.ndarray, np.ndarray]:
        ch = self.info.arms[side]
        if ch.tcp_site_id is not None and ch.tcp_site_id >= 0:
            return (
                self.d.site_xpos[ch.tcp_site_id].copy(),
                self.d.site_xmat[ch.tcp_site_id].reshape(3, 3).copy(),
            )
        R_b = self.d.xmat[ch.ee_body_id].reshape(3, 3)
        p_b = self.d.xpos[ch.ee_body_id]
        return p_b + R_b @ ch.tcp_local_pos, R_b @ ch.tcp_local_mat

    def virtual_joints(self) -> dict[str, float]:
        p0, R0 = self._base_frame()
        p_tcp, R_tcp = self._tcp_world("arm")
        p_rel = R0.T @ (p_tcp - p0)
        Rt = R0.T @ R_tcp @ self.tool_down.T
        return {
            "lift": float(p_tcp[2] - self.floor_z),
            "reach": float(p_rel[0] + self.shift - self.tool_offset),
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])),
            "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, float(Rt[2, 0]))))),
        }

    def joints(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.group == "robocasa":
            out.update(self.virtual_joints())
        for jid, jname in zip(self.info.all_reported_joint_ids, self.info.all_reported_joint_names):
            out[jname] = float(self.d.qpos[int(self.m.jnt_qposadr[jid])])
        if self.group == "robotwin":
            for alias, real_name in self._joint_aliases.items():
                if real_name in out:
                    out[alias] = out[real_name]
            out["lift"] = ROBOTWIN_LIFT_HOME
        return out

    def _gripper_opening(self, side: str = "arm") -> float:
        ch = self.info.arms.get(side)
        if ch is None:
            return 0.0
        if ch.finger_joint_ids:
            return float(
                sum(abs(float(self.d.qpos[int(self.m.jnt_qposadr[j])])) for j in ch.finger_joint_ids)
            )
        if ch.gripper_act_ids:
            # Estimate opening fraction from actuator ctrl when no slide finger joints exist
            fracs = []
            for idx, aid in enumerate(ch.gripper_act_ids):
                lo = float(ch.gripper_close_ctrl[idx])
                hi = float(ch.gripper_open_ctrl[idx])
                if abs(hi - lo) > 1e-6:
                    fracs.append(float(np.clip((self.d.ctrl[aid] - lo) / (hi - lo), 0.0, 1.0)))
            return 0.08 * (float(np.mean(fracs)) if fracs else 0.0)
        return 0.0

    def ee_contact(self) -> dict[str, Any]:
        """Pure-physics external wrist force & dual-finger tactile flags via ``mujoco.mj_contactForce``.

        Inspects only contacts between EE/finger geoms and non-robot geoms; never reads or emits
        object names, body IDs, or evaluator state.
        """
        net = np.zeros(3, dtype=np.float64)
        grip_force = 0.0
        left_hit = False
        right_hit = False
        wrench = np.zeros(6, dtype=np.float64)
        ee_geoms = self.info.all_ee_geom_ids
        robot_geoms = self.info.robot_geom_ids
        lf_geoms = self.info.all_left_finger_geom_ids
        rf_geoms = self.info.all_right_finger_geom_ids

        for i in range(int(self.d.ncon)):
            c = self.d.contact[i]
            if int(getattr(c, "exclude", 0)) != 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in ee_geoms and g2 not in robot_geoms:
                ee_g, sign = g1, -1.0
            elif g2 in ee_geoms and g1 not in robot_geoms:
                ee_g, sign = g2, 1.0
            else:
                continue
            mj.mj_contactForce(self.m, self.d, i, wrench)
            f_world = sign * (c.frame.reshape(3, 3).T @ wrench[:3])
            net += f_world
            fn = float(np.linalg.norm(wrench[:3]))
            if ee_g in lf_geoms and fn > 0.05:
                left_hit = True
                grip_force += fn
            if ee_g in rf_geoms and fn > 0.05:
                right_hit = True
                grip_force += fn

        net_n = float(np.linalg.norm(net))
        return {
            "net_force_n": round(net_n, 3),
            "net_force_xyz": [round(float(v), 3) for v in net],
            "grip_force_n": round(grip_force, 3),
            "in_contact": bool(net_n >= 0.5 or left_hit or right_hit),
            "left_finger_contact": bool(left_hit),
            "right_finger_contact": bool(right_hit),
            "finger_contact_both": bool(left_hit and right_hit),
        }

    def _gripper_payload(self, ec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.group == "robotwin":
            grippers: dict[str, Any] = {}
            for side in ("L", "R"):
                ch = self.info.arms[side]
                closed = self.closed_sides[side]
                state = None if closed is None else ("closed" if closed else "open")
                opening = self._gripper_opening(side)
                holding = bool(closed and opening > FINGER_HOLD_GAP_M)
                fq = [float(self.d.qpos[int(self.m.jnt_qposadr[j])]) for j in ch.finger_joint_ids]
                grippers[f"{side}_link6"] = {
                    "state": state,
                    "holding": holding,
                    "openingM": round(opening, 6),
                    "fingerQpos": fq,
                }
            agg_holding = bool(grippers["L_link6"]["holding"] or grippers["R_link6"]["holding"])
            l_st, r_st = grippers["L_link6"]["state"], grippers["R_link6"]["state"]
            agg_state = l_st if l_st == r_st else (l_st or r_st)
            summary = {"state": agg_state, "holding": agg_holding, "left": grippers["L_link6"], "right": grippers["R_link6"]}
            return grippers, summary

        ch = self.info.arms["arm"]
        fq = [float(self.d.qpos[int(self.m.jnt_qposadr[j])]) for j in ch.finger_joint_ids]
        state = None if self.closed is None else ("closed" if self.closed else "open")
        opening = self._gripper_opening("arm")
        settled = self.grip_steps >= 3 and abs(opening - self.gap_prev) < FINGER_SETTLE_M
        holding = bool(
            self.closed
            and settled
            and (opening > FINGER_HOLD_GAP_M or ec["finger_contact_both"])
        )
        g = {"state": state, "holding": holding, "openingM": round(opening, 6), "fingerQpos": fq}
        return {"gripper": g}, g

    def camera_fovy(self, cam: str) -> float:
        cid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_CAMERA, cam)
        if cid < 0:
            raise KeyError(f"unknown camera {cam!r}")
        return float(self.m.cam_fovy[cid])

    def _camera_intrinsics_entry(self, cam: str, w: int, h: int) -> dict[str, Any]:
        fovy = self.camera_fovy(cam)
        f = h / (2.0 * math.tan(math.radians(fovy) * 0.5))
        K = [[f, 0.0, (w - 1) * 0.5], [0.0, f, (h - 1) * 0.5], [0.0, 0.0, 1.0]]
        return {
            "id": cam,
            "intrinsics": {"width": w, "height": h, "fovy": fovy},
            "intrinsic_cv": K,
        }

    # ------------------------------------------------------------------ HTTP route payloads
    def identity(self) -> dict[str, Any]:
        base_p = self.profile["base"]
        base_fields = ("footprint", "centre", "pivot", "height", "groundClearance", "fixedRoot", "fixedHeading")
        out: dict[str, Any] = {
            "robotId": "robot-1",
            "embodiment": self.body_id,
            "joints": list(self.info.all_reported_joint_names),
            "aliases": dict(self._joint_aliases),
            "cameras": list(self.cameras),
            "instruction": self.instruction,
            "horizon_steps": self.horizon_steps,
            "base": {k: base_p[k] for k in base_fields if k in base_p},
        }
        if self.group == "robocasa":
            out["tcpControl"] = "absolute"
        elif self.group == "robotwin":
            out["joints"] = list(self.info.arms["L"].joint_names) + list(self.info.arms["R"].joint_names)
            out["grippers"] = {
                "left": _body_name(self.m, self.info.arms["L"].ee_body_id),
                "right": _body_name(self.m, self.info.arms["R"].ee_body_id),
            }
            out["action"] = "RoboTwin take_action(qpos, 14)"
        return out

    def proprioception(self) -> dict[str, Any]:
        ec = self.ee_contact()
        grippers, gripper = self._gripper_payload(ec)
        odom = self.odometry()
        frame: dict[str, Any] = {
            "stamp": self.stamp,
            "episode": self.episode,
            "odometry": odom,
            "joints": self.joints(),
            "grippers": grippers,
            "gripper": gripper,
            "ee_contact": ec,
            **self.step_metadata(),
            "cameras": [self._camera_intrinsics_entry(c, w, h) for c, (w, h) in self.cameras.items()],
            "imaging": "rgbd",
            "masks": False,
        }
        if self.group == "robocasa":
            T_bp = _odom_base_matrix(odom)
            p_w, R_w = self._tcp_world("arm")
            p_b = T_bp[:3, :3].T @ (p_w - T_bp[:3, 3])
            R_b = T_bp[:3, :3].T @ R_w
            frame["tcpInBase"] = {"p": p_b.tolist(), "q": _mat_to_quat(R_b)}
            frame["tcpAtTarget"] = bool(
                self.arm_goal is not None
                and float(np.linalg.norm(p_w - self.arm_goal[0])) <= ARM_AT_TARGET_M
                and float(np.linalg.norm(_rotvec(self.arm_goal[1] @ R_w.T))) <= ARM_AT_TARGET_RAD
            )
        return frame

    def sensors(self) -> dict[str, Any]:
        return self.proprioception()

    def kinematics(self) -> dict[str, Any]:
        poses: dict[str, np.ndarray] = {}
        for c in self.cameras:
            cid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_CAMERA, c)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3) @ MJ_TO_OPENCV
            T[:3, 3] = self.d.cam_xpos[cid]
            poses[c] = T
        ref = next(iter(self.cameras))
        inv_ref = np.linalg.inv(poses[ref])
        return {
            "stamp": self.stamp,
            "reference_camera": ref,
            "calibration_source": "rig_calibration",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "odometry": self.odometry(),
            "joint_encoders": self.joints(),
            "views": {
                c: {
                    "camera_to_reference": np.round(inv_ref @ poses[c], 12).tolist(),
                    "width": w,
                    "height": h,
                }
                for c, (w, h) in self.cameras.items()
            },
        }

    # ------------------------------------------------------------------ rendering (thread-local GL)
    def _get_renderer(self, width: int, height: int) -> mj.Renderer:
        key = (int(width), int(height))
        r = self._renderers.get(key)
        if r is None:
            self.m.vis.global_.offwidth = max(int(self.m.vis.global_.offwidth), key[0])
            self.m.vis.global_.offheight = max(int(self.m.vis.global_.offheight), key[1])
            r = mj.Renderer(self.m, height=key[1], width=key[0])
            self._renderers[key] = r
        return r

    def render_rgbd(self, cam: str) -> tuple[np.ndarray, np.ndarray]:
        if cam not in self.cameras:
            raise KeyError(f"unknown camera {cam!r}; available: {list(self.cameras)}")
        w, h = self.cameras[cam]
        r = self._get_renderer(w, h)
        r.update_scene(self.d, camera=cam)
        r.disable_depth_rendering()
        rgb = np.ascontiguousarray(r.render(), dtype=np.uint8)
        r.enable_depth_rendering()
        depth_m = np.asarray(r.render(), dtype=np.float64)
        r.disable_depth_rendering()
        return rgb, depth_m

    def rgbd(self, cam: str | None) -> bytes:
        cid = cam or next(iter(self.cameras))
        rgb, metres = self.render_rgbd(cid)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where(np.isfinite(mm) & (mm > 0.0) & (mm <= 65535.0), mm, 0.0).astype(np.uint16)
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez(
            buf,
            camera=np.array(cid),
            rgb=rgb,
            depth=depth_mm,
            fovy=np.float32(self.camera_fovy(cid)),
            header=np.array(json.dumps(header)),
        )
        return buf.getvalue()

    def camera_png(self, cam: str | None, width: str | int | None = None, height: str | int | None = None) -> bytes:
        cid = cam or next(iter(self.cameras))
        rgb, _ = self.render_rgbd(cid)
        img = Image.fromarray(rgb)
        tw = int(width) if width is not None else img.size[0]
        th = int(height) if height is not None else img.size[1]
        if tw <= 0 or th <= 0:
            raise UnsupportedCommand("width and height must be positive")
        if img.size != (tw, th):
            img = img.resize((tw, th))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ------------------------------------------------------------------ commands & control
    def _hold_current_pose(self, scope: str = "all") -> None:
        if scope in ("all", "base"):
            self.base_goal = None
            if self.info.mobile_base is not None:
                for jid, aid in (
                    (self.info.mobile_base.x_joint_id, self.info.mobile_base.x_act_id),
                    (self.info.mobile_base.y_joint_id, self.info.mobile_base.y_act_id),
                    (self.info.mobile_base.yaw_joint_id, self.info.mobile_base.yaw_act_id),
                ):
                    if aid is None:
                        continue
                    if self._act_kinds[aid] == "position" and jid is not None:
                        lo, hi = actuator_ctrl_limits(self.m, aid)
                        self._ctrl_hold[aid] = float(np.clip(self.d.qpos[int(self.m.jnt_qposadr[jid])], lo, hi))
                    else:
                        self._ctrl_hold[aid] = 0.0
        if scope in ("all", "arm"):
            self.arm_goal = None
            self._cached_ik_goal = None
            self._cached_ik_q = None
            self.arm_cmd = {}
            for jid, aid in zip(self._ik_jids, self._ik_aids):
                if self._act_kinds[aid] == "position":
                    lo, hi = actuator_ctrl_limits(self.m, aid)
                    self._ctrl_hold[aid] = float(np.clip(self.d.qpos[int(self.m.jnt_qposadr[jid])], lo, hi))
                else:
                    self._ctrl_hold[aid] = 0.0

    def _parse_grip_str(self, raw: Any, key: str = "gripper") -> bool:
        val = next(iter(raw.values())) if isinstance(raw, dict) and len(raw) == 1 else raw
        if val == "close":
            return True
        if val == "open":
            return False
        raise UnsupportedCommand(f"{key}: expected 'open' or 'close', got {raw!r}")

    def command(self, cmd: Any) -> dict[str, Any]:
        if not isinstance(cmd, dict):
            raise UnsupportedCommand("command body must be a JSON object")
        if self._episode_done():
            raise EpisodeOver(f"episode over at step {self.steps} (horizon {self.horizon_steps})")

        if self.group == "robocasa":
            return self._command_robocasa(cmd)
        if self.group == "libero":
            return self._command_libero(cmd)
        return self._command_robotwin(cmd)

    def _command_robocasa(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if set(cmd) == {"tcpHold"}:
            self._hold_current_pose("arm")
            return {"ok": True, "t": self.stamp, "gripper_steps_consumed": 0, **self.step_metadata()}
        if "hold" in cmd or "cancel" in cmd:
            extra = sorted(set(cmd) - {"hold", "cancel"})
            if extra:
                raise UnsupportedCommand(f"cannot combine hold/cancel with {extra}")
            key = "hold" if "hold" in cmd else "cancel"
            val = cmd[key]
            if val is True or val == "all":
                scope = "all"
            elif val in ("arm", "base"):
                scope = str(val)
            else:
                raise UnsupportedCommand(f"{key}: expected True, 'all', 'arm', or 'base', got {val!r}")
            self._hold_current_pose(scope)
            return {
                "ok": True,
                "t": self.stamp,
                "held": scope,
                "gripper_steps_consumed": 0,
                **self.step_metadata(),
            }

        allowed = {*PLANAR_JOINTS, "joints", "base", "gripper", "tcp", "keep_arm"}
        unknown = sorted(set(cmd) - allowed)
        joints_raw = cmd.get("joints")
        if joints_raw is not None and not isinstance(joints_raw, dict):
            raise UnsupportedCommand("joints must be a mapping")
        joints = dict(joints_raw or {})
        unknown += sorted(set(joints) - set(PLANAR_JOINTS))
        if unknown:
            raise UnsupportedCommand(f"unsupported robocasa command keys: {sorted(set(unknown))}")
        if "keep_arm" in cmd and not isinstance(cmd["keep_arm"], bool):
            raise UnsupportedCommand("keep_arm must be a boolean")
        keep_arm = bool(cmd.get("keep_arm", False))

        planar: dict[str, float] = {}
        for k in PLANAR_JOINTS:
            if k in cmd:
                if not _is_finite_number(cmd[k]):
                    raise UnsupportedCommand(f"non-finite {k}: {cmd[k]!r}")
                planar[k] = float(cmd[k])
        for k, v in joints.items():
            if not _is_finite_number(v):
                raise UnsupportedCommand(f"non-finite joints.{k}: {v!r}")
            planar[k] = float(v)

        has_tcp = "tcp" in cmd
        if has_tcp and (planar or bool(joints)):
            raise UnsupportedCommand("cannot combine 'tcp' with planar/joints targets")

        tcp_goal: tuple[np.ndarray, np.ndarray] | None = None
        if has_tcp:
            step = cmd["tcp"]
            if not isinstance(step, dict) or step.get("action") != "move_tcp" or step.get("frame") != "base":
                raise UnsupportedCommand("expected tcp={action:'move_tcp', frame:'base', position, orientation}")
            p_raw, q_raw = step.get("position"), step.get("orientation")
            if (
                not isinstance(p_raw, (list, tuple)) or len(p_raw) != 3 or not all(_is_finite_number(v) for v in p_raw)
                or not isinstance(q_raw, (list, tuple)) or len(q_raw) != 4 or not all(_is_finite_number(v) for v in q_raw)
            ):
                raise UnsupportedCommand("invalid TCP position or quaternion")
            p_loc = np.array([float(v) for v in p_raw], dtype=np.float64)
            q_loc = np.array([float(v) for v in q_raw], dtype=np.float64)
            if abs(float(np.linalg.norm(q_loc)) - 1.0) > 1e-4:
                raise UnsupportedCommand("TCP orientation must be a unit quaternion [w, x, y, z]")
            T_bp = _odom_base_matrix(self.odometry())
            tcp_goal = (T_bp[:3, 3] + T_bp[:3, :3] @ p_loc, T_bp[:3, :3] @ _quat_to_mat(q_loc))

        has_base = "base" in cmd
        base_goal: tuple[float, float, float] | None = None
        if has_base:
            b = cmd["base"]
            if not isinstance(b, (list, tuple)) or len(b) != 3 or not all(_is_finite_number(v) for v in b):
                raise UnsupportedCommand("base must be [x, y, yaw] of finite numbers")
            base_goal = (float(b[0]), float(b[1]), float(b[2]))

        # Validate gripper BEFORE mutating any arm/base control state so rejected requests are atomic
        parsed_closed: bool | None = None
        if "gripper" in cmd:
            parsed_closed = self._parse_grip_str(cmd["gripper"], "gripper")

        has_arm = bool(planar) or has_tcp
        preserve_arm = keep_arm and ("gripper" in cmd) and not has_arm and not has_base
        if not has_arm and not preserve_arm:
            self._hold_current_pose("arm")
        if not has_base:
            self._hold_current_pose("base")

        if has_tcp and tcp_goal is not None:
            self.arm_cmd = {}
            self.arm_goal = tcp_goal
            self._cached_ik_goal = None
        elif planar:
            v = {**self.virtual_joints(), "wrist_pitch": 0.0, **(self.arm_cmd if self.arm_goal is not None else {}), **planar}
            self.arm_cmd = {k: v[k] for k in PLANAR_JOINTS}
            p0, R0 = self._base_frame()
            p = p0 + R0 @ np.array([self.tool_offset + v["reach"] - self.shift, self.lateral, 0.0], dtype=np.float64)
            p[2] = self.floor_z + v["lift"]
            R = R0 @ _rot_z(v["wrist_yaw"]) @ _rot_y(-v["wrist_pitch"]) @ _rot_x(v["wrist_roll"]) @ self.tool_down
            self.arm_goal = (p, R)
            self._cached_ik_goal = None
        if has_base and base_goal is not None:
            self.base_goal = base_goal

        gripper_steps_consumed = 0
        if parsed_closed is not None:
            changed = parsed_closed != self.closed
            self.closed = parsed_closed
            if changed:
                self.grip_steps = 0
                steps_before = int(self.steps)
                for _ in range(GRIP_SETTLE_STEPS):
                    try:
                        self.wait_until(None, self.dt, 60.0)
                    except EpisodeOver:
                        break
                    if self.grip_steps >= 3 and abs(self._gripper_opening("arm") - self.gap_prev) < FINGER_SETTLE_M:
                        break
                gripper_steps_consumed = max(0, int(self.steps) - steps_before)

        return {
            "ok": True,
            "t": self.stamp,
            "gripper_steps_consumed": gripper_steps_consumed,
            **self.step_metadata(),
        }

    def _command_libero(self, cmd: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise UnsupportedCommand(f"unsupported libero command keys: {unknown}")
        if not cmd:
            raise UnsupportedCommand("empty command")
        new_arm_goal: tuple[np.ndarray, np.ndarray] | None = None
        if "tcp" in cmd:
            try:
                T = np.asarray(cmd["tcp"], dtype=np.float64).reshape(4, 4)
            except (TypeError, ValueError) as exc:
                raise UnsupportedCommand(f"tcp must be a 4x4 matrix: {exc}") from exc
            if not np.all(np.isfinite(T)):
                raise UnsupportedCommand("tcp contains non-finite values")
            new_arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
        parsed_closed: bool | None = None
        if "gripper" in cmd:
            parsed_closed = self._parse_grip_str(cmd["gripper"], "gripper")

        # Commit validated state atomically
        if new_arm_goal is not None:
            self.arm_goal = new_arm_goal
            self._cached_ik_goal = None
        if parsed_closed is not None:
            if parsed_closed != self.closed:
                self.grip_steps = 0
            self.closed = parsed_closed
        return {"ok": True, "t": self.stamp, **self.step_metadata()}

    def _command_robotwin(self, cmd: dict[str, Any]) -> dict[str, Any]:
        extra = sorted(set(cmd) - {"joints", "gripper", "base"})
        if extra:
            raise UnsupportedCommand(f"unsupported robotwin command keys: {extra}")
        if "base" in cmd:
            b = cmd["base"]
            if not isinstance(b, (list, tuple)) or len(b) != 3 or not all(_is_finite_number(v) for v in b):
                raise UnsupportedCommand("base must be finite [x, y, yaw]")
            if max(abs(float(v)) for v in b) > ROBOTWIN_BASE_TOL:
                raise UnsupportedCommand("fixed-root dual-arm robot cannot move base")

        valid_joint_set = set(self.info.arms["L"].joint_names) | set(self.info.arms["R"].joint_names)
        j_in = cmd.get("joints")
        if j_in is not None and not isinstance(j_in, dict):
            raise UnsupportedCommand("joints must be a mapping")
        j_dict = dict(j_in or {})
        if "lift" in j_dict:
            lv = j_dict.pop("lift")
            if not _is_finite_number(lv) or abs(float(lv) - ROBOTWIN_LIFT_HOME) > ROBOTWIN_LIFT_TOL:
                raise UnsupportedCommand(f"fixed torso lift must remain {ROBOTWIN_LIFT_HOME}")

        resolved_joints: dict[str, float] = {}
        for k, v in j_dict.items():
            real_name = self._joint_aliases.get(k, k)
            if real_name not in valid_joint_set:
                raise UnsupportedCommand(f"unknown dual-arm joint {k!r}")
            if not _is_finite_number(v):
                raise UnsupportedCommand(f"non-finite target for joint {k!r}")
            resolved_joints[real_name] = float(v)

        grip_in = cmd.get("gripper")
        grip_targets: dict[str, float] = {}  # side ("L"/"R") -> open fraction [0..1]
        if grip_in is not None:
            if not isinstance(grip_in, dict):
                raise UnsupportedCommand("gripper must be a dict mapping arm side to open|close|[0..1]")
            for gk, gv in grip_in.items():
                side = self._grip_aliases.get(gk)
                if side is None:
                    raise UnsupportedCommand(f"unknown gripper {gk!r}")
                if isinstance(gv, str):
                    if gv == "open":
                        grip_targets[side] = 1.0
                    elif gv == "close":
                        grip_targets[side] = 0.0
                    else:
                        raise UnsupportedCommand(f"invalid gripper state {gv!r}")
                elif _is_finite_number(gv):
                    grip_targets[side] = float(np.clip(float(gv), 0.0, 1.0))
                else:
                    raise UnsupportedCommand(f"invalid gripper value {gv!r}")

        if not resolved_joints and not grip_targets:
            return {"ok": True, "t": self.stamp, "simSteps": 0, **self.step_metadata()}

        u0 = self._ctrl_hold.copy()
        u1 = u0.copy()
        max_delta = 0.0
        for side in ("L", "R"):
            ch = self.info.arms[side]
            for idx, (jn, aid) in enumerate(zip(ch.joint_names, ch.act_ids)):
                if jn in resolved_joints:
                    val = float(np.clip(resolved_joints[jn], ch.q_min[idx], ch.q_max[idx]))
                    max_delta = max(max_delta, abs(val - float(self.d.qpos[ch.qpos_adrs[idx]])))
                    u1[aid] = val
            if side in grip_targets:
                frac = grip_targets[side]
                self.closed_sides[side] = frac < 0.5
                if ch.gripper_act_ids:
                    vals = (1.0 - frac) * ch.gripper_close_ctrl + frac * ch.gripper_open_ctrl
                    for idx, aid in enumerate(ch.gripper_act_ids):
                        u1[aid] = float(vals[idx])

        dur_s = float(np.clip(max(0.25, max_delta / 1.5), 0.25, 1.2))
        n_steps = max(1, int(round(dur_s / self.sim_dt)))
        for k in range(1, n_steps + 1):
            s = smoothstep5(k / float(n_steps))
            u_sub = (1.0 - s) * u0 + s * u1
            self.d.ctrl[:] = u_sub
            mj.mj_step(self.m, self.d)
            self.ctrl_log.append(u_sub.copy())
            self.sim_steps += 1
        # Extra brief settle if gripper moved
        settle_n = max(1, int(round(0.15 / self.sim_dt))) if grip_targets else 0
        for _ in range(settle_n):
            self.d.ctrl[:] = u1
            mj.mj_step(self.m, self.d)
            self.ctrl_log.append(u1.copy())
            self.sim_steps += 1

        self._ctrl_hold = u1.copy()
        self.steps += 1
        self._eval.write(steps=self.steps, ctrl_steps=len(self.ctrl_log), sim_t=float(self.d.time))
        return {
            "ok": True,
            "t": self.stamp,
            "simSteps": int(n_steps + settle_n),
            **self.step_metadata(),
        }

    # ------------------------------------------------------------------ 6-DoF DLS-IK & physics step
    def _solve_single_arm_ik(self, p_goal: np.ndarray, R_goal: np.ndarray, *, max_iters: int = 45) -> np.ndarray:
        """Solve 6-DoF SE(3) DLS-IK for the single arm (plus optional torso lift) from live state."""
        ch = self._arm0
        assert ch is not None
        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        q = np.array([float(dk.qpos[qa]) for qa in self._ik_qadrs], dtype=np.float64)
        q = np.clip(q, self._ik_qmin, self._ik_qmax)

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        ori_w = 0.40

        for _ in range(max_iters):
            for idx, qa in enumerate(self._ik_qadrs):
                dk.qpos[qa] = q[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            if ch.tcp_site_id is not None and ch.tcp_site_id >= 0:
                p_cur = dk.site_xpos[ch.tcp_site_id].copy()
                R_cur = dk.site_xmat[ch.tcp_site_id].reshape(3, 3).copy()
                mj.mj_jacSite(self.m, dk, jacp, jacr, ch.tcp_site_id)
            else:
                R_b = dk.xmat[ch.ee_body_id].reshape(3, 3)
                p_cur = dk.xpos[ch.ee_body_id] + R_b @ ch.tcp_local_pos
                R_cur = R_b @ ch.tcp_local_mat
                mj.mj_jac(self.m, dk, jacp, jacr, p_cur, ch.ee_body_id)

            e_p = p_goal - p_cur
            e_r = rot_error_vec(R_cur, R_goal)
            if float(np.linalg.norm(e_p)) < 0.001 and float(np.linalg.norm(e_r)) < 0.008:
                break
            Jp = jacp[:, self._ik_dadrs]
            Jr = jacr[:, self._ik_dadrs]
            J = np.vstack([Jp, ori_w * Jr])
            err = np.concatenate([e_p, ori_w * e_r])
            q = dls_nullspace_step(
                J,
                err,
                q,
                self._ik_qcomfort,
                self._ik_qmin,
                self._ik_qmax,
                damping=0.025,
                null_gain=0.10,
                max_step=0.25,
                joint_weights=self._ik_weights,
            )
        return q

    def _compute_control_tick(self) -> np.ndarray:
        """Compute actuator target vector for the next 20 Hz control tick."""
        u = self._ctrl_hold.copy()

        # 1. Mobile base tracking (robocasa)
        base_moved = False
        if self.group == "robocasa" and self.base_goal is not None and self.info.mobile_base is not None:
            mb = self.info.mobile_base
            x, y, yaw = self.base_pose()
            ex = self.base_goal[0] - x
            ey = self.base_goal[1] - y
            eyaw = _wrap_pi(self.base_goal[2] - yaw)
            if math.hypot(ex, ey) <= BASE_AT_TARGET_M and abs(eyaw) <= BASE_AT_TARGET_RAD:
                self._hold_current_pose("base")
                u = self._ctrl_hold.copy()
            else:
                base_moved = True
                max_lin = 0.45 * self.dt
                max_ang = 1.20 * self.dt
                dist_xy = math.hypot(ex, ey)
                scale_xy = min(1.0, max_lin / max(dist_xy, 1e-9))
                step_xy_world = np.array([ex * scale_xy, ey * scale_xy, 0.0], dtype=np.float64)
                err_xy_world = np.array([ex, ey, 0.0], dtype=np.float64)
                dyaw_step = float(np.clip(eyaw, -max_ang, max_ang))
                for jid, aid, is_rot in (
                    (mb.x_joint_id, mb.x_act_id, False),
                    (mb.y_joint_id, mb.y_act_id, False),
                    (mb.yaw_joint_id, mb.yaw_act_id, True),
                ):
                    if aid is None or jid is None:
                        continue
                    ax = self.d.xaxis[jid]
                    if is_rot:
                        sign_z = 1.0 if float(ax[2]) >= 0.0 else -1.0
                        err_val = eyaw * sign_z
                        step_val = dyaw_step * sign_z
                    else:
                        err_val = float(np.dot(err_xy_world, ax))
                        step_val = float(np.dot(step_xy_world, ax))
                    lo, hi = actuator_ctrl_limits(self.m, aid)
                    kind = self._act_kinds[aid]
                    q_cur = float(self.d.qpos[int(self.m.jnt_qposadr[jid])])
                    qd_cur = float(self.d.qvel[int(self.m.jnt_dofadr[jid])])
                    if kind == "position":
                        q_ref = float(np.clip(self._ctrl_hold[aid], q_cur - 0.05, q_cur + 0.05))
                        u[aid] = float(np.clip(q_ref + step_val, lo, hi))
                    elif kind == "velocity":
                        u[aid] = float(np.clip(step_val / self.dt, lo, hi))
                    else:
                        u[aid] = float(np.clip(80.0 * err_val - 12.0 * qd_cur, lo, hi))

        # 2. Single-arm 6-DoF TCP tracking (robocasa & libero)
        if self.arm_goal is not None and self._arm0 is not None and self._ik_aids:
            p_goal, R_goal = self.arm_goal
            need_resolve = (
                base_moved
                or self._cached_ik_q is None
                or self._cached_ik_goal is None
                or float(np.linalg.norm(p_goal - self._cached_ik_goal[0])) > 1e-6
                or float(np.linalg.norm(R_goal - self._cached_ik_goal[1])) > 1e-6
            )
            if need_resolve:
                self._cached_ik_q = self._solve_single_arm_ik(p_goal, R_goal)
                self._cached_ik_goal = (p_goal.copy(), R_goal.copy())
            q_tgt = self._cached_ik_q
            assert q_tgt is not None
            max_dq = 2.2 * self.dt
            for idx, (jid, aid) in enumerate(zip(self._ik_jids, self._ik_aids)):
                lo, hi = actuator_ctrl_limits(self.m, aid)
                q_cur = float(self.d.qpos[int(self.m.jnt_qposadr[jid])])
                dof = int(self.m.jnt_dofadr[jid])
                qd_cur = float(self.d.qvel[dof])
                kind = self._act_kinds[aid]
                if kind == "position":
                    # Rate-limit around current hold setpoint + exact qfrc_bias/kp gravity-sag feedforward
                    kp = float(self.m.actuator_gainprm[aid, 0])
                    grav_ff = float(np.clip(self.d.qfrc_bias[dof] / kp, -0.20, 0.20)) if kp > 1.0 else 0.0
                    q_des_eff = float(np.clip(q_tgt[idx] + grav_ff, lo, hi))
                    q_ref = float(np.clip(self._ctrl_hold[aid], q_cur + grav_ff - 0.20, q_cur + grav_ff + 0.20))
                    dq = float(np.clip(q_des_eff - q_ref, -max_dq, max_dq))
                    u[aid] = float(np.clip(q_ref + dq, lo, hi))
                elif kind == "velocity":
                    u[aid] = float(np.clip(4.0 * (q_tgt[idx] - q_cur), lo, hi))
                else:
                    u[aid] = float(np.clip(120.0 * (q_tgt[idx] - q_cur) - 16.0 * qd_cur + float(self.d.qfrc_bias[dof]), lo, hi))

        # 3. Single-arm gripper tracking
        if self.closed is not None and self._arm0 is not None and self._arm0.gripper_act_ids:
            vals = self._arm0.gripper_close_ctrl if self.closed else self._arm0.gripper_open_ctrl
            for idx, aid in enumerate(self._arm0.gripper_act_ids):
                u[aid] = float(vals[idx])

        return u

    def wait_until(self, until: float | None, seconds: float, wall_timeout: float) -> float:
        if self._episode_done():
            raise EpisodeOver(f"episode over at step {self.steps} (horizon {self.horizon_steps})")

        if self.group == "robotwin":
            now = self.stamp
            target = (now if until is None else float(until)) + float(seconds)
            if target > now:
                self._toff += target - now
            return self.stamp

        start_t = float(self.d.time)
        target = (start_t if until is None else float(until)) + float(seconds)
        max_ticks = max(1, int(math.ceil(max(0.0, target - start_t) / self.dt)) + 2)
        deadline = time.monotonic() + float(wall_timeout)
        ticks_taken = 0
        while float(self.d.time) < target - 1e-9 and ticks_taken < max_ticks:
            if self._episode_done():
                self._eval.write(steps=self.steps, ctrl_steps=len(self.ctrl_log), sim_t=float(self.d.time))
                raise EpisodeOver(f"episode over at step {self.steps} (horizon {self.horizon_steps})")
            self.gap_prev = self._gripper_opening("arm")
            u_start = self._ctrl_hold.copy()
            u_end = self._compute_control_tick()
            for sub in range(self.n_substeps):
                alpha = (sub + 1) / float(self.n_substeps)
                u_sub = (1.0 - alpha) * u_start + alpha * u_end
                self.d.ctrl[:] = u_sub
                mj.mj_step(self.m, self.d)
                self.ctrl_log.append(u_sub.copy())
                self.sim_steps += 1
            self._ctrl_hold = u_end.copy()
            self.steps += 1
            self.grip_steps += 1
            ticks_taken += 1
            self._eval.write(steps=self.steps, ctrl_steps=len(self.ctrl_log), sim_t=float(self.d.time))
            if time.monotonic() > deadline:
                raise TimeoutError("clock wait timed out")
        return self.stamp

    def telemetry(self, _body: Any) -> None:
        self.telemetry_frames += 1

    # ------------------------------------------------------------------ persistence & cleanup
    def export_student_ctrl(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else (self.out_dir / "student_ctrl.npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.ctrl_log:
            arr = np.asarray(self.ctrl_log, dtype=np.float64)
        else:
            arr = np.zeros((0, self.m.nu), dtype=np.float64)
        np.savez(
            str(out_path),
            ctrl=arr,
            dt=np.float64(self.sim_dt),
            keyframe=np.array(self.keyframe_used or ""),
        )
        return out_path

    def close_renderers(self) -> None:
        for r in list(self._renderers.values()):
            try:
                r.close()
            except Exception:
                pass
        self._renderers.clear()

    def finalize(self) -> Path:
        if not self._finalized:
            self._finalized = True
            self._eval.write(steps=self.steps, ctrl_steps=len(self.ctrl_log), sim_t=float(self.d.time))
        return self.export_student_ctrl()


class Real2SimLitePortServer:
    """Loopback HTTP RobotPort server wrapping :class:`Real2SimLitePortBackend`."""

    def __init__(
        self,
        backend: Real2SimLitePortBackend,
        *,
        host: str = "127.0.0.1",
        port: int = 20941,
    ):
        self.backend = backend
        self.host = host
        self._httpd = self._build_httpd(host, port)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://{self.host}:{self.port}"
        self._thread: threading.Thread | None = None

    def _build_httpd(self, host: str, port: int) -> HTTPServer:
        backend = self.backend

        def _wait(q: dict[str, str], b: Any) -> dict[str, Any]:
            body = b or {}
            until = float(body["until"]) if "until" in body and body["until"] is not None else None
            t = backend.wait_until(
                until,
                float(body.get("seconds", 0.0)),
                float(body.get("timeoutS", 30.0)),
            )
            return {"t": t, **backend.step_metadata()}

        routes = {
            ("GET", "/identity"): lambda q, b: backend.identity(),
            ("GET", "/sensors"): lambda q, b: backend.sensors(),
            ("GET", "/sensors/proprioception"): lambda q, b: backend.proprioception(),
            ("GET", "/sensors/kinematics"): lambda q, b: backend.kinematics(),
            ("GET", "/sensors/rgbd"): lambda q, b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
            ("GET", "/camera/rgb"): lambda q, b: (
                backend.camera_png(q.get("camera"), q.get("width"), q.get("height")),
                "image/png",
            ),
            ("POST", "/command"): lambda q, b: backend.command(b if b is not None else {}),
            ("POST", "/telemetry"): lambda q, b: (backend.telemetry(b), {"accepted": True})[1],
            ("POST", "/clock/wait"): _wait,
            ("POST", "/clock/renew"): lambda q, b: {"ok": True},
            ("POST", "/clock/release"): lambda q, b: {"ok": True},
        }

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, payload: bytes, ctype: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _dispatch(self, method: str) -> None:
                parsed = urlparse(self.path)
                query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                clen = int(self.headers.get("Content-Length") or 0)
                body = None
                if clen > 0:
                    raw = self.rfile.read(clen)
                    try:
                        body = json.loads(raw.decode("utf-8")) if raw else None
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        self._send(400, json.dumps({"error": f"invalid JSON: {exc}"}).encode(), "application/json")
                        return
                fn = routes.get((method, parsed.path))
                if fn is None:
                    self._send(
                        404,
                        json.dumps({"error": f"no route {method} {parsed.path}"}).encode(),
                        "application/json",
                    )
                    return
                try:
                    out = fn(query, body)
                except UnsupportedCommand as exc:
                    self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                except EpisodeOver as exc:
                    self._send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                except KeyError as exc:
                    self._send(404, json.dumps({"error": str(exc).strip("'")}).encode(), "application/json")
                    return
                except TimeoutError as exc:
                    self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send(500, json.dumps({"error": repr(exc)[:500]}).encode(), "application/json")
                    return
                if isinstance(out, tuple):
                    self._send(200, out[0], out[1])
                else:
                    self._send(200, json.dumps(out).encode("utf-8"), "application/json")

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

        return HTTPServer((host, port), _Handler)

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self.backend.close_renderers()
            self.backend.finalize()
            self._httpd.server_close()

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.url

        def _run() -> None:
            try:
                self._httpd.serve_forever(poll_interval=0.05)
            finally:
                # Close OpenGL/OSMesa contexts on the same thread that created them
                self.backend.close_renderers()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        return self.url

    def close(self) -> Path:
        self._httpd.shutdown()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._httpd.server_close()
        return self.backend.finalize()

    def __enter__(self) -> Real2SimLitePortServer:
        self.start_background()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Serve a Real2Sim MuJoCo scene over Steward Universal Lite HTTP RobotPort."
    )
    ap.add_argument("--scene-xml", required=True, help="Path to the MuJoCo scene XML")
    ap.add_argument("--out", required=True, help="Output directory for student_ctrl.npz and eval.json")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=20941, help="HTTP port (default: 20941)")
    ap.add_argument(
        "--group",
        choices=("auto", *VALID_GROUPS),
        default="auto",
        help="Steward Universal Lite profile group (default: auto)",
    )
    ap.add_argument(
        "--vision-json",
        default=None,
        help="Optional vision spec JSON for private evaluator <out>/eval.json (never exposed on robot port)",
    )
    ap.add_argument("--instruction", default="", help="Natural-language task instruction")
    ap.add_argument("--horizon-steps", type=int, default=600, help="Episode horizon in control steps (default: 600)")
    ap.add_argument(
        "--write-profile-dir",
        default=None,
        help="Directory to write generated <body_id>.yaml profile (e.g., <steward>/embodiments/generated)",
    )
    ap.add_argument("--slug", default=None, help="Optional embodiment slug override")
    ap.add_argument("--width", type=int, default=256, help="RGB-D camera width (default: 256)")
    ap.add_argument("--height", type=int, default=256, help="RGB-D camera height (default: 256)")
    args = ap.parse_args(argv)

    backend = Real2SimLitePortBackend(
        args.scene_xml,
        args.out,
        group=args.group,
        vision_json=args.vision_json,
        instruction=args.instruction,
        horizon_steps=args.horizon_steps,
        write_profile_dir=args.write_profile_dir,
        slug=args.slug,
        image_size=(args.width, args.height),
    )
    server = Real2SimLitePortServer(backend, host=args.host, port=args.port)
    atexit.register(backend.finalize)

    def _on_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server._httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    print(
        f"real2sim universal_lite port up on {server.url} "
        f"group={backend.group} body={backend.body_id} cameras={list(backend.cameras)}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
