"""ALOHA robot port: one official gym-aloha bimanual episode behind Steward's HTTP robot port.

The episode is gym-aloha's own environment (``gym_aloha.env.AlohaEnv`` for ``transfer_cube`` or ``insertion``),
reset once with ``reset(seed=SEED)``, then at most ``--max-steps`` (default 400, the official horizon) official
``env.step`` calls at 50 Hz (``DT = 0.02`` s). Success: ``reward == env._env.task.max_reward`` (4) after every
``env.step``, on the evaluator channel only (``<out>/eval.json`` and ``$STEWARD_EVAL_FD``).

Robot routes (same HTTP server as ``libero_port.serve``):
  /identity /sensors /sensors/proprioception /sensors/kinematics /sensors/rgbd /camera/rgb
  /command  {"joints": {joint_name: target_rad, ...}} and/or
            {"tcp_left": pose, "tcp_right": pose} (4x4 matrix, [x, y, z], or {"p": ..., "q": ...} in base frame) and/or
            {"gripper": {"left": ..., "right": ...}} / {"gripper_left": ...} / {"gripper_right": ...} and/or
            {"action": [14 floats]}
            -> translated to the official 14-DoF action
            [left_arm_qpos(6), left_gripper_norm(1), right_arm_qpos(6), right_gripper_norm(1)];
            untranslatable keys (e.g. base, tcp, lift, reach), unreachable TCP targets, or unknown joints get HTTP 400.
  /clock/wait  steps the benchmark only while the arms or grippers are moving toward a commanded target; while
            idle, the world is frozen and only the port clock advances (no benchmark steps burned). HTTP 409
            after ``max_steps`` or the first success.

Cameras: ``ALOHA_CAMERAS`` (default ``top``; supports ``top``, ``angle``, ``vis``/``front_close``,
``left_wrist``, ``right_wrist``) at 640x480 (``ALOHA_W``/``ALOHA_H``), RGB plus metric depth from MuJoCo's
``physics.render(..., depth=True)`` (``STEWARD_BENCH_RENDERER=native``) or via ``renderer_factory``
(``npu_tex``, ``tex_lit``, ``torch_render``, or plugin; not official-comparable).

Usage: python aloha_port.py --task transfer_cube --seed 0 --port 21201 --out RUN
"""
from __future__ import annotations

import argparse
import atexit
import io
import json
import math
import os
import signal
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "aloha-viperx")
CAMERAS = tuple(c.strip() for c in os.environ.get("ALOHA_CAMERAS", "top").split(",") if c.strip())
IMG_W = int(os.environ.get("ALOHA_W", "640"))
IMG_H = int(os.environ.get("ALOHA_H", "480"))

CAM_ALIASES = {"vis": "front_close"}

# Base frame matching ``steward/embodiments/generated/aloha-viperx.yaml``: midpoint between vx300s_left and
# vx300s_right on tabletop z=0, rotated Rz(+90 deg) so +X is forward across the table and +Y is left.
BASE_POS_WORLD = np.array([0.0, 0.5, 0.0], dtype=np.float64)
BASE_ROT_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

TASK_ALIASES = {
    "transfer_cube": "transfer_cube",
    "sim_transfer_cube": "transfer_cube",
    "AlohaTransferCube-v0": "transfer_cube",
    "gym_aloha/AlohaTransferCube-v0": "transfer_cube",
    "insertion": "insertion",
    "sim_insertion": "insertion",
    "AlohaInsertion-v0": "insertion",
    "gym_aloha/AlohaInsertion-v0": "insertion",
}

# gym-aloha names no task text; the port states each task's official goal wording
TASK_TEXT = {
    "transfer_cube": "pick up the red cube with the right arm and transfer it to the left gripper",
    "insertion": "pick up the red peg with the right arm and the blue socket with the left arm, "
                 "and insert the peg into the socket",
}

ARM_JOINTS_LEFT = (
    "vx300s_left/waist",
    "vx300s_left/shoulder",
    "vx300s_left/elbow",
    "vx300s_left/forearm_roll",
    "vx300s_left/wrist_angle",
    "vx300s_left/wrist_rotate",
)
FINGER_JOINTS_LEFT = ("vx300s_left/left_finger", "vx300s_left/right_finger")

ARM_JOINTS_RIGHT = (
    "vx300s_right/waist",
    "vx300s_right/shoulder",
    "vx300s_right/elbow",
    "vx300s_right/forearm_roll",
    "vx300s_right/wrist_angle",
    "vx300s_right/wrist_rotate",
)
FINGER_JOINTS_RIGHT = ("vx300s_right/left_finger", "vx300s_right/right_finger")

ALL_JOINTS = ARM_JOINTS_LEFT + FINGER_JOINTS_LEFT + ARM_JOINTS_RIGHT + FINGER_JOINTS_RIGHT
GRIPPER_SITES = {"left": "cali_left_site1", "right": "cali_right_site1"}

# Mapping from accepted joint names (MuJoCo model names and gym_aloha.constants.ACTIONS names) to 14-DoF action indices
JOINT_TO_IDX = {
    "vx300s_left/waist": 0, "left_arm_waist": 0,
    "vx300s_left/shoulder": 1, "left_arm_shoulder": 1,
    "vx300s_left/elbow": 2, "left_arm_elbow": 2,
    "vx300s_left/forearm_roll": 3, "left_arm_forearm_roll": 3,
    "vx300s_left/wrist_angle": 4, "left_arm_wrist_angle": 4,
    "vx300s_left/wrist_rotate": 5, "left_arm_wrist_rotate": 5,
    "left_arm_gripper": 6,
    "vx300s_right/waist": 7, "right_arm_waist": 7,
    "vx300s_right/shoulder": 8, "right_arm_shoulder": 8,
    "vx300s_right/elbow": 9, "right_arm_elbow": 9,
    "vx300s_right/forearm_roll": 10, "right_arm_forearm_roll": 10,
    "vx300s_right/wrist_angle": 11, "right_arm_wrist_angle": 11,
    "vx300s_right/wrist_rotate": 12, "right_arm_wrist_rotate": 12,
    "right_arm_gripper": 13,
}

GRIPPER_SIDE = {
    "left": ("left", 6),
    "L": ("left", 6),
    "left_gripper": ("left", 6),
    "vx300s_left/gripper_link": ("left", 6),
    "right": ("right", 13),
    "R": ("right", 13),
    "right_gripper": ("right", 13),
    "vx300s_right/gripper_link": ("right", 13),
}

ARM_INDICES = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=int)
GRIP_INDICES = np.array([6, 13], dtype=int)

# ViperX 300s physical finger slide constants
FINGER_CLOSED_LIMIT_M = 0.021
FINGER_OPEN_LIMIT_M = 0.057
MAX_OPENING_M = 0.072
# cali_*_site1 sits at the sharp tip of the ViperX fingers, ~2.0 cm forward of the pinch center
TCP_PINCH_OFFSET_X = -0.020
ARM_MAX_DQ_PER_STEP = 0.12

# Step-only clock thresholds: stop stepping once joints settle or progress stalls
ARM_AT_GOAL_RAD = 0.01
GRIP_AT_GOAL = 0.02
GRIP_SETTLE_STEPS = 25
GRIP_STILL_M = 2e-4
GRIP_STILL_TICKS = 4
GRIP_HOLD_OPENING_M = 0.018
STALL_STEPS = 20
STALL_TOL = 5e-4


class EvalSink:
    """Evaluator channel: writes ``<out>/eval.json`` and streams deduplicated lines to ``$STEWARD_EVAL_FD``."""

    def __init__(self, out: str):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self._last_line: str | None = None

    def write(self, rec: dict, pipe_rec: dict | None = None) -> None:
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

        if self.f is not None:
            payload = rec if pipe_rec is None else pipe_rec
            key = json.dumps(payload, sort_keys=True)
            if key != self._last_line:
                self._last_line = key
                try:
                    self.f.write(key + "\n")
                except OSError:
                    pass

    def close(self) -> None:
        if self.f is not None:
            try:
                self.f.close()
            except OSError:
                pass
            self.f = None


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _subtree_bodies(m, root_name: str) -> set[int]:
    import mujoco

    root_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name))
    out = {root_id}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if int(m.body_parentid[b]) in out and b not in out:
                out.add(b)
                changed = True
    return out


class AlohaPort(lb.LiberoPort):
    """Official gym-aloha dual-arm ViperX environment behind Steward's HTTP robot port."""

    def __init__(self, task: str, seed: int, out: str, max_steps: int, frame_dt: float):  # noqa: D107
        import mujoco
        from gym_aloha.env import AlohaEnv

        canonical = TASK_ALIASES.get(task)
        if canonical is None:
            raise ValueError(f"unsupported ALOHA task {task!r}; expected one of {sorted(TASK_ALIASES)}")

        self.out, self.frame_dt, self.max_steps = out, frame_dt, int(max_steps)
        os.makedirs(out, exist_ok=True)
        self.task_key, self.seed = canonical, int(seed)
        self.instruction = os.environ.get("ALOHA_LANG") or TASK_TEXT.get(canonical, "")
        self.env = AlohaEnv(
            canonical,
            obs_type="pixels_agent_pos",
            observation_width=IMG_W,
            observation_height=IMG_H,
            visualization_width=IMG_W,
            visualization_height=IMG_H,
        )
        self.obs, self.last_info = self.env.reset(seed=self.seed)
        self.ph = self.env._env.physics
        self.m, self.d = self.ph.model.ptr, self.ph.data.ptr
        self.max_reward = float(self.env._env.task.max_reward)
        self.episode = f"aloha-{canonical}-s{self.seed}"

        cam_names = [self.ph.model.id2name(i, "camera") for i in range(self.ph.model.ncam)]
        self.cameras: dict[str, tuple[int, int]] = {}
        self.cam_ids: dict[str, int] = {}
        self.mj_cam_names: dict[str, str] = {}
        for c in CAMERAS:
            mj_name = CAM_ALIASES.get(c, c)
            if mj_name not in cam_names:
                raise KeyError(f"no camera {c!r} in ALOHA model; available: {cam_names}")
            self.cameras[c] = (IMG_W, IMG_H)
            self.cam_ids[c] = cam_names.index(mj_name)
            self.mj_cam_names[c] = mj_name

        self._qpos_adr = {
            n: int(self.ph.model.jnt_qposadr[self.ph.model.name2id(n, "joint")])
            for n in ALL_JOINTS
        }
        self._site_ids = {
            side: int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, sname))
            for side, sname in GRIPPER_SITES.items()
        }

        # Dedicated MjData + pre-indexed joint/geom metadata for side-isolated Jacobian IK & contact checks
        self._ik_d = mujoco.MjData(self.m)
        self._ik_qadr: dict[str, list[int]] = {}
        self._ik_dofs: dict[str, list[int]] = {}
        self._ik_rng: dict[str, np.ndarray] = {}
        self._shoulder_world: dict[str, np.ndarray] = {}
        for side, jnames, root_body in (
            ("left", ARM_JOINTS_LEFT, "vx300s_left"),
            ("right", ARM_JOINTS_RIGHT, "vx300s_right"),
        ):
            jids = [int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)) for n in jnames]
            self._ik_qadr[side] = [int(self.m.jnt_qposadr[j]) for j in jids]
            self._ik_dofs[side] = [int(self.m.jnt_dofadr[j]) for j in jids]
            self._ik_rng[side] = np.array([self.m.jnt_range[j] for j in jids], dtype=np.float64)
            bid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{root_body}/upper_arm_link"))
            self._shoulder_world[side] = np.asarray(self.d.xpos[bid], dtype=np.float64).copy()

        self._arm_geom_ids: dict[str, set[int]] = {}
        self._finger_geom_ids: dict[str, set[int]] = {}
        for side, root_body in (("left", "vx300s_left"), ("right", "vx300s_right")):
            bodies = _subtree_bodies(self.m, root_body)
            self._arm_geom_ids[side] = {g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in bodies}
            self._finger_geom_ids[side] = {
                int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname))
                for gname in (
                    f"{root_body}/10_left_gripper_finger",
                    f"{root_body}/10_right_gripper_finger",
                )
            }
        self._table_geom_id = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "table"))

        self.cmd_action = np.asarray(self.obs["agent_pos"], dtype=np.float64).copy()
        self.gripper_cmd: dict[str, str | None] = {"left": None, "right": None}
        self._grip_still: dict[str, int] = {"left": GRIP_STILL_TICKS, "right": GRIP_STILL_TICKS}
        self._prev_opening_m: dict[str, float] = {
            side: self._side_opening_m(side) for side in ("left", "right")
        }

        self._toff = 0.0
        self._active = False
        self._grip_steps = GRIP_SETTLE_STEPS
        self._stall_hist: list[float] = []

        self.telemetry_frames = 0
        self.steps = 0
        self.last_reward = 0.0
        self.max_reward_seen = 0.0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self.sink = EvalSink(out)

        self.native = rf.is_native()
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(), hide_sites=False)
        atexit.register(self.close)

        np.save(os.path.join(out, "state0.npy"), np.asarray(self.ph.data.qpos, dtype=np.float64).copy())
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def close(self) -> None:
        self.sink.close()
        renderer = getattr(self, "renderer", None)
        if renderer is not None and hasattr(renderer, "close"):
            try:
                renderer.close()
            except Exception:  # noqa: BLE001
                pass

    # ---- render sidecar hook (npu_tex / tex_lit / torch_render backends) ---------------------------------------
    @property
    def sim(self):
        port = self

        class _Model:
            def get_xml(self):
                import tempfile
                import xml.etree.ElementTree as ET
                from pathlib import Path
                import gym_aloha
                import mujoco

                with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
                    mujoco.mj_saveLastXML(f.name, port.m)
                    with open(f.name) as xf:
                        root = ET.fromstring(xf.read())
                base_dir = Path(gym_aloha.__file__).resolve().parent / "assets"
                comp = root.find("compiler")
                dirs = {}
                for key in ("assetdir", "meshdir", "texturedir"):
                    value = comp.get(key) if comp is not None else None
                    dirs[key] = (base_dir / value) if value else None
                    if comp is not None and value:
                        del comp.attrib[key]
                for el in root.iter():
                    rel = el.get("file")
                    if rel is None or os.path.isabs(rel):
                        continue
                    folder = (
                        dirs["meshdir"]
                        if el.tag in ("mesh", "skin", "hfield")
                        else dirs["texturedir"]
                        if el.tag == "texture"
                        else None
                    )
                    el.set("file", os.path.realpath((folder or dirs["assetdir"] or base_dir) / rel))
                return ET.tostring(root, encoding="unicode")

        class _Sim:
            model = _Model()

        return _Sim()

    def camera_pose(self, cam: str) -> dict:
        import mujoco

        cid = self.cam_ids.get(cam)
        if cid is None:
            cid = next((self.cam_ids[k] for k, v in self.mj_cam_names.items() if v == cam), None)
        if cid is None:
            cid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam)))
        if cid < 0 or cid >= self.m.ncam:
            raise KeyError(f"no camera {cam!r}")
        return {
            "pos": np.asarray(self.ph.data.cam_xpos[cid], dtype=np.float64).reshape(3).tolist(),
            "mat": np.asarray(self.ph.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3).tolist(),
            "fovy": float(self.ph.model.cam_fovy[cid]),
        }

    # ---- robot-side state ---------------------------------------------------------------------------------------
    def _root(self) -> tuple[np.ndarray, np.ndarray]:
        return BASE_POS_WORLD.copy(), BASE_ROT_WORLD.copy()

    def _sim_time(self) -> float:
        return float(self.ph.data.time) + self._toff

    def _q(self, name: str) -> float:
        return float(self.ph.data.qpos[self._qpos_adr[name]])

    def _qpos14(self) -> np.ndarray:
        return np.asarray(self.env._env.task.get_qpos(self.ph), dtype=np.float64)

    def _side_opening_m(self, side: str) -> float:
        fnames = FINGER_JOINTS_LEFT if side == "left" else FINGER_JOINTS_RIGHT
        return max(0.0, sum(max(0.0, abs(self._q(n)) - FINGER_CLOSED_LIMIT_M) for n in fnames))

    def _arm_finger_contact(self, side: str) -> bool:
        fingers = self._finger_geom_ids[side]
        robot_geoms = self._arm_geom_ids["left"] | self._arm_geom_ids["right"]
        for c in self.d.contact[: self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in fingers and g2 not in robot_geoms and g2 != self._table_geom_id:
                return True
            if g2 in fingers and g1 not in robot_geoms and g1 != self._table_geom_id:
                return True
        return False

    def _tcp_pose_root(self, side: str) -> dict:
        import mujoco

        sid = self._site_ids[side]
        R_w = np.asarray(self.d.site_xmat[sid], dtype=np.float64).reshape(3, 3)
        p_w = np.asarray(self.d.site_xpos[sid], dtype=np.float64) + R_w[:, 0] * TCP_PINCH_OFFSET_X
        p0, R0 = self._root()
        p_r = R0.T @ (p_w - p0)
        R_r = R0.T @ R_w
        q_r = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_r, np.ascontiguousarray(R_r, dtype=np.float64).flatten())
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_r
        T[:3, 3] = p_r
        return {
            "p": [round(float(v), 6) for v in p_r],
            "q": [round(float(v), 6) for v in q_r],
            "matrix": [[round(float(T[r, c]), 6) for c in range(4)] for r in range(4)],
        }

    def joints(self) -> dict:
        return {n: self._q(n) for n in ALL_JOINTS}

    def _gripper_entry(self, side: str) -> dict:
        q14 = self._qpos14()
        norm_val = float(q14[6] if side == "left" else q14[13])
        fnames = FINGER_JOINTS_LEFT if side == "left" else FINGER_JOINTS_RIGHT
        fq = [self._q(n) for n in fnames]
        opening_m = self._side_opening_m(side)
        state = self.gripper_cmd[side]
        if state is None:
            holding: bool | None = None
        elif state == "open":
            holding = False
        elif self._active and self._grip_still.get(side, 0) < GRIP_STILL_TICKS and self._grip_steps < GRIP_SETTLE_STEPS:
            holding = None
        else:
            holding = bool(self._arm_finger_contact(side))
        return {
            "state": state,
            "holding": holding,
            "normalized": round(norm_val, 6),
            "openingM": round(opening_m, 6),
            "fingerQpos": fq,
        }

    def identity(self) -> dict:
        return {
            "robotId": "robot-1",
            "embodiment": BODY,
            "fixedRoot": True,
            "fixedHeading": True,
            "base": {
                "footprint": [0.204, 1.3372],
                "centre": [0.0, 0.0],
                "pivot": [0.0, 0.0],
                "height": 0.0833,
                "groundClearance": 0.0,
            },
            "mounts": {
                "left": {"link": "vx300s_left", "p": [0.0, 0.469, 0.0]},
                "right": {"link": "vx300s_right", "p": [0.0, -0.469, 0.0]},
            },
            "grippers": {
                "left": "vx300s_left/gripper_link",
                "right": "vx300s_right/gripper_link",
            },
            "joints": list(ALL_JOINTS),
            "cameras": list(self.cameras),
        }

    def proprioception(self) -> dict:
        g_left = self._gripper_entry("left")
        g_right = self._gripper_entry("right")
        grippers = {"left": g_left, "right": g_right}
        if g_left["holding"] is True or g_right["holding"] is True:
            agg_holding: bool | None = True
        elif g_left["holding"] is False and g_right["holding"] is False:
            agg_holding = False
        else:
            agg_holding = None
        agg_state = (
            g_left["state"]
            if g_left["state"] == g_right["state"]
            else (g_left["state"] or g_right["state"])
        )
        left_tcp = self._tcp_pose_root("left")
        right_tcp = self._tcp_pose_root("right")
        return {
            "stamp": self._sim_time(),
            "episode": self.episode,
            "joints": self.joints(),
            "grippers": grippers,
            "gripper_left": g_left,
            "gripper_right": g_right,
            "gripper": {"state": agg_state, "holding": agg_holding, "left": g_left, "right": g_right},
            "left_tcp": left_tcp,
            "right_tcp": right_tcp,
            "tcp_left": left_tcp,
            "tcp_right": right_tcp,
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}},
        }

    def camera_fovy(self, cam: str) -> float:
        return float(self.ph.model.cam_fovy[self.cam_ids[cam]])

    def kinematics(self) -> dict:
        poses = {}
        for c in self.cameras:
            cid = self.cam_ids[c]
            pose = np.eye(4)
            pose[:3, :3] = np.asarray(self.ph.data.cam_xmat[cid]).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            pose[:3, 3] = self.ph.data.cam_xpos[cid]
            poses[c] = pose
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {
            "stamp": self._sim_time(),
            "reference_camera": ref,
            "calibration_source": "rig_calibration",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "joint_encoders": self.joints(),
            "views": {
                c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                for c, (w, h) in self.cameras.items()
            },
        }

    def sensors(self) -> dict:
        frame = self.proprioception()
        frame["cameras"] = [
            {"id": c, "intrinsics": {"width": w, "height": h, "fovy": self.camera_fovy(c)}}
            for c, (w, h) in self.cameras.items()
        ]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    # ---- imaging ------------------------------------------------------------------------------------------------
    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        w, h = self.cameras[cam]
        if not self.native:
            rgb, metres = self.renderer.render(self.mj_cam_names[cam], w, h)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        cid = self.cam_ids[cam]
        rgb = np.asarray(self.ph.render(camera_id=cid, height=h, width=w, depth=False), dtype=np.uint8)
        depth = np.asarray(self.ph.render(camera_id=cid, height=h, width=w, depth=True), dtype=np.float64)
        return np.ascontiguousarray(rgb), np.ascontiguousarray(depth)

    def rgbd(self, cam) -> bytes:
        cam = cam or next(iter(self.cameras))
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            camera=np.array(cam),
            rgb=rgb,
            depth=depth_mm,
            fovy=np.float32(self.camera_fovy(cam)),
            header=np.array(json.dumps(header)),
        )
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam or next(iter(self.cameras)))
        img = Image.fromarray(rgb)
        width, height = int(width or img.size[0]), int(height or img.size[1])
        if img.size != (width, height):
            img = img.resize((width, height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---- IK + commands ------------------------------------------------------------------------------------------
    def _parse_gripper_val(self, val) -> tuple[float, str]:
        if val == "open":
            return 1.0, "open"
        if val == "close":
            return 0.0, "closed"
        if _is_finite_number(val):
            fval = float(val)
            return fval, ("open" if fval >= 0.5 else "closed")
        raise lb.Unsupported(f"invalid gripper value {val!r}; expected 'open', 'close', or finite float")

    def _parse_tcp_target(self, raw: Any, key: str) -> tuple[np.ndarray, np.ndarray | None]:
        import mujoco

        if isinstance(raw, dict):
            if "matrix" in raw:
                return self._parse_tcp_target(raw["matrix"], key)
            p_raw = raw.get("p") if "p" in raw else (raw.get("pos") if "pos" in raw else raw.get("position"))
            if not isinstance(p_raw, (list, tuple)) or len(p_raw) != 3 or not all(_is_finite_number(v) for v in p_raw):
                raise lb.Unsupported(f"{key}.p must be a 3-element list of finite floats, got {p_raw!r}")
            p_root = np.array([float(v) for v in p_raw], dtype=np.float64)
            q_raw = raw.get("q")
            if q_raw is None:
                return p_root, None
            if not isinstance(q_raw, (list, tuple)) or len(q_raw) != 4 or not all(_is_finite_number(v) for v in q_raw):
                raise lb.Unsupported(f"{key}.q must be a 4-element quaternion [w, x, y, z], got {q_raw!r}")
            q_arr = np.array([float(v) for v in q_raw], dtype=np.float64)
            qn = float(np.linalg.norm(q_arr))
            if qn < 1e-8:
                raise lb.Unsupported(f"{key}.q must have non-zero norm")
            mat9 = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(mat9, q_arr / qn)
            return p_root, mat9.reshape(3, 3)

        if isinstance(raw, (list, tuple)):
            try:
                arr = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise lb.Unsupported(f"{key} must be a 3-vector or 4x4 matrix: {exc}") from exc
            if not np.all(np.isfinite(arr)):
                raise lb.Unsupported(f"{key} contains non-finite values")
            if arr.shape == (3,):
                return arr.copy(), None
            if arr.shape == (4, 4) or (arr.ndim == 1 and arr.size == 16):
                T = arr.reshape(4, 4)
                return T[:3, 3].copy(), T[:3, :3].copy()

        raise lb.Unsupported(f"{key} must be a 4x4 matrix, [x, y, z], or {{'p': ..., 'q': ...}}; got {raw!r}")

    def _solve_arm_tcp_ik(
        self, side: str, p_root: np.ndarray, R_root: np.ndarray | None, *, iters: int = 120
    ) -> np.ndarray:
        """Solve 6-DoF MuJoCo Jacobian IK for ``side`` ('left'|'right') within joint limits."""
        import mujoco

        p0, R0 = self._root()
        Rt = (R0 @ R_root) if R_root is not None else None
        pt = p0 + R0 @ p_root
        R_ref = Rt if Rt is not None else self.d.site_xmat[self._site_ids[side]].reshape(3, 3)
        pt = pt - R_ref[:, 0] * TCP_PINCH_OFFSET_X
        shoulder = self._shoulder_world[side]
        if float(np.linalg.norm(pt - shoulder)) > 0.85:
            raise lb.Unsupported(f"{side} TCP target {p_root.tolist()} exceeds arm kinematic reach")

        qadr = self._ik_qadr[side]
        dofs = self._ik_dofs[side]
        rng = self._ik_rng[side]
        site = self._site_ids[side]
        ik_d = self._ik_d

        q_cur = np.clip(np.asarray(self.d.qpos[qadr], dtype=np.float64), rng[:, 0], rng[:, 1])
        dx, dy = float(pt[0] - shoulder[0]), float(pt[1] - shoulder[1])
        ang = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else 0.0
        waist_dir = ang if side == "left" else ((ang + math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        seeds = [
            q_cur,
            np.array([waist_dir, -0.45, 0.45, 0.0, 1.4, 0.0], dtype=np.float64),
            np.array([waist_dir, -0.60, 0.60, 0.0, 0.0, math.pi], dtype=np.float64),
            np.array([waist_dir, -0.60, 0.60, 0.0, 0.0, -math.pi], dtype=np.float64),
            np.array([waist_dir, -0.60, 0.60, 0.0, 0.0, -math.pi / 2.0], dtype=np.float64),
            np.array([waist_dir, -0.60, 0.60, 0.0, 0.0, math.pi / 2.0], dtype=np.float64),
            np.array([waist_dir, -0.60, 0.60, 0.0, 0.0, 0.0], dtype=np.float64),
            np.array([waist_dir, -0.96, 1.16, 0.0, -0.3, 0.0], dtype=np.float64),
            np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0], dtype=np.float64),
        ]

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        eye3 = 1e-4 * np.eye(3, dtype=np.float64)
        eye6 = 1e-4 * np.eye(6, dtype=np.float64)
        best_dp = math.inf
        best_score = math.inf
        best_q = q_cur.copy()

        for s_idx, q0 in enumerate(seeds):
            ik_d.qpos[:] = self.d.qpos
            q = np.clip(q0, rng[:, 0], rng[:, 1])
            for _ in range(iters):
                ik_d.qpos[qadr] = q
                mujoco.mj_kinematics(self.m, ik_d)
                mujoco.mj_comPos(self.m, ik_d)
                ep = pt - ik_d.site_xpos[site]
                dp = float(np.linalg.norm(ep))
                if Rt is not None:
                    er = lb._rotvec(Rt @ ik_d.site_xmat[site].reshape(3, 3).T)
                    dr = float(np.linalg.norm(er))
                    if dp < 0.001 and dr < 0.01:
                        break
                    mujoco.mj_jacSite(self.m, ik_d, jacp, jacr, site)
                    J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                    dq = J.T @ np.linalg.solve(J @ J.T + eye6, np.concatenate([ep, er]))
                else:
                    if dp < 0.001:
                        break
                    mujoco.mj_jacSite(self.m, ik_d, jacp, jacr, site)
                    Jp = jacp[:, dofs]
                    dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + eye3, ep)
                mx = float(np.abs(dq).max())
                if mx > 0.35:
                    dq *= 0.35 / mx
                q_next = np.clip(q + dq, rng[:, 0], rng[:, 1])
                if float(np.abs(q_next - q).max()) < 1e-6:
                    break
                q = q_next

            ik_d.qpos[qadr] = q
            mujoco.mj_kinematics(self.m, ik_d)
            dp = float(np.linalg.norm(pt - ik_d.site_xpos[site]))
            dr = (
                float(np.linalg.norm(lb._rotvec(Rt @ ik_d.site_xmat[site].reshape(3, 3).T)))
                if Rt is not None
                else 0.0
            )
            score = dp + 0.15 * dr + 0.006 * float(np.linalg.norm(q - q_cur))
            if score < best_score:
                best_score = score
                best_dp = dp
                best_q = q.copy()
            if s_idx == 0 and dp < 0.005 and dr < 0.06:
                return best_q

        if best_dp > 0.04:
            raise lb.Unsupported(f"{side} TCP target {p_root.tolist()} unreachable (residual {best_dp:.3f} m)")
        return best_q

    def command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise lb.Unsupported("command body must be a JSON object")
        allowed = {"joints", "gripper", "gripper_left", "gripper_right", "action", "tcp_left", "tcp_right"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise lb.Unsupported(f"not translatable to ALOHA's official 14-DoF joint/gripper action: {unknown}")

        has_tcp_l = "tcp_left" in cmd
        has_tcp_r = "tcp_right" in cmd
        if (has_tcp_l or has_tcp_r) and "action" in cmd:
            raise lb.Unsupported("cannot combine 'tcp_left'/'tcp_right' with 'action' in one command")

        new_action = self.cmd_action.copy()
        new_grip_state = dict(self.gripper_cmd)

        if "action" in cmd:
            raw = cmd["action"]
            if not isinstance(raw, (list, tuple)) or len(raw) != 14:
                raise lb.Unsupported("action must be a 14-element list of finite floats")
            arr = np.asarray(raw, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise lb.Unsupported("action contains non-finite values")
            new_action[:] = arr
            new_grip_state["left"] = "open" if arr[6] >= 0.5 else "closed"
            new_grip_state["right"] = "open" if arr[13] >= 0.5 else "closed"

        if "joints" in cmd:
            joints = cmd["joints"]
            if not isinstance(joints, dict):
                raise lb.Unsupported("joints must be an object mapping joint name to target value")
            bad = sorted(k for k in joints if k not in JOINT_TO_IDX)
            if bad:
                raise lb.Unsupported(f"unknown ALOHA joint(s): {bad}")
            for name, val in joints.items():
                if not _is_finite_number(val):
                    raise lb.Unsupported(f"joint {name!r}: non-finite or non-numeric target {val!r}")
                idx = JOINT_TO_IDX[name]
                if has_tcp_l and 0 <= idx <= 5:
                    raise lb.Unsupported(f"cannot combine 'tcp_left' with left-arm joint {name!r}")
                if has_tcp_r and 7 <= idx <= 12:
                    raise lb.Unsupported(f"cannot combine 'tcp_right' with right-arm joint {name!r}")
                new_action[idx] = float(val)
                if idx == 6:
                    new_grip_state["left"] = "open" if float(val) >= 0.5 else "closed"
                elif idx == 13:
                    new_grip_state["right"] = "open" if float(val) >= 0.5 else "closed"

        for key, side, slc in (
            ("tcp_left", "left", slice(0, 6)),
            ("tcp_right", "right", slice(7, 13)),
        ):
            if key in cmd:
                p_root, R_root = self._parse_tcp_target(cmd[key], key)
                new_action[slc] = self._solve_arm_tcp_ik(side, p_root, R_root)

        if "gripper" in cmd:
            grip = cmd["gripper"]
            if not isinstance(grip, dict) or not grip:
                raise lb.Unsupported("ALOHA is dual-arm: gripper command must be a non-empty dict keyed by 'left'/'right'")
            for side_key, val in grip.items():
                if side_key not in GRIPPER_SIDE:
                    raise lb.Unsupported(f"unknown gripper side {side_key!r}; expected 'left' or 'right'")
                side, idx = GRIPPER_SIDE[side_key]
                g_num, g_label = self._parse_gripper_val(val)
                new_action[idx] = g_num
                new_grip_state[side] = g_label

        for gkey, side, idx in (("gripper_left", "left", 6), ("gripper_right", "right", 13)):
            if gkey in cmd:
                g_num, g_label = self._parse_gripper_val(cmd[gkey])
                new_action[idx] = g_num
                new_grip_state[side] = g_label

        arm_changed = float(np.max(np.abs(new_action[ARM_INDICES] - self.cmd_action[ARM_INDICES]))) > 1e-5
        grip_sides_changed = {
            side
            for side, idx in (("left", 6), ("right", 13))
            if abs(float(new_action[idx] - self.cmd_action[idx])) > 1e-4
            or new_grip_state[side] != self.gripper_cmd[side]
        }
        self.cmd_action = new_action
        self.gripper_cmd = new_grip_state

        if arm_changed or grip_sides_changed:
            self._active = True
            self._stall_hist = []
            if grip_sides_changed:
                self._grip_steps = 0
                for side in grip_sides_changed:
                    self._grip_still[side] = 0
                    self._prev_opening_m[side] = self._side_opening_m(side)

        return {"ok": True, "t": self._sim_time()}

    # ---- step-only clock / idle freeze --------------------------------------------------------------------------
    def _moving(self) -> bool:
        if not self._active:
            return False
        cur = self._qpos14()
        arm_err = float(np.max(np.abs(cur[ARM_INDICES] - self.cmd_action[ARM_INDICES])))
        grip_err = float(np.max(np.abs(cur[GRIP_INDICES] - self.cmd_action[GRIP_INDICES])))
        grip_still = all(v >= GRIP_STILL_TICKS for v in self._grip_still.values()) and self._grip_steps >= 4
        grip_done = (grip_err < GRIP_AT_GOAL) or grip_still or (self._grip_steps >= GRIP_SETTLE_STEPS)
        if arm_err < ARM_AT_GOAL_RAD and grip_done:
            self._active = False
            return False
        if len(self._stall_hist) >= STALL_STEPS:
            if self._stall_hist[-STALL_STEPS] - self._stall_hist[-1] < STALL_TOL:
                self._active = False
                return False
        return True

    def wait_until(self, until, seconds, wall_timeout) -> float:
        now = self._sim_time()
        target = (now if until is None else float(until)) + float(seconds)
        deadline = time.monotonic() + wall_timeout

        while now < target - 1e-9:
            if not self._moving():
                self._toff += target - now
                self._dump()
                return target
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(
                    f"episode over at step {self.steps} (horizon {self.max_steps}, "
                    f"success {self.success_step is not None})"
                )
            step_act = self.cmd_action.copy()
            cur_q = self._qpos14()
            dq_arm = step_act[ARM_INDICES] - cur_q[ARM_INDICES]
            max_dq = float(np.max(np.abs(dq_arm)))
            if max_dq > ARM_MAX_DQ_PER_STEP:
                step_act[ARM_INDICES] = cur_q[ARM_INDICES] + dq_arm * (ARM_MAX_DQ_PER_STEP / max_dq)
            self.obs, reward, _term, _trunc, info = self.env.step(step_act)
            self.steps += 1
            self._grip_steps += 1
            for side in ("left", "right"):
                open_now = self._side_opening_m(side)
                if abs(open_now - self._prev_opening_m[side]) < GRIP_STILL_M:
                    self._grip_still[side] += 1
                else:
                    self._grip_still[side] = 0
                self._prev_opening_m[side] = open_now

            self.last_info = dict(info) if isinstance(info, dict) else {}
            self.last_reward = float(reward)
            if self.last_reward > self.max_reward_seen:
                self.max_reward_seen = self.last_reward
            ok = bool(self.last_reward == self.max_reward)
            if ok and self.success_step is None:
                self.success_step = self.steps
            if ok != self.success_now:
                self.success_now = ok
                self._dump()

            cur = self._qpos14()
            err = max(
                float(np.max(np.abs(cur[ARM_INDICES] - self.cmd_action[ARM_INDICES]))),
                float(np.max(np.abs(cur[GRIP_INDICES] - self.cmd_action[GRIP_INDICES]))),
            )
            self._stall_hist.append(err)
            del self._stall_hist[:-STALL_STEPS]

            if self.frame_dt > 0 and self.ph.data.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
            now = self._sim_time()

        self._dump()
        return now

    # ---- evaluator channel --------------------------------------------------------------------------------------
    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = float(self.ph.data.time) + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {
            "task": self.task_key,
            "seed": self.seed,
            "lang": self.instruction,
            "horizon_steps": self.max_steps,
            "steps": self.steps,
            "sim_t": round(float(self.ph.data.time), 3),
            "port_t": round(self._sim_time(), 3),
            "reward": self.last_reward,
            "max_reward": self.max_reward,
            "max_reward_seen": self.max_reward_seen,
            "success_now": self.success_now,
            "success": self.success_step is not None,
            "success_step": self.success_step,
            "n_frames": self.n_frames,
            "telemetry_frames": self.telemetry_frames,
            "body": BODY,
            "renderer": lb.renderer_choice(),
            "official_comparable": lb.renderer_choice() == "native",
            "cameras": list(self.cameras),
            "image": [IMG_W, IMG_H],
        }
        pipe_rec = {
            "lang": rec["lang"],
            "steps": rec["steps"],
            "horizon_steps": rec["horizon_steps"],
            "success_now": rec["success_now"],
            "success_step": rec["success_step"],
            "success_ever": bool(rec["success"]),
            "task": rec["task"],
            "reward": rec["reward"],
            "max_reward": rec["max_reward"],
        }
        self.sink.write(rec, pipe_rec=pipe_rec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="transfer_cube", help="transfer_cube | insertion (or sim_* / gym id aliases)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=400, help="official ALOHA episode horizon (default 400)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21201)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = AlohaPort(a.task, a.seed, a.out, a.max_steps, float(os.environ.get("ALOHA_FRAME_DT", "0.5")))

    def _on_sigterm(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        lb.serve(bot, a.host, a.port, banner=f"task={bot.task_key} seed={bot.seed} lang={bot.instruction!r}")
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        bot.close()


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("aloha")
    main()
