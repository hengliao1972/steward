"""ALOHA robot port: one official gym-aloha bimanual episode behind Steward's HTTP robot port.

The episode is gym-aloha's own environment (``gym_aloha.env.AlohaEnv`` for ``transfer_cube`` or ``insertion``),
reset once with ``reset(seed=SEED)``, then at most ``--max-steps`` (default 400, the official horizon) official
``env.step`` calls at 50 Hz (``DT = 0.02`` s). Success: ``reward == env._env.task.max_reward`` (4) after every
``env.step``, on the evaluator channel only (``<out>/eval.json`` and ``$STEWARD_EVAL_FD``).

Robot routes (same HTTP server as ``libero_port.serve``):
  /identity /sensors /sensors/proprioception /sensors/kinematics /sensors/rgbd /camera/rgb
  /command  {"joints": {joint_name: target_rad, ...}} and/or
            {"gripper": {"left": "open"|"close"|float, "right": "open"|"close"|float}} and/or
            {"action": [14 floats]}
            -> translated directly to the official 14-DoF action
            [left_arm_qpos(6), left_gripper_norm(1), right_arm_qpos(6), right_gripper_norm(1)]
            without clamping; untranslatable keys (e.g. base, tcp, lift, reach) or unknown joints get HTTP 400.
  /clock/wait  steps the benchmark only while the arms or grippers are moving toward a commanded target; while
            idle, the world is frozen and only the port clock advances (no benchmark steps burned). HTTP 409
            after ``max_steps`` or the first success.

Camera: the official ``AlohaEnv`` observation camera ``top`` at 640x480 (``ALOHA_W``/``ALOHA_H``), RGB plus metric
depth from dm_control's ``physics.render(..., depth=True)`` (``STEWARD_BENCH_RENDERER=native``) or from
``render_sidecar.py`` (``torch_render``; not official-comparable).

Usage: python aloha_port.py --task transfer_cube --seed 0 --port 21201 --out RUN
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "aloha-vx300s")
CAMERAS = tuple(c for c in os.environ.get("ALOHA_CAMERAS", "top").split(",") if c)
IMG_W = int(os.environ.get("ALOHA_W", "640"))
IMG_H = int(os.environ.get("ALOHA_H", "480"))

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

# Step-only clock thresholds: stop stepping once joints settle or progress stalls
ARM_AT_GOAL_RAD = 0.01
GRIP_AT_GOAL = 0.02
GRIP_SETTLE_STEPS = 25
STALL_STEPS = 20
STALL_TOL = 5e-4


def _open_eval_pipe():
    fd = os.environ.get("STEWARD_EVAL_FD")
    return os.fdopen(int(fd), "w", buffering=1) if fd else None


class AlohaPort(lb.LiberoPort):
    """Official gym-aloha dual-arm ViperX environment behind Steward's HTTP robot port."""

    def __init__(self, task: str, seed: int, out: str, max_steps: int, frame_dt: float):  # noqa: D107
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
        self.cameras = {}
        self.cam_ids = {}
        for c in CAMERAS:
            if c not in cam_names:
                raise KeyError(f"no camera {c!r} in ALOHA model; available: {cam_names}")
            self.cameras[c] = (IMG_W, IMG_H)
            self.cam_ids[c] = cam_names.index(c)

        self._qpos_adr = {
            n: int(self.ph.model.jnt_qposadr[self.ph.model.name2id(n, "joint")])
            for n in ALL_JOINTS
        }
        self.cmd_action = np.asarray(self.obs["agent_pos"], dtype=np.float64).copy()
        self.gripper_cmd: dict[str, str | None] = {"left": None, "right": None}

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
        self._eval_pipe = _open_eval_pipe()
        self._eval_last: str | None = None

        self.native = rf.is_native()
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(), hide_sites=False)

        np.save(os.path.join(out, "state0.npy"), np.asarray(self.ph.data.qpos, dtype=np.float64).copy())
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    # ---- render sidecar hook (optional torch_render backend) ----------------------------------------------------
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

    # ---- robot-side state ---------------------------------------------------------------------------------------
    def _sim_time(self) -> float:
        return float(self.ph.data.time) + self._toff

    def _q(self, name: str) -> float:
        return float(self.ph.data.qpos[self._qpos_adr[name]])

    def _qpos14(self) -> np.ndarray:
        return np.asarray(self.env._env.task.get_qpos(self.ph), dtype=np.float64)

    def joints(self) -> dict:
        return {n: self._q(n) for n in ALL_JOINTS}

    def _gripper_entry(self, side: str) -> dict:
        q14 = self._qpos14()
        norm_val = float(q14[6] if side == "left" else q14[13])
        fnames = FINGER_JOINTS_LEFT if side == "left" else FINGER_JOINTS_RIGHT
        return {
            "state": self.gripper_cmd[side],
            "holding": None,
            "normalized": round(norm_val, 6),
            "fingerQpos": [self._q(n) for n in fnames],
        }

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY}

    def proprioception(self) -> dict:
        grippers = {"left": self._gripper_entry("left"), "right": self._gripper_entry("right")}
        return {
            "stamp": self._sim_time(),
            "episode": self.episode,
            "joints": self.joints(),
            "grippers": grippers,
            "gripper": grippers["left"],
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
            rgb, metres = self.renderer.render(cam, w, h)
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

    # ---- commands -----------------------------------------------------------------------------------------------
    def _parse_gripper_val(self, val) -> tuple[float, str]:
        if val == "open":
            return 1.0, "open"
        if val == "close":
            return 0.0, "closed"
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            fval = float(val)
            return fval, ("open" if fval >= 0.5 else "closed")
        raise lb.Unsupported(f"invalid gripper value {val!r}; expected 'open', 'close', or finite float")

    def command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            raise lb.Unsupported("command body must be a JSON object")
        unknown = sorted(set(cmd) - {"joints", "gripper", "action"})
        if unknown:
            raise lb.Unsupported(f"not translatable to ALOHA's official 14-DoF joint/gripper action: {unknown}")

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
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise lb.Unsupported(f"joint {name!r}: non-finite or non-numeric target {val!r}")
                idx = JOINT_TO_IDX[name]
                new_action[idx] = float(val)
                if idx == 6:
                    new_grip_state["left"] = "open" if float(val) >= 0.5 else "closed"
                elif idx == 13:
                    new_grip_state["right"] = "open" if float(val) >= 0.5 else "closed"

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

        arm_changed = float(np.max(np.abs(new_action[ARM_INDICES] - self.cmd_action[ARM_INDICES]))) > 1e-5
        grip_changed = float(np.max(np.abs(new_action[GRIP_INDICES] - self.cmd_action[GRIP_INDICES]))) > 1e-4
        self.cmd_action = new_action
        self.gripper_cmd = new_grip_state

        if arm_changed or grip_changed:
            self._active = True
            self._stall_hist = []
            if grip_changed:
                self._grip_steps = 0

        return {"ok": True, "t": self._sim_time()}

    # ---- step-only clock / idle freeze --------------------------------------------------------------------------
    def _moving(self) -> bool:
        if not self._active:
            return False
        cur = self._qpos14()
        arm_err = float(np.max(np.abs(cur[ARM_INDICES] - self.cmd_action[ARM_INDICES])))
        grip_err = float(np.max(np.abs(cur[GRIP_INDICES] - self.cmd_action[GRIP_INDICES])))
        if arm_err < ARM_AT_GOAL_RAD and (grip_err < GRIP_AT_GOAL or self._grip_steps >= GRIP_SETTLE_STEPS):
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
            self.obs, reward, _term, _trunc, info = self.env.step(self.cmd_action.copy())
            self.steps += 1
            self._grip_steps += 1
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
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

        if self._eval_pipe is not None:
            line = {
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
            key = json.dumps(line, sort_keys=True)
            if key != self._eval_last:
                self._eval_last = key
                self._eval_pipe.write(key + "\n")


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
    lb.serve(bot, a.host, a.port, banner=f"task={bot.task_key} seed={bot.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
