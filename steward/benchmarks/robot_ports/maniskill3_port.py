"""ManiSkill3 robot port: one ManiSkill3 (SAPIEN 3) task episode behind Steward's HTTP robot port.

The episode is ManiSkill3's own environment
(``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose", num_envs=1)``), ``reset(seed=SEED)``, then at
most ``max_episode_steps`` official ``env.step`` calls at the env's control frequency (20 Hz). Success:
``info["success"]`` of every step (ManiSkill3's ``evaluate()``), on the evaluator channel only (``<out>/eval.json``).

Robot routes: as ``libero_port.serve``. ``/command`` {"tcp": 4x4 TCP pose (``panda_hand_tcp``) in the root frame
(``panda_link0``)} and/or {"gripper": open|close} -> the official 7-D action of ``pd_ee_delta_pose``
(``root_translation:root_aligned_body_rotation``): position delta and intrinsic XYZ Euler rotation step from the
achieved TCP pose in the root frame, divided by the controller's bounds (``pos_upper`` 0.1 m, ``rot_upper`` 0.1 rad)
and clipped to [-1, 1], and the gripper's normalized target (+1 open, -1 closed; +1 holds open before any command).

Cameras (``MS3_CAMERAS``, default ``base_camera``): the env's own sensor cameras at ``MS3_IMG`` square (default 128,
ManiSkill3's official size; 0 keeps the task default), RGB plus depth (``obs["sensor_data"][cam]``, int16 mm converted
to metres), poses and intrinsics from ``obs["sensor_param"][cam]`` (``extrinsic_cv``, ``intrinsic_cv``).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          ManiSkill3's own SAPIEN 3 renderer (Vulkan GPU or Mesa lavapipe on CPU/NPU hosts)
  npu_tex         Ascend NPU T2 textured clay via ``sapien3_renderer.py``
  tex_lit         Ascend NPU T3 lit PBR deferred shader (aliases: ``t3``, ``torch_render``)
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth)``

Usage: python maniskill3_port.py --env PickCube-v1 --seed 0 --port 21831 --out RUN
"""
from __future__ import annotations

import argparse
import atexit
import importlib
import inspect
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "maniskill3-panda")
CAMERAS = tuple(c for c in os.environ.get("MS3_CAMERAS", "base_camera").split(",") if c)
IMG = int(os.environ.get("MS3_IMG", "128"))
# ManiSkill3 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "PickCube-v1": "pick up the red cube and move it to the green sphere",
    "PushCube-v1": "push the cube onto the red-and-white target",
    "StackCube-v1": "pick up the red cube and stack it on the green cube",
    "LiftPegUpright-v1": "lift the peg and stand it upright on the table",
    "PokeCube-v1": "poke the red cube with the peg onto the red-and-white target",
    "PullCube-v1": "pull the cube onto the red-and-white target",
    "PegInsertionSide-v1": "pick up the peg and insert it into the hole in the box",
    "PlaceSphere-v1": "pick up the sphere and place it in the bin",
}


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    try:
        from renderer_factory import parse_renderer  # type: ignore[import-not-found]
        parsed = parse_renderer(spec)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            kind, canon = parsed
            return ("tex_lit" if kind == "torch_render" else kind), canon
    except Exception:
        pass
    low = spec.lower()
    if low == "native":
        return "native", "native"
    if low in ("npu_tex", "t2", "npu"):
        return "npu_tex", spec
    if low in ("tex_lit", "t3", "lit", "torch_render"):
        return "tex_lit", spec
    if ":" in spec:
        return "plugin", spec
    raise SystemExit(
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, torch_render, or module:factory"
    )


def _load_plugin(spec: str, env, cameras: dict):
    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return fn(env, cameras) if len(params) >= 2 else fn(env)


def _ms3_hidden_ids(u) -> set[int]:
    hidden = set()
    for ob in getattr(u, "_hidden_objects", []) or []:
        for o in getattr(ob, "_objs", []):
            try:
                hidden.add(int(o.entity.per_scene_id) if hasattr(o, "entity") else int(o.per_scene_id))
            except Exception:
                pass
    return hidden


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _scalar(v):
    a = _np(v)
    if a.size != 1:
        return None
    x = a.reshape(-1)[0]
    return bool(x) if isinstance(x, (bool, np.bool_)) else float(x)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler angles (Rx(a) @ Ry(b) @ Rz(c)) matching ManiSkill3 PDEEPoseController."""
    ry = math.asin(max(-1.0, min(1.0, float(R[0, 2]))))
    rx = math.atan2(float(-R[1, 2]), float(R[2, 2]))
    rz = math.atan2(float(-R[0, 1]), float(R[0, 0]))
    return np.array([rx, ry, rz], dtype=float)


class ManiSkill3Port(lb.LiberoPort):
    def __init__(self, env_id: str, seed: int, out: str, frame_dt: float):  # noqa: D107
        import gymnasium as gym
        import sapien
        import mani_skill.envs  # noqa: F401  (registers the envs)
        from mani_skill.envs.utils.system import backend
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS3_LANG") or TASK_TEXT.get(env_id, "")
        orig_parse = backend.parse_backend_device_id
        backend.parse_backend_device_id = (
            lambda val: (val, None) if isinstance(val, str) and val.startswith("pci:") else orig_parse(val)
        )
        sim_backend = os.environ.get("MS3_SIM_BACKEND", "cpu")
        render_backend = os.environ.get("MS3_RENDER_BACKEND") or str(sapien.render.RenderSystem().device)
        kw = {
            "obs_mode": "rgbd",
            "control_mode": "pd_ee_delta_pose",
            "num_envs": 1,
            "sim_backend": sim_backend,
            "render_backend": render_backend,
        }
        if IMG > 0:
            kw["sensor_configs"] = {"width": IMG, "height": IMG}
        self.env = gym.make(env_id, **kw)
        self.obs, _ = self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        spec_steps = self.env.spec.max_episode_steps if self.env.spec is not None else None
        if spec_steps is None:
            spec_steps = gym.spec(env_id).max_episode_steps
        if spec_steps is None and env_id in REGISTERED_ENVS:
            spec_steps = REGISTERED_ENVS[env_id].max_episode_steps
        self.max_steps = int(spec_steps)
        self.episode = f"maniskill3-{env_id}-s{seed}"
        sensor_data = self.obs["sensor_data"]
        missing = [c for c in CAMERAS if c not in sensor_data]
        if missing:
            raise SystemExit(f"requested cameras {missing} absent from {env_id}; available: {list(sensor_data)}")
        self.cameras = {}
        for c in CAMERAS:
            rgb = _np(sensor_data[c]["rgb"])
            if rgb.ndim == 4:
                rgb = rgb[0]
            self.cameras[c] = (int(rgb.shape[1]), int(rgb.shape[0]))
        self.robot = self.u.agent.robot
        self.tcp = self.u.agent.tcp
        self.root_link = next(l for l in self.robot.get_links() if l.name == "panda_link0")
        joints = [j.name for j in self.robot.get_active_joints()]
        self.qidx = {n: i for i, n in enumerate(joints)}
        self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.finger_names = ["panda_finger_joint1", "panda_finger_joint2"]
        arm_ctrl = self.u.agent.controller.controllers["arm"]
        cfg = arm_ctrl.config
        self.pos_bound = float(np.asarray(cfg.pos_upper, float).reshape(-1)[0])
        self.rot_bound = float(np.asarray(cfg.rot_upper, float).reshape(-1)[0])
        # ManiSkill3 PDEEPoseController._clip_and_scale_action multiplies rot_action by cfg.rot_lower (negative).
        self.rot_scale = float(np.asarray(cfg.rot_lower, float).reshape(-1)[0])
        self.ctrl_frame = str(cfg.frame)
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self.success_now, self.success_step = False, None
        self.last_info = {}
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer_label = (
            "native_sapien3" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._ext_renderer = None
        self._s3_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            from sapien3_renderer import Sapien3Renderer

            first_cam = next(iter(self.cameras))
            fw, fh = self.cameras[first_cam]
            K0 = _np(self.obs["sensor_param"][first_cam]["intrinsic_cv"]).astype(np.float64)
            if K0.ndim == 3:
                K0 = K0[0]
            near = float(getattr(self.u._sensors[first_cam].camera, "near", 0.01))
            self._s3_renderer = Sapien3Renderer(
                self.u.scene.sub_scenes[0],
                {"name": first_cam, "W": fw, "H": fh, "K_mat": K0, "Twc": self._cam_pose(first_cam), "near": near},
                mode=self.renderer_mode,
                hidden_ids=_ms3_hidden_ids(self.u),
                task="live",
                name=f"live_s{seed}",
            )
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
            atexit.register(self._close_renderer)
        self._check_profile_cameras()
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _close_renderer(self) -> None:
        for obj in (self._s3_renderer, self._ext_renderer):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        self._s3_renderer = None
        self._ext_renderer = None

    def _check_profile_cameras(self) -> None:
        """Refuse an episode whose fixed camera mount disagrees with ``$STEWARD_PROFILE_PATH`` by more than 1 mm."""
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != BODY:
            raise SystemExit(f"{path}: id {prof.get('id')!r} != STEWARD_BODY {BODY!r}")
        p0, R0 = self._root()
        for cam in prof.get("cameras", []):
            cid = cam.get("id")
            if cam.get("body") != "panda_link0" or cid not in self.cameras:
                continue
            T = self._cam_pose(cid)
            live = R0.T @ (T[:3, 3] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            if gap > 0.001:
                raise SystemExit(
                    f"camera {cid} in {self.env_id} is {gap * 1000:.1f} mm from profile {BODY}'s mount; "
                    f"this task needs its own camera profile"
                )

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = _np(pose.to_transformation_matrix())
        if T.ndim == 3:
            T = T[0]
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        return self._mat(self.root_link.pose)

    def _q(self, name):
        return float(_np(self.robot.get_qpos()).reshape(-1)[self.qidx[name]])

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self.t, "episode": self.episode, "joints": self.joints(), "grippers": {"gripper": g},
                "gripper": g, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}}

    def _cam_pose(self, cam):
        E = _np(self.obs["sensor_param"][cam]["extrinsic_cv"]).astype(float)  # world -> camera (OpenCV axes)
        if E.ndim == 3:
            E = E[0]
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def camera_fovy(self, cam: str) -> float:
        K = _np(self.obs["sensor_param"][cam]["intrinsic_cv"]).astype(float)
        if K.ndim == 3:
            K = K[0]
        h = self.cameras[cam][1]
        return float(np.degrees(2.0 * np.arctan(0.5 * h / K[1, 1])))

    def kinematics(self) -> dict:
        poses = {c: self._cam_pose(c) for c in self.cameras}
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": self.t, "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        if self._s3_renderer is not None:
            w, h = self.cameras[cam]
            K = _np(self.obs["sensor_param"][cam]["intrinsic_cv"]).astype(np.float64)
            if K.ndim == 3:
                K = K[0]
            near = float(getattr(self.u._sensors[cam].camera, "near", 0.01))
            views = {
                cam: {
                    "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
                    "Twc": self._cam_pose(cam),
                    "H": h,
                    "W": w,
                    "near": near,
                }
            }
            rgb, depth = self._s3_renderer.render_views(views)[cam]
            return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), np.asarray(depth, dtype=np.float64)
        if self._ext_renderer is not None:
            out = self._ext_renderer.render(cam) if hasattr(self._ext_renderer, "render") else self._ext_renderer(cam)
            rgb = np.ascontiguousarray(out[0][..., :3], dtype=np.uint8)
            depth = np.asarray(out[1], dtype=np.float64)
            if depth.ndim == 3:
                depth = depth[..., 0]
            return rgb, depth
        img = self.obs["sensor_data"][cam]
        rgb = _np(img["rgb"])
        if rgb.ndim == 4:
            rgb = rgb[0]
        depth = _np(img["depth"])
        if depth.ndim == 4:
            depth = depth[0]
        if depth.ndim == 3:
            depth = depth[..., 0]
        # ManiSkill3's default/minimal shaders return depth as int16 in millimeters.
        depth_m = depth.astype(np.float64) / 1000.0 if np.issubdtype(depth.dtype, np.integer) else depth.astype(np.float64)
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth_m

    def rgbd(self, cam) -> bytes:
        return super().rgbd(cam or next(iter(self.cameras)))

    def camera_png(self, cam, width=None, height=None) -> bytes:
        return super().camera_png(cam or next(iter(self.cameras)), width, height)

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill3's pd_ee_delta_pose action: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
        if "gripper" in cmd:
            grip = cmd["gripper"]
            val = next(iter(grip.values())) if isinstance(grip, dict) else grip
            if val not in ("open", "close"):
                raise lb.Unsupported(f"unsupported gripper command: {val!r}")
            self.closed = val == "close"
        return {"ok": True, "t": self.t}

    def _action(self) -> np.ndarray:
        arm = np.zeros(6, dtype=float)
        if self.arm_goal is not None:
            T_curr = self.tcp_root()
            pc, Rc = T_curr[:3, 3], T_curr[:3, :3]
            pg, Rg = self.arm_goal
            if "body_translation" in self.ctrl_frame:
                dp = (Rc.T @ (pg - pc)) / self.pos_bound
            else:
                dp = (pg - pc) / self.pos_bound
            R_err = (Rc.T @ Rg) if "body_aligned_body_rotation" in self.ctrl_frame else (Rg @ Rc.T)
            rv = lb._rotvec(R_err)
            ang = float(np.linalg.norm(rv))
            if ang < 1e-9:
                dr = np.zeros(3, dtype=float)
            else:
                step_ang = min(ang, self.rot_bound)
                dr = _euler_xyz(_rodrigues(rv / ang, step_ang)) / self.rot_scale
            arm = np.concatenate([dp, dr])
        grip = 1.0 if self.closed is None else (-1.0 if self.closed else 1.0)
        return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0).astype(np.float32)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        dt = 1.0 / float(self.u.control_freq)
        while self.t < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(
                    f"episode over at step {self.steps} (horizon {self.max_steps}, "
                    f"success {self.success_step is not None})"
                )
            self.obs, _rew, _term, _trunc, info = self.env.step(self._action())
            self.steps += 1
            self.t = self.steps * dt
            parsed = {}
            for k, v in info.items():
                sv = _scalar(v)
                if sv is not None:
                    parsed[k] = sv
            self.last_info = parsed
            ok = bool(parsed.get("success", False))
            self.success_now = ok
            if ok and self.success_step is None:
                self.success_step = self.steps
                self._dump()
            if self.frame_dt > 0 and self.t >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return self.t

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {"env": self.env_id, "seed": self.seed, "lang": self.instruction, "horizon_steps": self.max_steps,
               "steps": self.steps, "sim_t": round(self.t, 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "info": self.last_info,
               "n_frames": self.n_frames, "telemetry_frames": self.telemetry_frames, "body": BODY,
               "renderer": self.renderer_label, "official_comparable": self.renderer_mode == "native",
               "cameras": list(self.cameras)}
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

    def tcp_root(self):
        p0, R0 = self._root()
        p, R = self.tcp_world()
        T = np.eye(4)
        T[:3, :3] = R0.T @ R
        T[:3, 3] = R0.T @ (p - p0)
        return T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21831)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill3Port(a.env, a.seed, a.out, float(os.environ.get("MS3_FRAME_DT", "0.25")))
    p0, R0 = bot._root()
    cams = {}
    for c in bot.cameras:
        T = bot._cam_pose(c)
        cams[c] = {"p": (R0.T @ (T[:3, 3] - p0)).tolist(), "R_cv": (R0.T @ T[:3, :3]).tolist(),
                   "fovy": bot.camera_fovy(c), "width": bot.cameras[c][0], "height": bot.cameras[c][1]}
    with open(os.path.join(a.out, "tcp_check0.json"), "w") as f:
        json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction,
                   "cameras_in_root": cams}, f)
    lb.serve(bot, a.host, a.port, banner=f"env={a.env} seed={a.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
