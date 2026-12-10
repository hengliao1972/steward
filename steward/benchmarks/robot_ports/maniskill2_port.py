"""ManiSkill2 robot port: one ManiSkill2 (0.5) task episode behind Steward's HTTP robot port.

The episode is ManiSkill2's own environment (``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose")``),
``reset(seed=SEED)``, then at most ``max_episode_steps`` (200 for the tabletop tasks) official ``env.step`` calls at the
env's control frequency (20 Hz). Success: ``info["success"]`` of every step (ManiSkill2's ``evaluate()``), on the
evaluator channel only (``<out>/eval.json``).

Robot routes: as ``libero_port.serve``. ``/command`` {"tcp": 4x4 TCP pose (``panda_hand_tcp``) in the root frame
(``panda_link0``)} and/or {"gripper": open|close} -> the official 7-D action of ``pd_ee_delta_pose`` (frame ``ee``):
the position and axis-angle step from the achieved TCP pose in the TCP frame, divided by the controller's bounds
(``pos_upper`` 0.1 m, ``rot_bound`` 0.1 rad) and clipped to [-1, 1], and the gripper's normalized target (+1 open,
-1 closed; 0 holds the reset opening before any command).

Cameras (``MS_CAMERAS``, default ``base_camera``): the env's own sensor cameras at ``MS_IMG`` square (default 128; 0 keeps
the task size, 128),
RGB plus depth (``obs["image"][cam]``), poses from ``obs["camera_param"]`` (``extrinsic_cv``).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          ManiSkill2's own SAPIEN 2 renderer (Vulkan GPU or Mesa lavapipe on CPU/NPU hosts)
  npu_tex         Ascend NPU T2 textured clay via ``simplerenv/npu_renderer`` (``benchmark="maniskill2"``)
  tex_lit         Ascend NPU T3 lit PBR deferred shader (aliases: ``t3``, ``torch_render``)
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth[, seg])``

Usage: python maniskill2_port.py --env StackCube-v0 --seed 0 --port 21301 --out RUN
"""
from __future__ import annotations

import argparse
import atexit
import importlib
import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "maniskill2-panda")
CAMERAS = tuple(c for c in os.environ.get("MS_CAMERAS", "base_camera").split(",") if c)
IMG = int(os.environ.get("MS_IMG", "128"))
# ManiSkill2 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "StackCube-v0": "pick up the red cube and place it on the green cube",
    "LiftCube-v0": "lift the red cube at least 0.2 m",  # LiftCube-v0: the cube 0.2 m up (goal_height) or more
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


class _Ms2StandInCamera:
    """Replaces a SAPIEN 2 camera handle so ``env.step()`` skips slow software rasterization."""

    def __init__(self, official, ext_renderer, *, serve: bool):
        self._official = official
        self._ext = ext_renderer
        self._serve = serve
        self.uid = official.uid
        self.camera = official.camera
        self.texture_names = official.texture_names

    def take_picture(self):
        pass

    def get_images(self, take_picture=False):
        h, w = int(self.camera.height), int(self.camera.width)
        if not self._serve:
            images = {}
            if "Color" in self.texture_names:
                images["Color"] = np.zeros((h, w, 4), np.float32)
            if "Position" in self.texture_names:
                images["Position"] = np.zeros((h, w, 4), np.float32)
            if "Segmentation" in self.texture_names:
                images["Segmentation"] = np.zeros((h, w, 4), np.uint32)
            return images
        out = self._ext.render(self.uid) if hasattr(self._ext, "render") else self._ext(self.uid)
        rgb = np.asarray(out[0], dtype=np.uint8)
        depth = np.asarray(out[1], dtype=np.float32)
        actor = np.asarray(out[2], dtype=np.uint32) if len(out) >= 3 else np.zeros((h, w), np.uint32)
        hit = depth > 0
        images = {}
        if "Color" in self.texture_names:
            color = np.ones((h, w, 4), np.float32)
            color[..., :3] = rgb.astype(np.float32) / 255.0
            images["Color"] = color
        if "Position" in self.texture_names:
            K = np.asarray(self.camera.get_intrinsic_matrix(), np.float32)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
            pos = np.zeros((h, w, 4), np.float32)
            pos[..., 0] = (u - cx) / fx * depth
            pos[..., 1] = -(v - cy) / fy * depth
            pos[..., 2] = -depth
            pos[..., 3] = np.where(hit, 0.0, 1.0)
            images["Position"] = pos
        if "Segmentation" in self.texture_names:
            seg = np.zeros((h, w, 4), np.uint32)
            seg[..., 0] = seg[..., 1] = actor
            images["Segmentation"] = seg
        return images

    def get_params(self):
        return self._official.get_params()

    def __getattr__(self, name):
        return getattr(self._official, name)


class ManiSkill2Port(lb.LiberoPort):
    def __init__(self, env_id: str, seed: int, out: str, frame_dt: float):  # noqa: D107
        try:
            import gym
        except ImportError:
            import gymnasium as gym
        import mani_skill2.envs  # noqa: F401  (registers the envs)

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS_LANG") or TASK_TEXT.get(env_id, "")
        # the sensor cameras at MS_IMG square (ManiSkill2's own camera_cfgs; 0 keeps the task size, 128): the
        # evaluation reads the simulator state, not the images, and a 4 cm cube is ~3 px wide at 128
        cfgs = {"camera_cfgs": {"width": IMG, "height": IMG}} if IMG > 0 else {}
        self.env = gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **cfgs)
        res = self.env.reset(seed=seed)
        self.obs = res[0] if isinstance(res, tuple) else res
        self.u = self.env.unwrapped
        self.max_steps = int(self.env.spec.max_episode_steps)
        self.episode = f"maniskill2-{env_id}-s{seed}"
        imgs = self.obs["image"]
        self.cameras = {c: (int(imgs[c]["rgb"].shape[1]), int(imgs[c]["rgb"].shape[0])) for c in CAMERAS}
        self.robot = self.u.agent.robot
        self.tcp = self.u.tcp
        joints = [j.name for j in self.robot.get_active_joints()]
        self.qidx = {n: i for i, n in enumerate(joints)}
        self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.finger_names = ["panda_finger_joint1", "panda_finger_joint2"]
        cfg = self.u.agent.controller.configs["arm"]
        self.pos_bound, self.rot_bound = float(cfg.pos_upper), float(cfg.rot_bound)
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
            "native_sapien_lavapipe" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._ext_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            sx_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simplerenv")
            if sx_dir not in sys.path:
                sys.path.insert(0, sx_dir)
            from npu_renderer import Renderer as Sapien2Renderer

            cam_handles = {c: self.u._cameras[c] for c in CAMERAS}
            self._ext_renderer = Sapien2Renderer(
                self.u, mode=self.renderer_mode, benchmark="maniskill2", cameras=cam_handles,
            )
            self.u._cameras = {
                uid: _Ms2StandInCamera(cam, self._ext_renderer, serve=(uid in cam_handles))
                for uid, cam in self.u._cameras.items()
            }
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
            self.u._cameras = {
                uid: _Ms2StandInCamera(cam, self._ext_renderer, serve=(uid in self.cameras))
                for uid, cam in self.u._cameras.items()
            }
            atexit.register(self._close_renderer)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _close_renderer(self) -> None:
        if self._ext_renderer is not None and hasattr(self._ext_renderer, "close"):
            try:
                self._ext_renderer.close()
            except Exception:
                pass
            self._ext_renderer = None

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = pose.to_transformation_matrix()
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        link0 = next(l for l in self.robot.get_links() if l.name == "panda_link0")
        return self._mat(link0.pose)

    def _q(self, name):
        return float(self.robot.get_qpos()[self.qidx[name]])

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self.t, "episode": self.episode, "joints": self.joints(), "grippers": {"gripper": g},
                "gripper": g, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}}

    def _cam_pose(self, cam):
        E = np.asarray(self.obs["camera_param"][cam]["extrinsic_cv"], float)  # world -> camera (OpenCV axes)
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def camera_fovy(self, cam: str) -> float:
        K = np.asarray(self.obs["camera_param"][cam]["intrinsic_cv"], float)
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
        if self._ext_renderer is not None:
            out = self._ext_renderer.render(cam) if hasattr(self._ext_renderer, "render") else self._ext_renderer(cam)
            rgb = np.ascontiguousarray(out[0][..., :3], dtype=np.uint8)
            depth = np.asarray(out[1], dtype=np.float64)
            if depth.ndim == 3:
                depth = depth[..., 0]
            return rgb, depth
        img = self.obs["image"][cam]
        rgb = np.asarray(img["rgb"])
        depth = np.asarray(img["depth"], dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill2's pd_ee_delta_pose action: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            self.arm_goal = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
        if "gripper" in cmd:
            grip = cmd["gripper"]
            self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
        return {"ok": True, "t": self.t}

    def _action(self) -> np.ndarray:
        arm = np.zeros(6)
        if self.arm_goal is not None:
            pc, Rc = self.tcp_world()
            dp = Rc.T @ (self.arm_goal[0] - pc) / self.pos_bound
            dr = lb._rotvec(Rc.T @ self.arm_goal[1]) / self.rot_bound
            arm = np.concatenate([dp, dr])
        grip = 1.0 if self.closed is None else -1.0 if self.closed else 1.0
        return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        dt = 1.0 / float(self.u.control_freq)
        while self.t < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            out = self.env.step(self._action())
            self.obs, info = out[0], out[-1]
            self.steps += 1
            self.t = self.steps * dt
            self.last_info = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                              for k, v in info.items() if np.isscalar(v)}
            if bool(info.get("success")) and self.success_step is None:
                self.success_step, self.success_now = self.steps, True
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
    ap.add_argument("--port", type=int, default=21301)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill2Port(a.env, a.seed, a.out, float(os.environ.get("MS_FRAME_DT", "0.25")))
    p0, R0 = bot._root()
    cams = {}
    for c in bot.cameras:
        T = bot._cam_pose(c)
        cams[c] = {"p": (R0.T @ (T[:3, 3] - p0)).tolist(), "R_cv": (R0.T @ T[:3, :3]).tolist(),
                   "fovy": bot.camera_fovy(c), "width": bot.cameras[c][0], "height": bot.cameras[c][1]}
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction,
               "cameras_in_root": cams}, open(os.path.join(a.out, "tcp_check0.json"), "w"))
    lb.serve(bot, a.host, a.port, banner=f"env={a.env} seed={a.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
