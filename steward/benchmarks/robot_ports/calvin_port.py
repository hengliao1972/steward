"""CALVIN robot port: one CALVIN env-D task episode behind Steward's HTTP robot port.

The environment is calvin_env's ``PlayTableSimEnv`` built from the task_D_D validation config (``merged_config.yaml``,
as calvin_models ``evaluate_policy.get_env`` builds it; tactile camera removed), reset to one official start state
(``robot_obs``/``scene_obs`` of a job in ``jobs.json``: ``get_env_state_for_initial_condition``). One official step is
``env.step`` without its camera render: ``robot.apply_action((pos, orn, gripper))`` (CALVIN's absolute action:
MixedIK -> joint position motors), ``action_repeat`` (8) ``stepSimulation`` calls and ``scene.step()``; each step moves
the target at most the official relative-action limits (``max_rel_pos`` 0.02 m, ``max_rel_orn`` 0.05 rad) toward the
commanded pose. Horizon: ``EP_LEN`` 360 steps (calvin_models evaluate_policy). Success: the official task oracle
(calvin_env ``Tasks`` with ``new_playtable_tasks.yaml``: ``get_task_info_for_set(start_info, env.get_info(), {task})``)
after every step, as ``evaluate_policy.rollout`` checks it; evaluator channel only (``<out>/eval.json``).

Robot routes: as ``libero_port.serve``. ``/command`` {"tcp": 4x4 TCP pose (link ``tcp``) in the root frame
(``panda_link0``)} and/or {"gripper": open|close} (CALVIN's gripper action +1 / -1).

Camera (``CV_CAMERAS``, default ``static``): CALVIN's static camera (pose, fov 10 deg, near/far unchanged) at
``CV_IMG`` (default 200, the config's static camera size), RGB plus metric depth
(``Camera.z_buffer_to_real_distance``), PyBullet TinyRenderer (``use_egl`` off: no GL on the CPU hosts).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          PyBullet TinyRenderer (CPU)
  npu_tex         Ascend NPU T2 textured clay via ``calvin_renderer.py`` (arbitrary H, W including 200x200 & 400x400)
  tex_lit         Ascend NPU T3 lit + shadow map via ``calvin_renderer.py`` (aliases: ``t3``, ``torch_render``)
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth)``

Usage: python calvin_port.py --jobs jobs.json --job rotate_red_block_right__r00 --port 21201 --out RUN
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

BODY = os.environ.get("STEWARD_BODY", "calvin-panda")
CAMERAS = tuple(c for c in os.environ.get("CV_CAMERAS", "static").split(",") if c)
IMG = int(os.environ.get("CV_IMG", "200"))
EP_LEN = 360
MAX_REL_POS, MAX_REL_ORN = 0.02, 0.05


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    if spec.lower() == "t4":
        raise SystemExit("CALVIN does not support T4. Select native, npu_tex, tex_lit or a plugin.")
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


class CalvinPort(lb.LiberoPort):
    def __init__(self, base: str, jobs: str, key: str, out: str, frame_dt: float):  # noqa: D107
        import hydra
        from omegaconf import OmegaConf
        import pybullet as p
        import calvin_env.envs.play_table_env as PTE

        self.p = p
        PTE.get_git_commit_hash = lambda path: "no-git (calvin_env source copy without .git)"  # log line only
        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        job = {j["key"]: j for j in json.load(open(jobs))}[key]
        self.job, self.task_key, self.instruction = key, job["task"], job["instruction"]
        cfg = OmegaConf.load(os.path.join(base, "calvin_policy_candidate/config/merged_config.yaml"))
        ce = os.environ["CALVIN_ENV_ROOT"]
        cfg.data_path = os.path.join(ce, "data")
        cfg.show_gui = False
        if "tactile" in cfg.cameras:
            del cfg.cameras["tactile"]
        cfg.cameras.static.width = IMG
        cfg.cameras.static.height = IMG
        self.env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True, use_egl=False)
        self.oracle = hydra.utils.instantiate(OmegaConf.load(os.path.join(base, "calvin_policy_candidate/new_playtable_tasks.yaml")))
        self.env.reset(robot_obs=np.asarray(job["robot_obs"]), scene_obs=np.asarray(job["scene_obs"]))
        self.start_info = self.env.get_info()
        r = self.env.robot
        self.robot, self.uid, self.cid = r, r.robot_uid, r.cid
        self.max_steps = EP_LEN
        self.episode = f"calvin-D-{key}"
        self.cams = {c.name: c for c in self.env.cameras}
        self.cameras = {c: (IMG, IMG) for c in CAMERAS}
        names = {p.getJointInfo(self.uid, j, physicsClientId=self.cid)[1].decode(): j
                 for j in range(p.getNumJoints(self.uid, physicsClientId=self.cid))}
        self.jidx = names
        self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.finger_names = ["panda_finger_joint1", "panda_finger_joint2"]
        pos, orn = p.getLinkState(self.uid, r.tcp_link_id, physicsClientId=self.cid)[:2]
        self.target = (np.array(pos, float), np.array(orn, float))  # held still until the first command
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer_label = (
            "native_tinyrenderer" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._ext_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            from calvin_renderer import CalvinRenderer

            self._ext_renderer = CalvinRenderer(
                self.env, self.p, self.cid, self.cams, mode=self.renderer_mode,
            )
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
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
    def _root(self):
        """The root link's URDF frame (``panda_link0``). PyBullet reports the base's centre-of-mass frame; the link
        frame is that frame times the inverse of the base's local inertial frame (``getDynamicsInfo``)."""
        p = self.p
        pos, orn = p.getBasePositionAndOrientation(self.uid, physicsClientId=self.cid)
        lpos, lorn = p.getDynamicsInfo(self.uid, -1, physicsClientId=self.cid)[3:5]
        ipos, iorn = p.invertTransform(lpos, lorn)
        pos, orn = p.multiplyTransforms(pos, orn, ipos, iorn)
        return np.array(pos, float), np.array(p.getMatrixFromQuaternion(orn), float).reshape(3, 3)

    def _q(self, name):
        return float(self.p.getJointState(self.uid, self.jidx[name], physicsClientId=self.cid)[0])

    def tcp_world(self):
        pos, orn = self.p.getLinkState(self.uid, self.robot.tcp_link_id, physicsClientId=self.cid)[:2]
        return np.array(pos, float), np.array(self.p.getMatrixFromQuaternion(orn), float).reshape(3, 3)

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self.t, "episode": self.episode, "joints": self.joints(), "grippers": {"gripper": g},
                "gripper": g, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}}

    def _cam_pose(self, cam: str) -> np.ndarray:
        c = self.cams[cam]
        f = np.asarray(c.look_at, float) - np.asarray(c.look_from, float)
        z = f / np.linalg.norm(f)
        x = np.cross(z, np.asarray(c.up_vector, float))
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T = np.eye(4)
        T[:3, :3] = np.stack([x, y, z], axis=1)  # OpenCV axes: x right, y down, z forward
        T[:3, 3] = c.look_from
        return T

    def camera_fovy(self, cam: str) -> float:
        return float(self.cams[cam].fov)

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
        rgb, depth = self.cams[cam].render()
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(depth, dtype=np.float64)

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to CALVIN's action: {unknown}")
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

    def _advance_target(self) -> None:
        """Move the absolute target toward the commanded pose by at most the official per-step limits."""
        if self.arm_goal is None:
            return
        p = self.p
        pos, orn = self.target
        dp = self.arm_goal[0] - pos
        n = float(np.linalg.norm(dp))
        pos = pos + (dp if n <= MAX_REL_POS else dp * (MAX_REL_POS / n))
        R = np.array(p.getMatrixFromQuaternion(orn), float).reshape(3, 3)
        rv = lb._rotvec(self.arm_goal[1] @ R.T)
        a = float(np.linalg.norm(rv))
        if a > 1e-9:
            step = rv * min(1.0, MAX_REL_ORN / a)
            k = step / np.linalg.norm(step)
            th = float(np.linalg.norm(step))
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R = (np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K) @ R
            orn = np.array(_mat2quat_xyzw(R))
        self.target = (pos, orn)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        dt = 1.0 / float(self.env.control_freq)
        while self.t < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            self._advance_target()
            grip = -1 if self.closed else 1
            self.robot.apply_action((tuple(self.target[0]), tuple(self.target[1]), grip))
            for _ in range(self.env.action_repeat):
                self.p.stepSimulation(physicsClientId=self.cid)
            self.env.scene.step()
            self.steps += 1
            self.t = self.steps * dt
            done = self.oracle.get_task_info_for_set(self.start_info, self.env.get_info(), {self.task_key})
            if done and self.success_step is None:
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
        rec = {"job": self.job, "task": self.task_key, "lang": self.instruction, "horizon_steps": self.max_steps,
               "steps": self.steps, "sim_t": round(self.t, 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": BODY, "renderer": self.renderer_label,
               "official_comparable": self.renderer_mode == "native",
               "cameras": list(self.cameras), "image": IMG}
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


def _mat2quat_xyzw(R):
    """Rotation matrix -> PyBullet quaternion (x, y, z, w), Shepperd's method."""
    R = np.asarray(R, float)
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return [x, y, z, w]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=os.environ.get("CALVIN_BASE", ""))
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21201)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = CalvinPort(a.base, a.jobs, a.job, a.out, float(os.environ.get("CV_FRAME_DT", "0.5")))
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction},
              open(os.path.join(a.out, "tcp_check0.json"), "w"))
    lb.serve(bot, a.host, a.port, banner=f"job={a.job} task={bot.task_key} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("calvin")
    main()
