"""LIBERO robot port: one official LIBERO episode behind Steward's HTTP robot port.

The episode is LIBERO's own ``OffScreenRenderEnv`` for a benchmark task (``libero.libero.benchmark``), reset to the
task's k-th official initial state (``get_task_init_states``), then the evaluation's 5 zero-action steps, then at most
``--max-steps`` official env.step calls (LIBERO ``configs/eval/default.yaml`` max_steps 600). Cameras: LIBERO's
default ``agentview`` and ``robot0_eye_in_hand`` at ``LB_IMG`` (default ``640x480``, as Steward's Cobot cameras; ``128`` is
LIBERO's evaluation size in ``configs/data/default.yaml`` img_h/img_w), RGB plus depth of the same size
(robosuite's camera_depths switch; metres via get_real_depth_map). Success: ``env.check_success()``
after every env.step, on the evaluator channel only (``<out>/eval.json`` or ``$STEWARD_EVAL_FD``).

Robot routes (same as the RoboCasa / SimplerEnv ports):
  /identity /sensors /sensors/proprioception /sensors/kinematics /sensors/rgbd /camera/rgb
  /command  {"tcp": 4x4 grip-site pose in the root-link frame (robot0_base)} and/or {"gripper": open|close}
            -> the official 7-D OSC_POSE action (delta position / axis-angle from the achieved grip-site pose,
            scaled by the controller's own input/output ranges; gripper -1 open, +1 closed, 0 before any command)
  /clock/wait  whole official env.step calls (20 Hz); HTTP 409 after max_steps or the first success

Rendering (``STEWARD_BENCH_RENDERER``): native (the env's own MuJoCo renderer; ``MUJOCO_GL=egl`` on GPU hosts,
``osmesa`` on CPU/NPU hosts) | npu_tex (T2) | tex_lit (T3 PyTorch lit) | t4 (Ascend C PBR) | torch_render | module.path:factory_fn
(non-native modes are not official-comparable).

Usage: python libero_port.py --suite libero_spatial --task-id 0 --init 0 --port 20991 --out RUN
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "libero-mounted-panda")
CAMERAS = ("agentview", "robot0_eye_in_hand")
OFFICIAL_SIZE = (128, 128)  # configs/data/default.yaml img_w, img_h
IMG_W, IMG_H = rf.camera_size("LB_IMG") or OFFICIAL_SIZE
WAIT_STEPS = 5  # LIBERO evaluate.py: "simulate the physics without any actions" x5 after set_init_state


class Unsupported(ValueError):
    pass


class EpisodeOver(RuntimeError):
    pass


def _rotvec(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(a)
    if s < 1e-6:  # a ~ pi: axis from the symmetric part
        k = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        k *= np.sign(w + (w == 0))
        return k / max(np.linalg.norm(k), 1e-12) * a
    return w / (2.0 * s) * a


def renderer_choice() -> str:
    return rf.renderer_choice()


class TorchRenderCameras(rf.SidecarCameras):
    """Backward-compatible alias for sidecar rendering via ``render_sidecar.py``."""

    def __init__(self, port, mode: str = "torch_render", hide_groups=(0,), hide_sites: bool = False):
        super().__init__(port, mode=mode, hide_groups=hide_groups, hide_sites=hide_sites)


class LiberoPort:
    deferred = None  # renderer_factory.DeferredCameras, or None: images come from the last env.step's observations

    def __init__(self, suite: str, task_id: int, init: int, out: str, max_steps: int, frame_dt: float):
        import mujoco
        import torch
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.out, self.frame_dt, self.max_steps = out, frame_dt, max_steps
        os.makedirs(out, exist_ok=True)
        bm = benchmark.get_benchmark_dict()[suite]()
        task = bm.get_task(task_id)
        self.suite, self.task_id, self.init = suite, task_id, init
        self.task_name, self.instruction = task.name, task.language
        native = rf.is_native()
        kw = {"bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
              "camera_heights": IMG_H, "camera_widths": IMG_W}
        if native:
            kw["camera_depths"] = True
        else:
            kw.update(has_offscreen_renderer=False, use_camera_obs=False)
        self.env = OffScreenRenderEnv(**kw)
        self.env.seed(0)
        self.env.reset()
        path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        states = torch.load(path, weights_only=False)
        self.obs = self.env.set_init_state(states[init])
        for _ in range(WAIT_STEPS):
            self.obs, _r, _done, _info = self.env.step(np.zeros(7))
        if native:
            self.deferred = rf.DeferredCameras(self.env.env, CAMERAS, self.obs)
        sim = self.env.env.sim
        self.sim, self.m, self.d = sim, sim.model._model, sim.data._data
        m = self.m
        self.episode = f"libero-{suite}-t{task_id}-i{init}"
        self.cameras = {c: (IMG_W, IMG_H) for c in CAMERAS}
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(0,), hide_sites=False)
        robot = self.env.env.robots[0]
        self.arm_ctrl = robot.controller
        self.arm_scale = np.asarray(self.arm_ctrl.input_max, float) / np.asarray(self.arm_ctrl.output_max, float)
        self.root = m.body("robot0_base").id
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.arm_names = [f"robot0_joint{i}" for i in range(1, 8)]
        self.finger_names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
        _arm_jids = [m.joint(n).id for n in self.arm_names]
        self._arm_home_qpos = np.array([float(self.d.qpos[m.jnt_qposadr[j]]) for j in _arm_jids], dtype=np.float64)
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.dt = 1.0 / float(self.env.env.control_freq)
        self.steps = 0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self._check_profile_cameras()
        np.save(os.path.join(out, "state0.npy"), np.asarray(states[init]))
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def t4_camera_sampling(self):
        """Use two color samples for the object suite's external camera."""
        suite = getattr(self, "suite", "")
        if suite == "libero_object" or suite.startswith("libero_object_"):
            return {"agentview": 2}
        return {}

    def _check_profile_cameras(self) -> None:
        """The body profile ($STEWARD_PROFILE_PATH) fixes the world camera ``agentview`` to the root at its pose in one
        LIBERO arena; refuse an episode whose arena puts it elsewhere (> 1 mm) instead of serving wrong extrinsics."""
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != BODY:
            raise SystemExit(f"{path}: id {prof.get('id')!r} != STEWARD_BODY {BODY!r}")
        p0, R0 = self._root()
        for cam in prof.get("cameras", []):
            if cam.get("body") != "robot0_base":
                continue
            live = R0.T @ (self.d.cam_xpos[self.m.camera(cam["model"]).id] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            if gap > 0.001:
                raise SystemExit(f"camera {cam['model']} is {gap * 1000:.1f} mm from profile {BODY}'s mount; "
                                 f"this arena needs another profile")

    # ---- robot-side state ------------------------------------------------------------------------------------
    def _root(self):
        return self.d.xpos[self.root].copy(), self.d.xmat[self.root].reshape(3, 3).copy()

    def _q(self, name):
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]])

    def joints(self) -> dict:
        return {n: self._q(n) for n in self.arm_names + self.finger_names}

    def gripper(self) -> dict:
        state = None if self.closed is None else ("closed" if self.closed else "open")
        return {"state": state, "holding": None, "fingerQpos": [self._q(n) for n in self.finger_names]}

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": float(self.d.time), "episode": self.episode, "joints": self.joints(),
                "grippers": {"gripper": g}, "gripper": g,
                "tcp": np.round(self.tcp_root(), 6).tolist(),
                "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}}

    def camera_fovy(self, cam: str) -> float:
        return float(self.m.cam_fovy[self.m.camera(cam).id])

    def kinematics(self) -> dict:
        p0, R0 = self._root()
        T_base_world = np.eye(4)
        T_base_world[:3, :3] = R0.T
        T_base_world[:3, 3] = -R0.T @ p0
        poses = {}
        for c in self.cameras:
            cid = self.m.camera(c).id
            pose = np.eye(4)
            pose[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo -> OpenCV axes
            pose[:3, 3] = self.d.cam_xpos[cid]
            poses[c] = pose
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": float(self.d.time), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(),
                              "camera_to_base": np.round(T_base_world @ poses[c], 12).tolist(),
                              "fovy": self.camera_fovy(c),
                              "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def sensors(self) -> dict:
        frame = self.proprioception()
        frame["cameras"] = [{"id": c, "intrinsics": {"width": w, "height": h, "fovy": self.camera_fovy(c)}}
                            for c, (w, h) in self.cameras.items()]
        frame["imaging"], frame["masks"] = "rgbd", False
        return frame

    def telemetry(self, body) -> None:
        self.telemetry_frames += 1

    # ---- imaging ---------------------------------------------------------------------------------------------
    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; official cameras: {list(self.cameras)}")
        if self.renderer is not None:
            rgb, metres = rf.render_step_camera(self, cam)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        from robosuite import macros

        flip = macros.IMAGE_CONVENTION == "opengl"
        rgb, raw = self.deferred.read(cam) if self.deferred else (self.obs[f"{cam}_image"], self.obs[f"{cam}_depth"])
        # robosuite.utils.camera_utils.get_real_depth_map (that module also imports h5py, absent in LIBERO's env)
        extent = float(self.m.stat.extent)
        near, far = float(self.m.vis.map.znear) * extent, float(self.m.vis.map.zfar) * extent
        depth = (near / (1.0 - np.asarray(raw, float) * (1.0 - near / far)))[..., 0]
        if flip:
            rgb, depth = rgb[::-1], depth[::-1]
        return np.ascontiguousarray(rgb), np.asarray(depth, dtype=np.float64)

    def rgbd(self, cam) -> bytes:
        cam = cam or CAMERAS[0]
        rgb, metres = self.image(cam)
        mm = np.rint(metres * 1000.0)
        depth_mm = np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)
        header = self.sensors()
        header.pop("imaging", None)
        buf = io.BytesIO()
        np.savez_compressed(buf, camera=np.array(cam), rgb=rgb, depth=depth_mm, fovy=np.float32(self.camera_fovy(cam)),
                            header=np.array(json.dumps(header)))
        return buf.getvalue()

    def camera_png(self, cam, width=None, height=None) -> bytes:
        from PIL import Image

        rgb, _ = self.image(cam or CAMERAS[0])
        img = Image.fromarray(rgb)
        width, height = int(width or img.size[0]), int(height or img.size[1])
        if img.size != (width, height):
            img = img.resize((width, height))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---- commands --------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise Unsupported(f"not translatable to LIBERO's official action: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            self.arm_goal = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
        if "gripper" in cmd:
            grip = cmd["gripper"]
            self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
        return {"ok": True, "t": float(self.d.time)}

    def _action(self) -> np.ndarray:
        """The official 7-D OSC_POSE action (robosuite 1.4: delta position and axis-angle in the world frame from the
        achieved grip-site pose, scaled by input_max / output_max; the controller clips), gripper -1/+1/0."""
        arm = np.zeros(6)
        if self.arm_goal is not None:
            p_t, R_t = self.arm_goal
            pc, Rc = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
            arm = np.concatenate([p_t - pc, _rotvec(R_t @ Rc.T)]) * self.arm_scale
        grip = 0.0 if self.closed is None else 1.0 if self.closed else -1.0
        return np.concatenate([arm, [grip]])

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.d.time if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.d.time < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                  f"success {self.success_step is not None})")
            self.obs, _r, _done, _info = self.env.step(self._action())
            self.steps += 1
            self._score()
            if self.frame_dt > 0 and self.d.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.d.time)

    # ---- evaluator channel -----------------------------------------------------------------------------------
    def _score(self) -> None:
        ok = bool(self.env.check_success())
        if ok and self.success_step is None:
            self.success_step = self.steps
        if ok != self.success_now:
            self.success_now = ok
            self._dump()

    def _goal_detail(self) -> list:
        """Each goal predicate of the task's BDDL (LIBERO ``parsed_problem["goal_state"]``) with its value and, for
        ``In``/``On``, the parts LIBERO combines (contact, containment / on-top) and the objects' positions; evaluator
        channel only."""
        env = self.env.env
        out = []
        try:
            for state in env.parsed_problem["goal_state"]:
                rec = {"predicate": list(state), "value": bool(env._eval_predicate(state))}
                if len(state) == 3:
                    a, b = env.object_states_dict[state[1]], env.object_states_dict[state[2]]
                    for name in ("check_contact", "check_contain", "check_ontop"):
                        if hasattr(b, name):
                            try:
                                rec[name] = bool(getattr(b, name)(a))
                            except Exception as exc:  # a state type without that check
                                rec[name] = f"n/a ({type(exc).__name__})"
                    for key, st in ((state[1], a), (state[2], b)):
                        try:
                            rec[f"pos:{key}"] = [round(float(v), 4) for v in st.get_geom_state()["pos"]]
                        except Exception as exc:  # a site state has no geom state
                            rec[f"pos:{key}"] = f"n/a ({type(exc).__name__})"
                out.append(rec)
        except Exception as exc:  # diagnostics never break the evaluator record
            out.append({"error": f"{type(exc).__name__}: {exc}"})
        return out

    def _dump(self) -> None:
        rec = {"suite": self.suite, "task_id": self.task_id, "task": self.task_name, "init": self.init,
               "lang": self.instruction, "horizon_steps": self.max_steps, "control_freq": self.env.env.control_freq,
               "steps": self.steps, "sim_t": round(float(self.d.time), 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": BODY, "camera_size": [IMG_W, IMG_H],
               "official_camera_size": (IMG_W, IMG_H) == OFFICIAL_SIZE,
               "renderer": rf.effective_renderer(self),
               "renderer_runtime": getattr(self.renderer, "info", None),
               "official_comparable": renderer_choice() == "native", "goal": self._goal_detail()}
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = float(self.d.time) + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def tcp_root(self):
        p0, R0 = self._root()
        T = np.eye(4)
        T[:3, :3] = R0.T @ self.d.site_xmat[self.site].reshape(3, 3)
        T[:3, 3] = R0.T @ (self.d.site_xpos[self.site] - p0)
        return T

    def ik_check(self, req: dict) -> dict:
        """Read-only damped-least-squares Jacobian IK check for pose chains in ``robot0_base``."""
        import mujoco

        chains = req.get("chains") or []
        pos_tol = float(req.get("pos_tol_m", 0.015))
        rot_tol_deg = float(req.get("rot_tol_deg", 8.0))
        max_iters = int(req.get("max_iters", 80))
        damping = float(req.get("damping", 0.05))
        max_dq = float(req.get("max_dq", 0.25))

        m = self.m
        arm_jids = [m.joint(n).id for n in self.arm_names]
        qpos_adrs = np.array([m.jnt_qposadr[j] for j in arm_jids], dtype=np.int32)
        dof_adrs = np.array([m.jnt_dofadr[j] for j in arm_jids], dtype=np.int32)
        jnt_low = np.array([m.jnt_range[j, 0] for j in arm_jids], dtype=np.float64)
        jnt_high = np.array([m.jnt_range[j, 1] for j in arm_jids], dtype=np.float64)
        jnt_span = np.maximum(jnt_high - jnt_low, 1e-6)
        q_mid = 0.5 * (jnt_low + jnt_high)
        home_q_raw = getattr(self, "_arm_home_qpos", None)
        init_q_arm = (
            np.asarray(home_q_raw, dtype=np.float64).copy()
            if home_q_raw is not None
            else None
        )
        q_cur_arm = np.asarray(self.d.qpos[qpos_adrs], dtype=np.float64).copy()
        q_pref = (0.75 * init_q_arm + 0.25 * q_mid) if init_q_arm is not None else q_mid
        q_ref_posture = init_q_arm if init_q_arm is not None else q_mid
        n_arm_dof = len(dof_adrs)

        p0, R0 = self._root()
        scratch = mujoco.MjData(m)
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)

        def _solve_one(p_tgt_w: np.ndarray, R_tgt_w: np.ndarray) -> dict:
            pos_err = float("inf")
            rot_err_deg = float("inf")
            J_arm = np.zeros((6, n_arm_dof), dtype=np.float64)
            eye_arm = np.eye(n_arm_dof, dtype=np.float64)
            for _ in range(max_iters):
                mujoco.mj_kinematics(m, scratch)
                mujoco.mj_comPos(m, scratch)
                pc = scratch.site_xpos[self.site]
                Rc = scratch.site_xmat[self.site].reshape(3, 3)
                e_pos = p_tgt_w - pc
                e_rot = _rotvec(R_tgt_w @ Rc.T)
                pos_err = float(np.linalg.norm(e_pos))
                rot_err_deg = math.degrees(float(np.linalg.norm(e_rot)))
                if pos_err <= pos_tol * 0.4 and rot_err_deg <= rot_tol_deg * 0.4:
                    break
                mujoco.mj_jacSite(m, scratch, jacp, jacr, self.site)
                J_arm[:3, :] = jacp[:, dof_adrs]
                J_arm[3:, :] = jacr[:, dof_adrs]
                err = np.concatenate([e_pos, e_rot])
                A = J_arm @ J_arm.T + (damping * damping) * np.eye(6, dtype=np.float64)
                dq_task = J_arm.T @ np.linalg.solve(A, err)
                if n_arm_dof > 6:
                    J_pinv_J = J_arm.T @ np.linalg.solve(A, J_arm)
                    dq_null = 0.15 * ((eye_arm - J_pinv_J) @ (q_pref - scratch.qpos[qpos_adrs]))
                    null_norm = float(np.linalg.norm(dq_null))
                    if null_norm > 0.10:
                        dq_null *= 0.10 / null_norm
                    dq = dq_task + dq_null
                else:
                    dq = dq_task
                step_norm = float(np.linalg.norm(dq))
                if step_norm > max_dq:
                    dq *= max_dq / step_norm
                scratch.qpos[qpos_adrs] = np.clip(scratch.qpos[qpos_adrs] + dq, jnt_low, jnt_high)

            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            pc = scratch.site_xpos[self.site]
            Rc = scratch.site_xmat[self.site].reshape(3, 3)
            pos_err = float(np.linalg.norm(p_tgt_w - pc))
            rot_err_deg = math.degrees(float(np.linalg.norm(_rotvec(R_tgt_w @ Rc.T))))
            mujoco.mj_jacSite(m, scratch, jacp, jacr, self.site)
            J_arm[:3, :] = jacp[:, dof_adrs]
            J_arm[3:, :] = jacr[:, dof_adrs]
            manip = math.sqrt(max(0.0, float(np.linalg.det(J_arm @ J_arm.T))))
            q_sol = scratch.qpos[qpos_adrs]
            joint_margin = float(np.min(np.minimum((q_sol - jnt_low) / jnt_span, (jnt_high - q_sol) / jnt_span)))
            posture_cost = float(np.sqrt(np.mean(((q_sol - q_ref_posture) / jnt_span) ** 2)))
            joint_jump = float(np.sqrt(np.mean((q_sol - q_cur_arm) ** 2)))
            return {
                "reachable": bool(pos_err <= pos_tol and rot_err_deg <= rot_tol_deg),
                "pos_err_m": pos_err,
                "rot_err_deg": rot_err_deg,
                "manipulability": manip,
                "joint_margin": max(0.0, min(0.5, joint_margin)),
                "posture_cost": round(posture_cost, 4),
                "joint_jump": round(joint_jump, 4),
            }

        def _eval_chain(chain_in, seed_qpos_arm) -> list:
            scratch.qpos[:] = self.d.qpos[:]
            if seed_qpos_arm is not None:
                scratch.qpos[qpos_adrs] = seed_qpos_arm
            out_r = []
            for T_raw in chain_in:
                T_b = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                p_w = p0 + R0 @ T_b[:3, 3]
                R_w = R0 @ T_b[:3, :3]
                out_r.append(_solve_one(p_w, R_w))
            return out_r

        results = []
        for chain in chains:
            pose_res = _eval_chain(chain, None)
            used_home_seed = False
            n_ok = sum(1 for r in pose_res if r["reachable"])
            all_ok = n_ok == len(pose_res) and len(pose_res) > 0
            poor_posture = all_ok and any(
                r["joint_margin"] < 0.06 or r["posture_cost"] > 0.26 for r in pose_res
            )
            if (n_ok < len(pose_res) or poor_posture) and init_q_arm is not None:
                home_res = _eval_chain(chain, init_q_arm)
                n_home_ok = sum(1 for r in home_res if r["reachable"])
                if n_home_ok > n_ok:
                    pose_res = home_res
                    used_home_seed = True
                elif all_ok and n_home_ok == len(pose_res):
                    pc_cur = max(r["posture_cost"] for r in pose_res)
                    pc_home = max(r["posture_cost"] for r in home_res)
                    jm_cur = min(r["joint_margin"] for r in pose_res)
                    jm_home = min(r["joint_margin"] for r in home_res)
                    if pc_home + 0.04 < pc_cur and jm_home >= jm_cur - 0.01:
                        pose_res = home_res
                        used_home_seed = True
            for r in pose_res:
                r["needs_unwind"] = used_home_seed
            results.append(pose_res)
        return {"results": results}


def serve(backend, host: str, port: int, banner: str = "") -> None:
    routes = {
        ("GET", "/identity"): lambda q, b: backend.identity(),
        ("GET", "/sensors"): lambda q, b: backend.sensors(),
        ("GET", "/sensors/proprioception"): lambda q, b: backend.proprioception(),
        ("GET", "/sensors/kinematics"): lambda q, b: backend.kinematics(),
        ("GET", "/sensors/rgbd"): lambda q, b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
        ("GET", "/camera/rgb"): lambda q, b: (backend.camera_png(q.get("camera"), q.get("width"), q.get("height")),
                                              "image/png"),
        ("GET", "/tcp"): lambda q, b: {"tcp": np.round(backend.tcp_root(), 6).tolist()},
        ("POST", "/ik"): lambda q, b: backend.ik_check(b or {}),
        ("POST", "/command"): lambda q, b: backend.command(b or {}),
        ("POST", "/telemetry"): lambda q, b: (backend.telemetry(b), {"accepted": True})[1],
        ("POST", "/clock/wait"): lambda q, b: {"t": backend.wait_until(
            float(b["until"]) if b and "until" in b else None, float((b or {}).get("seconds", 0.0)),
            float((b or {}).get("timeoutS", 5.0)))},
        ("POST", "/clock/release"): lambda q, b: {"ok": True},
        ("POST", "/clock/renew"): lambda q, b: {"ok": True},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"null") if n else None
            fn = routes.get((method, url.path))
            if fn is None:
                return self._send(404, json.dumps({"error": f"no route {method} {url.path}"}).encode(), "application/json")
            try:
                out = fn(q, b)
            except TimeoutError as exc:
                return self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Unsupported as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            except EpisodeOver as exc:
                return self._send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
            except KeyError as exc:
                return self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                return self._send(500, json.dumps({"error": repr(exc)[:500]}).encode(), "application/json")
            if isinstance(out, tuple):
                return self._send(200, out[0], out[1])
            self._send(200, json.dumps(out).encode(), "application/json")

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    server = HTTPServer((host, port), Handler)  # single thread: the GL context belongs to this thread
    print(f"robot port up on {host}:{server.server_port} {banner}", flush=True)
    server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--init", type=int, default=0, help="index of the task's official initial state")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20991)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = LiberoPort(a.suite, a.task_id, a.init, a.out, a.max_steps, float(os.environ.get("LB_FRAME_DT", "0.25")))
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction},
              open(os.path.join(a.out, "tcp_check0.json"), "w"))
    serve(bot, a.host, a.port, banner=f"suite={a.suite} task={a.task_id} init={a.init} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("libero")
    main()
