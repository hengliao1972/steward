"""VLABench robot port: one official VLABench evaluation episode behind Steward's HTTP robot port.

The episode is built exactly as VLABench's evaluator builds it (``VLABench/evaluation/evaluator/base.py``
``evaluate_single_episode``): ``load_env(task, episode_config=track[task][index], random_init=False, eval=False,
run_mode="eval")``, ``env.reset()``. One official step is the evaluator's ee-control step with ``max_substeps`` 1:
the commanded grip-site pose -> ``robot.get_qpos_from_ee_pos`` (dm_control IK, the evaluator's call) -> the 7 arm
joint targets plus the two finger targets -> one ``env.step``. Horizon: the task's ``evaluation.max_episode_length``
in ``configs/task_config.json`` (``<task>_series``), else the evaluator's default 200. Success: ``timestep.last()``
(the task's termination condition), checked after every env.step as the evaluator does; evaluator channel only
(``<out>/eval.json``, with the official progress and intention scores at the end).

Robot routes: as ``libero_port.serve``. ``/command`` {"tcp": 4x4 grip-site pose in the root-link frame (``link0``)}
and/or {"gripper": open|close} (finger targets 0.04 m open / 0 closed, VLABench's own values). ``/clock/wait``: whole
official steps (``control_timestep`` 0.1 s); HTTP 409 after the horizon or the first success.

Cameras (``VB_CAMERAS``, default ``forward,left``; the profile's cameras): the scene cameras, also ``right`` and the
hand camera ``franka/Franka_wrist_cam`` (port id ``wrist``), at the observation size ``VB_IMG`` (480,
``env.get_observation``), RGB plus metric depth from dm_control's renderer.

Usage: python vlabench_port.py --track track_1_in_distribution --task select_fruit --episode 0 --port 21101 --out RUN
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "vlabench-franka")
CAMERA_MODELS = {"forward": "forward", "left": "left", "right": "right", "wrist": "franka/Franka_wrist_cam"}
CAMERAS = tuple(c for c in os.environ.get("VB_CAMERAS", "forward,left").split(",") if c)
IMG = int(os.environ.get("VB_IMG", "480"))
OPEN_Q = 0.04


class VLABenchPort(lb.LiberoPort):
    def __init__(self, track: str, task: str, episode: int, out: str, frame_dt: float):  # noqa: D107
        from VLABench.envs import load_env
        import VLABench.robots  # noqa: F401
        import VLABench.tasks  # noqa: F401

        root = os.environ["VLABENCH_ROOT"]
        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.track, self.task_key, self.ep = track, task, episode
        with open(os.path.join(root, "configs/evaluation/tracks", f"{track}.json")) as f:
            cfg = json.load(f)[task][episode]
        with open(os.path.join(root, "configs/task_config.json")) as f:
            tc = json.load(f)
        self.max_steps = int((tc.get(f"{task}_series") or tc.get(task) or {}).get("evaluation", {})
                             .get("max_episode_length", 200))
        self.env = load_env(task, episode_config=cfg, random_init=False, eval=False, run_mode="eval")
        self.env.reset()
        self.instruction = self.env.task.get_instruction()
        self.ph, self.robot = self.env.physics, self.env.robot
        self.m, self.d = self.ph.model.ptr, self.ph.data.ptr
        self.episode = f"vlabench-{track}-{task}-{episode}"
        self.cameras = {c: (IMG, IMG) for c in CAMERAS}
        names = [self.ph.model.id2name(i, "camera") for i in range(self.ph.model.ncam)]
        self.cam_ids = {c: names.index(CAMERA_MODELS[c]) for c in CAMERAS}
        self.arm_names = [f"joint{i}" for i in range(1, 8)]
        self.finger_names = ["finger_joint1", "finger_joint2"]
        self._arm_j = [self.robot.mjcf_model.find("joint", n) for n in self.arm_names]
        self._fin_j = [self.robot.mjcf_model.find("joint", n) for n in self.finger_names]
        self.arm_goal = None
        self.closed = None
        self.qcmd = np.array(self.robot.get_qpos(self.ph), float).reshape(-1)[:7]
        self.telemetry_frames = 0
        self.steps = 0
        self.success_now, self.success_step = False, None
        self.ik_fail = 0
        self.n_frames, self.next_frame = 0, 0.0
        self.native = rf.is_native()
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(), hide_sites=False)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    # ---- frames and state --------------------------------------------------------------------------------------
    def _root(self):
        b = self.ph.bind(self.robot.link_base)
        return np.array(b.xpos, float), np.array(b.xmat, float).reshape(3, 3)

    def _q(self, name):
        j = (self._arm_j + self._fin_j)[(self.arm_names + self.finger_names).index(name)]
        return float(np.ravel(self.ph.bind(j).qpos)[0])

    def tcp_world(self):
        s = self.ph.bind(self.robot.end_effector_site)
        return np.array(s.xpos, float), np.array(s.xmat, float).reshape(3, 3)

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
        return {"stamp": float(self.ph.data.time), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def proprioception(self) -> dict:
        out = super().proprioception()
        out["stamp"] = float(self.ph.data.time)
        return out

    # the render sidecar reads the scene through port.sim.model.get_xml(): the episode's MJCF exported with its assets
    # (dm_control keeps meshes and textures in memory), file paths made absolute
    @property
    def sim(self):
        port = self

        class _Model:
            def get_xml(self):
                import tempfile
                import xml.etree.ElementTree as ET

                from dm_control import mjcf

                out = tempfile.mkdtemp(prefix="vb_scene_")
                mjcf.export_with_assets(port.env.task.root_entity.mjcf_model, out, out_file_name="scene.xml")
                root = ET.parse(os.path.join(out, "scene.xml")).getroot()
                for el in root.iter():
                    rel = el.get("file")
                    if rel is not None and not os.path.isabs(rel):
                        el.set("file", os.path.join(out, rel))
                comp = root.find("compiler")
                if comp is not None:
                    for key in ("assetdir", "meshdir", "texturedir"):
                        comp.attrib.pop(key, None)
                return ET.tostring(root, encoding="unicode")

        class _Sim:
            model = _Model()

        return _Sim()

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        w, h = self.cameras[cam]
        if not self.native:
            rgb, metres = self.renderer.render(CAMERA_MODELS[cam], w, h)
            return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        cid = self.cam_ids[cam]
        rgb = np.asarray(self.ph.render(camera_id=cid, height=h, width=w, depth=False))
        depth = np.asarray(self.ph.render(camera_id=cid, height=h, width=w, depth=True), dtype=np.float64)
        return np.ascontiguousarray(rgb, dtype=np.uint8), depth

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to VLABench's ee-control step: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            self.arm_goal = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
            ok, q = self.robot.get_qpos_from_ee_pos(physics=self.ph, pos=self.arm_goal[0],
                                                    quat=_mat2quat(self.arm_goal[1]))
            if ok:
                self.qcmd = np.asarray(q, float)[:7]
            else:
                self.ik_fail += 1
        if "gripper" in cmd:
            grip = cmd["gripper"]
            self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
        return {"ok": True, "t": float(self.ph.data.time)}

    def _action(self) -> np.ndarray:
        g = 0.0 if self.closed else OPEN_Q
        return np.concatenate([self.qcmd, [g, g]])

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.ph.data.time if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.ph.data.time < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            ts = self.env.step(self._action())
            self.steps += 1
            if ts.last() and self.success_step is None:
                self.success_step, self.success_now = self.steps, True
                self._dump()
            if self.frame_dt > 0 and self.ph.data.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.ph.data.time)

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = float(self.ph.data.time) + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self, final: bool = False) -> None:
        rec = {"track": self.track, "task": self.task_key, "episode": self.ep, "lang": self.instruction,
               "horizon_steps": self.max_steps, "steps": self.steps, "sim_t": round(float(self.ph.data.time), 3),
               "success_now": self.success_now, "success": self.success_step is not None,
               "success_step": self.success_step, "ik_fail": self.ik_fail, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": BODY, "renderer": lb.renderer_choice(),
               "official_comparable": rf.is_native(),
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


def _mat2quat(R):
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--track", default="track_1_in_distribution")
    ap.add_argument("--task", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21101)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = VLABenchPort(a.track, a.task, a.episode, a.out, float(os.environ.get("VB_FRAME_DT", "0.5")))
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction},
              open(os.path.join(a.out, "tcp_check0.json"), "w"))
    lb.serve(bot, a.host, a.port, banner=f"track={a.track} task={a.task} episode={a.episode} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("vlabench")
    main()
