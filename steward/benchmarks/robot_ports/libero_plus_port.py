"""LIBERO-Plus robot port: one official LIBERO-Plus episode behind Steward's HTTP robot port.

The episode is LIBERO-Plus's own ``OffScreenRenderEnv`` for a benchmark task (``libero.libero.benchmark``), reset to
the task's k-th official initial state (``bm.get_task_init_states``), then the evaluation's 5 zero-action steps, then
at most ``--max-steps`` official ``env.step`` calls (``configs/eval/default.yaml`` max_steps 600). Cameras: the
official ``agentview`` and ``robot0_eye_in_hand`` at ``LB_IMG`` (as ``libero_port``; the evaluation's own size is 128),
RGB plus metric depth (``camera_depths=True``); for Sensor Noise tasks, LIBERO-Plus applies its image corruption
inside ``OffScreenRenderEnv.step``. Those tasks default to 128 and accept only square sizes up to 256, because the
corruption functions assume square images and use a 256 x 256 fog map. Success: ``env.check_success()`` after every ``env.step``, on the evaluator
channel only (``<out>/eval.json`` or ``$STEWARD_EVAL_FD``).

Instruction: ``OffScreenRenderEnv.language_instruction`` (parsed from the task's BDDL ``(:language ...)`` clause;
matches rewritten prompts for Language Instructions tasks and avoids perturbation filename suffixes on other tasks).

Body profile check (``$STEWARD_PROFILE_PATH``): enforced (< 1 mm on ``agentview``) on tasks without a Camera
Viewpoints perturbation so table vs floor arena mismatches are still refused; for Camera Viewpoints tasks, the
intentional viewpoint shift is permitted and logged in ``eval.json``, while ``/sensors/kinematics`` always reports
live ``cam_xpos`` / ``cam_xmat`` poses.

Robot routes: as ``libero_port.serve`` (7-D ``OSC_POSE`` action from TCP pose + gripper; unsupported commands return
HTTP 400; ``/clock/wait`` advances whole official steps at 20 Hz and returns HTTP 409 after horizon or first success).

Usage: python libero_plus_port.py --suite libero_spatial --task-id 0 --init 0 --port 20992 --out RUN
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402


def _load_init_states(bm, task, task_id: int):
    """Load official initial states via LIBERO-Plus's ``get_task_init_states`` (handles perturbation filename routing
    and ``libero_newobj`` layout tasks), with ``weights_only=False`` compatibility for PyTorch >= 2.6."""
    import torch
    from libero.libero import get_libero_path

    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        try:
            return bm.get_task_init_states(task_id)
        except UnboundLocalError:
            path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
            return orig_load(path, weights_only=False)
    finally:
        torch.load = orig_load


def _task_meta(benchmark_mod, suite: str, task_name: str) -> dict:
    """Optional category / difficulty metadata from LIBERO-Plus's ``task_classification.json`` (evaluator channel)."""
    path = os.path.join(os.path.dirname(benchmark_mod.__file__), "task_classification.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            entries = json.load(f).get(suite, [])
        for item in entries:
            if item.get("name") == task_name:
                return {"category": item.get("category"), "difficulty_level": item.get("difficulty_level")}
    except (OSError, ValueError):
        pass
    return {}


def _camera_size(bddl_file: str) -> tuple[int, int]:
    """``(width, height)`` for a task. Sensor Noise tasks, whose filename ends in ``_noise_N``, default to the
    official size; an explicit ``LB_IMG`` must be square and at most 256 there."""
    if "_view_" not in bddl_file or "_initstate_" not in bddl_file:
        return lb.IMG_W, lb.IMG_H
    init_state = bddl_file.split("_initstate_", 1)[1].split(".")[0]
    if "_noise_" not in init_state or int(init_state.split("_noise_", 1)[1]) == 0:
        return lb.IMG_W, lb.IMG_H
    w, h = rf.camera_size("LB_IMG", default="0") or lb.OFFICIAL_SIZE
    if w != h:
        raise SystemExit(f"LB_IMG={w}x{h}: LIBERO-Plus Sensor Noise tasks need a square size")
    allow_hires = os.environ.get("LB_ALLOW_HI_RES_NOISE", "").strip().lower() in ("1", "true", "yes")
    if (not allow_hires and w > 256) or (allow_hires and w > 512):
        raise SystemExit(f"LB_IMG={w}x{h}: LIBERO-Plus Sensor Noise tasks need a square size of at most {512 if allow_hires else 256}")
    return w, h


def _patch_fog_for_resolution(ew=None) -> None:
    """Scale LIBERO-Plus ``fog()`` ``plasma_fractal`` mapsize for resolutions above 256px (e.g. 360/512)."""
    if ew is None:
        from libero.libero.envs import env_wrapper as ew
    orig_fog = getattr(ew, "fog", None)
    if orig_fog is None or getattr(orig_fog, "_steward_res_patched", False):
        return

    _fog_cfg = [
        (0.5, 3),
        (1.0, 2.8),
        (1.5, 2.5),
        (2.0, 2.2),
        (2.5, 2.0),
        (3.0, 1.8),
        (3.5, 1.6),
        (4.0, 1.5),
        (4.5, 1.4),
        (5.0, 1.3),
    ]

    def _fog_patched(x, severity=1):
        arr_u8 = np.asarray(x)
        h, w = int(arr_u8.shape[0]), int(arr_u8.shape[1])
        if max(h, w) <= 256:
            return orig_fog(x, severity=severity)
        c = _fog_cfg[int(severity) - 1]
        arr = arr_u8 / 255.0
        max_val = arr.max()
        mapsize = 1 << (max(h, w) - 1).bit_length()
        arr = arr + c[0] * ew.plasma_fractal(mapsize=mapsize, wibbledecay=c[1])[:h, :w][..., np.newaxis]
        return np.clip(arr * max_val / (max_val + c[0]), 0.0, 1.0) * 255.0

    _fog_patched._steward_res_patched = True
    ew.fog = _fog_patched


class LiberoPlusPort(lb.LiberoPort):
    """Reuses ``LiberoPort``'s sensor, imaging, OSC_POSE command translation and clock stepping on LIBERO-Plus."""

    def t4_camera_sampling(self):
        """Retain the original LIBERO-Plus image before visual perturbations."""
        return {}

    def __init__(self, suite: str, task_id: int, init: int, out: str, max_steps: int, frame_dt: float):  # noqa: D107
        import mujoco
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.out, self.frame_dt, self.max_steps = out, frame_dt, max_steps
        os.makedirs(out, exist_ok=True)
        bm = benchmark.get_benchmark_dict()[suite]()
        task = bm.get_task(task_id)
        self.suite, self.task_id, self.init = suite, task_id, init
        self.problem_folder = task.problem_folder
        self.task_name = task.name
        self.plus_meta = _task_meta(benchmark, suite, task.name)
        native = rf.is_native()
        self.size = _camera_size(task.bddl_file)
        kw = {"bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
              "camera_heights": self.size[1], "camera_widths": self.size[0]}
        if native:
            kw["camera_depths"] = True
        else:
            kw.update(has_offscreen_renderer=False, use_camera_obs=False)
        self.env = OffScreenRenderEnv(**kw)
        self.instruction = getattr(self.env, "language_instruction", None) or task.language
        self.noise = int(getattr(self.env, "noise", 0) or 0)
        if self.noise != 0:
            _patch_fog_for_resolution()
        if not native and self.noise != 0:
            # OffScreenRenderEnv.step applies sensor noise to obs["agentview_image"], which is absent when
            # use_camera_obs=False; defer the exact same LIBERO-Plus corruption to image("agentview") on NPU frames.
            self.env.noise = 0
        self.env.seed(0)
        self.env.reset()
        states = _load_init_states(bm, task, task_id)
        if not (0 <= init < len(states)):
            raise IndexError(f"init {init} out of range for {suite}[{task_id}] ({len(states)} states)")
        self.obs = self.env.set_init_state(states[init])
        for _ in range(lb.WAIT_STEPS):
            self.obs, _r, _done, _info = self.env.step(np.zeros(7))
        if native and self.noise == 0:  # Sensor Noise tasks corrupt the image inside every env.step
            self.deferred = rf.DeferredCameras(self.env.env, lb.CAMERAS, self.obs)
        sim = self.env.env.sim
        self.sim, self.m, self.d = sim, sim.model._model, sim.data._data
        m = self.m
        inner = self.env.env
        self.view_params = (
            int(getattr(inner, "horizon_view", 0)),
            int(getattr(inner, "vertical_view", 0)),
            float(getattr(inner, "scale_factor", 1.0)),
            int(getattr(inner, "end_point_rot", 0)),
            int(getattr(inner, "end_point_vertical", 0)),
        )
        self.camera_perturbed = self.view_params != (0, 0, 1.0, 0, 0)
        self.camera_shift_mm = 0.0
        self.episode = f"libero-plus-{suite}-t{task_id}-i{init}"
        self.cameras = {c: self.size for c in lb.CAMERAS}
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(0,), hide_sites=False)
        robot = inner.robots[0]
        self.arm_ctrl = robot.controller
        self.arm_scale = np.asarray(self.arm_ctrl.input_max, float) / np.asarray(self.arm_ctrl.output_max, float)
        self.root = m.body("robot0_base").id
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.arm_names = [f"robot0_joint{i}" for i in range(1, 8)]
        self.finger_names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.dt = 1.0 / float(inner.control_freq)
        self.steps = 0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self._check_profile_cameras()
        np.save(os.path.join(out, "state0.npy"), np.asarray(states[init]))
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _check_profile_cameras(self) -> None:
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != lb.BODY:
            raise SystemExit(f"{path}: id {prof.get('id')!r} != STEWARD_BODY {lb.BODY!r}")
        p0, R0 = self._root()
        for cam in prof.get("cameras", []):
            if cam.get("body") != "robot0_base":
                continue
            live = R0.T @ (self.d.cam_xpos[self.m.camera(cam["model"]).id] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            self.camera_shift_mm = round(gap * 1000.0, 3)
            if gap > 0.001 and not self.camera_perturbed:
                raise SystemExit(f"camera {cam['model']} is {gap * 1000:.1f} mm from profile {lb.BODY}'s mount; "
                                 f"this arena needs another profile")

    def image(self, cam: str):
        rgb, depth = super().image(cam)
        if self.renderer is not None and self.noise != 0 and cam == "agentview":
            from PIL import Image
            from libero.libero.envs import env_wrapper as ew
            from robosuite import macros

            # The official wrapper corrupts the raw sensor image before conversion to top-row-first RGB.
            flip = rf.t5_enabled() and macros.IMAGE_CONVENTION == "opengl"
            pil_image = Image.fromarray(rgb[::-1] if flip else rgb)
            n = self.noise
            if n <= 10:
                corrupted = ew.motion_blur(pil_image, severity=n)
            elif n <= 20:
                corrupted = ew.gaussian_blur(pil_image, severity=n - 10)
            elif n <= 30:
                corrupted = ew.zoom_blur(pil_image, severity=n - 20)
            elif n <= 40:
                _patch_fog_for_resolution(ew)
                corrupted = ew.fog(pil_image, severity=n - 30)
            elif n <= 50:
                corrupted = ew.glass_blur(pil_image, severity=n - 40)
            else:
                return rgb, depth
            pixels = np.asarray(corrupted, dtype=np.uint8)
            rgb = np.ascontiguousarray(pixels[::-1] if flip else pixels)
        return rgb, depth

    def _dump(self) -> None:
        rec = {"benchmark": "libero_plus", "suite": self.suite, "problem_folder": self.problem_folder,
               "task_id": self.task_id, "task": self.task_name, "init": self.init, "lang": self.instruction,
               "horizon_steps": self.max_steps, "control_freq": self.env.env.control_freq, "steps": self.steps,
               "sim_t": round(float(self.d.time), 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": lb.BODY, "camera_size": list(self.size),
               "official_camera_size": self.size == lb.OFFICIAL_SIZE,
               "renderer": rf.effective_renderer(self),
               "renderer_runtime": getattr(self.renderer, "info", None),
               "official_comparable": rf.is_native(), "noise": self.noise,
               "nonstandard_hires_noise": bool(self.noise != 0 and max(self.size) > 256),
               "camera_perturbed": self.camera_perturbed, "camera_shift_mm": self.camera_shift_mm,
               "goal": self._goal_detail()}
        rec.update(self.plus_meta)
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--init", type=int, default=0, help="index of the task's official initial state")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20992)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = LiberoPlusPort(a.suite, a.task_id, a.init, a.out, a.max_steps, float(os.environ.get("LB_FRAME_DT", "0.25")))
    with open(os.path.join(a.out, "tcp_check0.json"), "w") as f:
        json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction}, f)
    lb.serve(bot, a.host, a.port, banner=f"suite={a.suite} task={a.task_id} init={a.init} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("libero_plus")
    main()
