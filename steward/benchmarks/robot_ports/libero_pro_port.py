"""LIBERO-PRO robot port: one official LIBERO-PRO episode behind Steward's HTTP robot port.

The episode is LIBERO-PRO's own ``OffScreenRenderEnv`` for a perturbed benchmark task (the 16 ``*_lan``, ``*_object``,
``*_swap``, ``*_task`` suites across ``libero_spatial``, ``libero_object``, ``libero_goal``, ``libero_10``, or the
200-task ``libero_pro`` aggregate), reset to the task's k-th official initial state (``.pruned_init``), then the
evaluation's 5 zero-action steps, then at most ``--max-steps`` official ``env.step`` calls (``configs/eval/default.yaml``
max_steps 600). Cameras: the official ``agentview`` and ``robot0_eye_in_hand`` at ``LB_IMG`` (as ``libero_port``;
the evaluation's own size is 128), RGB plus metric depth (``camera_depths=True``). Success: ``env.check_success()`` after
every ``env.step``, on the evaluator channel only (``<out>/eval.json`` or ``$STEWARD_EVAL_FD``).

Instruction: ``OffScreenRenderEnv.language_instruction`` (parsed from the task's BDDL ``(:language ...)`` clause) takes
precedence over ``task.language``, which LIBERO-PRO derives from the unperturbed BDDL filename.

Instruction: ``OffScreenRenderEnv.language_instruction`` (parsed from the task's BDDL ``(:language ...)`` clause) takes
precedence over ``task.language``, which LIBERO-PRO derives from the unperturbed BDDL filename.

Suite registration: if the environment provides the ``adapter.libero.pro`` registrar alongside stock LIBERO, it is
registered automatically before resolving ``--suite``; standalone LIBERO-PRO checkouts that register their suites
directly in ``libero.libero.benchmark`` work without it.

Robot routes: as ``libero_port.serve`` (7-D ``OSC_POSE`` action from TCP pose + gripper; unsupported commands return
HTTP 400; ``/clock/wait`` advances whole official steps at 20 Hz and returns HTTP 409 after horizon or first success).

Usage: python libero_pro_port.py --suite libero_spatial_swap --task-id 0 --init 0 --port 20993 --out RUN
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402
import renderer_factory as rf  # noqa: E402


def _register_pro_suites() -> None:
    """Register LIBERO-PRO suites when running via the ``adapter.libero.pro`` plugin on stock LIBERO."""
    try:
        pro_mod = importlib.import_module("adapter.libero.pro")
    except ModuleNotFoundError:
        return
    if hasattr(pro_mod, "register"):
        pro_mod.register()


def _resolve_instruction(env, task) -> str:
    """Prefer the BDDL ``(:language ...)`` clause parsed by ``OffScreenRenderEnv`` over filename-derived ``task.language``."""
    env_lang = str(getattr(env, "language_instruction", "") or "").strip()
    if env_lang:
        return env_lang
    return str(getattr(task, "language", "") or "").strip()


class LiberoProPort(lb.LiberoPort):
    """Reuses ``LiberoPort``'s sensor, imaging, OSC_POSE command translation and clock stepping on LIBERO-PRO."""

    def __init__(self, suite: str, task_id: int, init: int, out: str, max_steps: int, frame_dt: float):  # noqa: D107
        import mujoco
        import torch
        from libero.libero import benchmark, get_libero_path
        # The stock suite registrar supplies task order, but its simulator lacks the PRO objects.
        package = Path(get_libero_path("benchmark_root"))
        separate_pro = package.parts[-2:] == ("liberopro", "liberopro")
        if separate_pro:
            sys.path.insert(0, str(package.parents[1]))
            from liberopro.liberopro.envs import OffScreenRenderEnv
        else:
            from libero.libero.envs import OffScreenRenderEnv

        self.out, self.frame_dt, self.max_steps = out, frame_dt, max_steps
        os.makedirs(out, exist_ok=True)
        _register_pro_suites()
        bdict = benchmark.get_benchmark_dict()
        if suite not in bdict:
            raise KeyError(f"unknown LIBERO-PRO suite {suite!r}; available: {sorted(bdict)}")
        bm = bdict[suite]()
        task = bm.get_task(task_id)
        self.suite, self.task_id, self.init = suite, task_id, init
        self.problem_folder = task.problem_folder
        self.task_name = task.name
        native = rf.is_native()
        kw = {"bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
              "camera_heights": lb.IMG_H, "camera_widths": lb.IMG_W}
        if native:
            kw["camera_depths"] = True
        else:
            kw.update(has_offscreen_renderer=False, use_camera_obs=False)
        self.env = OffScreenRenderEnv(**kw)
        self.instruction = _resolve_instruction(self.env, task)
        self.env.seed(0)
        self.obs = self.env.reset()
        init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        if os.path.isfile(init_path):
            states = torch.load(init_path, weights_only=False)
            if not (0 <= init < len(states)):
                raise IndexError(f"init {init} out of range for {suite}[{task_id}] ({len(states)} states)")
            self.obs = self.env.set_init_state(states[init])
            state0 = np.asarray(states[init])
        else:
            if separate_pro:
                raise FileNotFoundError(f"missing LIBERO-PRO initial states at {init_path}")
            if init != 0:
                raise FileNotFoundError(f"no init-state archive at {init_path} (only --init 0 available)")
            state0 = np.asarray(self.env.get_sim_state())
        for _ in range(lb.WAIT_STEPS):
            self.obs, _r, _done, _info = self.env.step(np.zeros(7))
        if native:
            self.deferred = rf.DeferredCameras(self.env.env, lb.CAMERAS, self.obs)
        sim = self.env.env.sim
        self.sim, self.m, self.d = sim, sim.model._model, sim.data._data
        m = self.m
        self.episode = f"libero-pro-{suite}-t{task_id}-i{init}"
        self.cameras = {c: (lb.IMG_W, lb.IMG_H) for c in lb.CAMERAS}
        self.renderer = rf.load_mujoco_renderer(self, hide_groups=(0,), hide_sites=False)
        robot = self.env.env.robots[0]
        self.arm_ctrl = robot.controller
        self.arm_scale = np.asarray(self.arm_ctrl.input_max, float) / np.asarray(self.arm_ctrl.output_max, float)
        self.root = m.body("robot0_base").id
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.arm_names = [f"robot0_joint{i}" for i in range(1, 8)]
        self.finger_names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.dt = 1.0 / float(self.env.env.control_freq)
        self.steps = 0
        self.success_now, self.success_step = False, None
        self.n_frames, self.next_frame = 0, 0.0
        self._check_profile_cameras()
        np.save(os.path.join(out, "state0.npy"), state0)
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _dump(self) -> None:
        rec = {"benchmark": "libero_pro", "suite": self.suite, "problem_folder": self.problem_folder,
               "task_id": self.task_id, "task": self.task_name, "init": self.init, "lang": self.instruction,
               "horizon_steps": self.max_steps, "control_freq": self.env.env.control_freq, "steps": self.steps,
               "sim_t": round(float(self.d.time), 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": lb.BODY, "camera_size": [lb.IMG_W, lb.IMG_H],
               "official_camera_size": (lb.IMG_W, lb.IMG_H) == lb.OFFICIAL_SIZE,
               "renderer": rf.effective_renderer(self),
               "renderer_runtime": getattr(self.renderer, "info", None),
               "official_comparable": lb.renderer_choice() == "native", "goal": self._goal_detail()}
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="libero_spatial_swap")
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--init", type=int, default=0, help="index of the task's official initial state")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20993)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = LiberoProPort(a.suite, a.task_id, a.init, a.out, a.max_steps, float(os.environ.get("LB_FRAME_DT", "0.25")))
    with open(os.path.join(a.out, "tcp_check0.json"), "w") as f:
        json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction}, f)
    lb.serve(bot, a.host, a.port, banner=f"suite={a.suite} task={a.task_id} init={a.init} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("libero_pro")
    main()
