"""MetaWorld robot port: one MetaWorld v3 task variant behind Steward's HTTP robot port.

The episode is MetaWorld's own environment class (``metaworld.env_dict.ALL_V3_ENVIRONMENTS[task]``) with the task
variant k indexed across successive MT1 seeds from zero. Reset once, then at most ``max_path_length`` (500) official
``env.step`` calls. Success: ``info["success"]`` of every env.step (MetaWorld's own evaluation flag), on the evaluator
channel only (``<out>/eval.json``).

Robot routes (same as the LIBERO port, ``libero_port.serve``):
  /command  {"tcp": 4x4 grip-site pose in the root-link frame (``base``)} and/or {"gripper": open|close}
            -> the official 4-D action: the position step toward the target divided by the environment's
            ``action_scale`` (the env clips it to [-1, 1]), and the gripper effort -1 open / +1 closed (0 before any
            command). MetaWorld's hand orientation is fixed by its mocap, so the target's rotation is not
            translatable: it is ignored and the largest rotation asked for is recorded (``eval.json`` rot_ignored_deg).
  /clock/wait  whole official env.step calls; HTTP 409 after max_path_length or the first success.

Cameras (``MW_CAMERAS``, default ``corner,gripperPOV``; MetaWorld's evaluation is state based and names no camera):
model cameras of the task XML at ``MW_IMG`` (default 480, MetaWorld's render size) square, RGB plus depth from MuJoCo's renderer
(``STEWARD_BENCH_RENDERER=native``) or from ``render_sidecar.py`` on an NPU (``torch_render``; not
official-comparable). The grip site is MetaWorld's own TCP point (``env.tcp_center``: the pads' midpoint).

Usage: python metaworld_port.py --task bin-picking-v3 --variant 0 --port 21001 --out RUN
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402  (HTTP serve loop, sidecar client, camera helpers)
import renderer_factory as rf  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "metaworld-sawyer")
CAMERAS = tuple(c for c in os.environ.get("MW_CAMERAS", "corner,gripperPOV").split(",") if c)
IMG = int(os.environ.get("MW_IMG", "480"))
ROOT_BODY = "base"
# MetaWorld names no task text; the port's instruction per task is the benchmark's own task description wording
# (MetaWorld README task list), used only to name the task's objects in the instruction.
TASK_TEXT = {
    "bin-picking-v3": "pick up the green cube and place it in the blue bin",
    "shelf-place-v3": "pick up the blue block and place it on the shelf",
    "basketball-v3": "pick up the basketball and place it in the hoop",
    "assembly-v3": "pick up the gray ring and place it on the red peg",
}


def _is_active_goal_site(
    name: str,
    alpha: float,
    site_pos,
    site_xpos,
    target_pos,
) -> bool:
    """Return True if a MuJoCo site is MetaWorld's visible active goal marker."""
    if alpha <= 0.0 or not name:
        return False
    low = name.lower()
    if low == "goal":
        return True
    if "goal" in low and target_pos is not None:
        tpos = np.asarray(target_pos, dtype=float)
        return bool(
            np.linalg.norm(np.asarray(site_xpos, dtype=float) - tpos) < 1e-3
            or np.linalg.norm(np.asarray(site_pos, dtype=float) - tpos) < 1e-3
        )
    return False


def _configure_goal_site_visibility(model, data, target_pos=None) -> list[str]:
    """Hide non-goal debug/robot sites via alpha=0 while keeping active goal marker sites visible.

    Mutating ``site_rgba[..., 3]`` (rather than ``opt.sitegroup[:] = 0``) works uniformly across:
    - Native ``mujoco.Renderer`` / ``mjv_updateScene`` (omits alpha==0 sites from both RGB and depth,
      while keeping the active goal sphere in RGB and depth for 3D localization);
    - ``render_sidecar.py`` via ``sim.model.get_xml()`` / ``mj_saveLastXML`` (serializes runtime
      ``site_rgba`` and ``site_pos``, whereas ``site_group`` mutations are not emitted);
    - NPU/PyTorch renderers (``npu_tex``, ``tex_lit``, ``torch_render``), whose ``mjx_dump.hide_invisible``
      automatically moves ``alpha == 0`` sites into a hidden site group.
    """
    import mujoco

    kept: list[str] = []
    for i in range(int(model.nsite)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or ""
        alpha = float(model.site_rgba[i, 3])
        if _is_active_goal_site(name, alpha, model.site_pos[i], data.site_xpos[i], target_pos):
            kept.append(name)
        else:
            model.site_rgba[i, 3] = 0.0
            if int(model.site_matid[i]) >= 0:
                model.site_matid[i] = -1
    return kept


def _variant_task(mt1, task: str, variant: int):
    """Keep seed-zero indices stable and use the next seed for each additional block."""
    if type(variant) is not int or variant < 0:
        raise ValueError("Expected a non-negative MetaWorld variant index")
    tasks = mt1(task, seed=0).train_tasks
    seed, index = divmod(variant, len(tasks))
    if seed:
        tasks = mt1(task, seed=seed).train_tasks
    return tasks[index]


class MetaWorldPort(lb.LiberoPort):
    """Reuses the LIBERO port's sensor, imaging and evaluator code paths; the environment is MetaWorld's."""

    project_cubes = True
    t4_shadow_limit = 2048

    def configure_t4_camera(self, renderer):
        """Preserve cube texture projection on broad mesh faces."""
        renderer.project_cubes = self.project_cubes
        renderer.shadow_limit = self.t4_shadow_limit

    def __init__(self, task: str, variant: int, out: str, frame_dt: float):  # noqa: D107  (no super().__init__)
        import mujoco
        import metaworld
        from metaworld.env_dict import ALL_V3_ENVIRONMENTS

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.task_key, self.variant = task, variant
        self.instruction = os.environ.get("MW_LANG") or TASK_TEXT.get(task, "")
        selected = _variant_task(metaworld.MT1, task, variant)
        self.env = ALL_V3_ENVIRONMENTS[task](render_mode=None)
        self.env.set_task(selected)
        self.mw_obs, _ = self.env.reset()
        self.max_steps = int(self.env.max_path_length)
        self.m, self.d = self.env.model, self.env.data
        self.visible_goal_sites = _configure_goal_site_visibility(
            self.m, self.d, getattr(self.env, "_target_pos", None)
        )
        self.episode = f"metaworld-{task}-v{variant}"
        self.cameras = {c: (IMG, IMG) for c in CAMERAS}
        for c in CAMERAS:
            self.m.camera(c)  # KeyError for a camera the task XML lacks
        # world cameras rolled upside down (image up pointing down in the world; MetaWorld's corner camera) are served
        # turned by 180 degrees; embodiment_from_model mounts them turned about the optical axis to match
        self.upright = {c for c in CAMERAS if int(self.m.cam_bodyid[self.m.camera(c).id]) == 0
                        and float(self.d.cam_xmat[self.m.camera(c).id][7]) < 0}
        self.root = self.m.body(ROOT_BODY).id
        self.mocap_off = np.array(self.d.mocap_pos[0]) - np.asarray(self.env.tcp_center, float)  # unloaded, at reset
        self.site = None
        self.arm_names = [f"right_j{i}" for i in range(7)]
        self.finger_names = ["r_close", "l_close"]
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.steps = 0
        self.success_now, self.success_step = False, None
        self.last_info = {}
        self.rot_ignored = 0.0
        self.n_frames, self.next_frame = 0, 0.0
        self.native = rf.is_native()
        if self.native:
            self._gl = {}
            self.renderer = None
        else:
            # Non-goal marker sites are hidden via site_rgba[..., 3] = 0; keep active goal sites visible.
            self.renderer = rf.load_mujoco_renderer(self, hide_groups=(), hide_sites=False)
        np.save(os.path.join(out, "state0.npy"), np.concatenate([self.d.qpos, self.d.qvel]))
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    # the sidecar client reads the model XML through port.sim.model.get_xml()
    @property
    def sim(self):
        port = self

        class _Model:
            def get_xml(self):
                import tempfile
                import xml.etree.ElementTree as ET
                from pathlib import Path
                import mujoco

                with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
                    mujoco.mj_saveLastXML(f.name, port.m)
                    with open(f.name) as xf:
                        root = ET.fromstring(xf.read())
                base_dir = Path(port.env.model_name).resolve().parent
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
                    folder = (dirs["meshdir"] if el.tag in ("mesh", "skin", "hfield")
                              else dirs["texturedir"] if el.tag == "texture" else None)
                    el.set("file", os.path.realpath((folder or dirs["assetdir"] or base_dir) / rel))
                return ET.tostring(root, encoding="unicode")

        class _Sim:
            model = _Model()

        return _Sim()

    # ---- robot-side state ----------------------------------------------------------------------------------------
    def tcp_world(self):
        p = np.asarray(self.env.tcp_center, float)
        R = self.d.body("hand").xmat.reshape(3, 3).copy()
        return p, R

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": BODY}

    def gripper(self) -> dict:
        state = None if self.closed is None else ("closed" if self.closed else "open")
        return {"state": state, "holding": None, "fingerQpos": [self._q(n) for n in self.finger_names]}

    def camera_fovy(self, cam: str) -> float:
        return float(self.m.cam_fovy[self.m.camera(cam).id])

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        rgb, depth = self._render(cam)
        if cam in self.upright:
            rgb, depth = rgb[::-1, ::-1], depth[::-1, ::-1]
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(depth, dtype=np.float64)

    def _hand_in_root(self) -> np.ndarray:
        R0 = self.d.xmat[self.root].reshape(3, 3)
        return R0.T @ (self.d.body("hand").xpos - self.d.xpos[self.root])

    def joints(self) -> dict:
        """The arm joints and fingers as simulated, plus the profile's planning joints ``mw_x/y/z``: MetaWorld moves
        the hand by its mocap weld (translation only), so the hand's position in the root frame."""
        out = super().joints()
        p = self._hand_in_root()
        out.update(mw_x=float(p[0]), mw_y=float(p[1]), mw_z=float(p[2]))
        return out

    def kinematics(self) -> dict:
        out = super().kinematics()
        turn = np.diag([-1.0, -1.0, 1.0, 1.0])  # 180 degrees about the optical axis (OpenCV z)
        ref = out["reference_camera"]
        for c, v in out["views"].items():
            T = np.asarray(v["camera_to_reference"], float)
            T = (turn if ref in self.upright else np.eye(4)) @ T @ (turn if c in self.upright else np.eye(4))
            v["camera_to_reference"] = np.round(T, 12).tolist()
            if c in self.upright and "camera_to_base" in v:
                T_cb = np.asarray(v["camera_to_base"], float) @ turn
                v["camera_to_base"] = np.round(T_cb, 12).tolist()
        return out

    def _render(self, cam: str):
        w, h = self.cameras[cam]
        if not self.native:
            rgb, metres = self.renderer.render(cam, w, h)
            return np.asarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)
        import mujoco

        r = self._gl.get((w, h))
        if r is None:
            r = self._gl[(w, h)] = mujoco.Renderer(self.m, h, w)
        # Non-goal marker sites (e.g. leftEndEffector/rightEndEffector/basesite) are hidden via alpha=0 at init;
        # keep default sitegroups enabled so MetaWorld's active goal marker sphere remains visible in RGB and depth.
        opt = mujoco.MjvOption()
        r.update_scene(self.d, camera=cam, scene_option=opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=cam, scene_option=opt)
        depth = r.render().astype(np.float64)
        r.disable_depth_rendering()
        return np.ascontiguousarray(rgb), depth

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to MetaWorld's official action: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            R_t = R0 @ T[:3, :3]
            _, Rc = self.tcp_world()
            self.rot_ignored = max(self.rot_ignored, math.degrees(np.linalg.norm(lb._rotvec(R_t @ Rc.T))))
            self.arm_goal = (p0 + R0 @ T[:3, 3], R_t)
        if "gripper" in cmd:
            grip = cmd["gripper"]
            self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
        return {"ok": True, "t": float(self.d.time)}

    def _action(self) -> np.ndarray:
        arm = np.zeros(3)
        if self.arm_goal is not None:
            # MetaWorld adds action * action_scale to the mocap target (not to the hand), so the step drives the mocap
            # target to the goal shifted by the reset mocap-to-TCP offset; an error measured at the hand would keep
            # pushing the target while the weld lags under a load (overshoot, oscillation)
            arm = (self.arm_goal[0] + self.mocap_off - self.d.mocap_pos[0]) / float(self.env.action_scale)
        grip = 0.0 if self.closed is None else 1.0 if self.closed else -1.0
        return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        import time

        target = (self.d.time if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        while self.d.time < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            self.mw_obs, _r, _te, _tr, info = self.env.step(self._action())
            self.steps += 1
            self.last_info = {k: float(v) for k, v in info.items() if np.isscalar(v)}
            ok = bool(info["success"])
            if ok and self.success_step is None:
                self.success_step = self.steps
            if ok != self.success_now:
                self.success_now = ok
                self._dump()
            if self.frame_dt > 0 and self.d.time >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return float(self.d.time)

    # ---- evaluator channel ---------------------------------------------------------------------------------------
    def _dump(self) -> None:
        rec = {"task": self.task_key, "variant": self.variant, "lang": self.instruction,
               "horizon_steps": self.max_steps, "steps": self.steps, "sim_t": round(float(self.d.time), 3),
               "success_now": self.success_now, "success": self.success_step is not None,
               "success_step": self.success_step, "info": self.last_info, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": BODY, "renderer": rf.effective_renderer(self),
               "renderer_runtime": getattr(self.renderer, "info", None),
               "official_comparable": rf.is_native(),
               "cameras": list(self.cameras), "image": IMG,
               "rot_ignored_deg": round(self.rot_ignored, 2)}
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

    def ik_check(self, req: dict) -> dict:
        """3-DoF mocap workspace-envelope reachability check for MetaWorld's translation-only hand."""
        chains = req.get("chains") or []
        pos_tol = float(req.get("pos_tol_m", 0.015))
        hand_low = np.asarray(getattr(self.env, "hand_low", [-0.5, 0.4, 0.05]), dtype=np.float64)
        hand_high = np.asarray(getattr(self.env, "hand_high", [0.5, 1.0, 0.5]), dtype=np.float64)
        span = np.maximum(hand_high - hand_low, 1e-6)
        p0, R0 = self._root()
        results = []
        for chain in chains:
            chain_res = []
            for T_raw in chain:
                T_b = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
                if not np.all(np.isfinite(T_b)):
                    chain_res.append({
                        "reachable": False, "pos_err_m": float("inf"), "rot_err_deg": 0.0,
                        "manipulability": 0.0, "joint_margin": 0.0,
                    })
                    continue
                p_w = p0 + R0 @ T_b[:3, 3]
                p_mocap = p_w + self.mocap_off
                clipped = np.clip(p_mocap, hand_low, hand_high)
                pos_err = float(np.linalg.norm(p_mocap - clipped))
                reachable = bool(pos_err <= pos_tol)
                margin = float(np.min(np.minimum((p_mocap - hand_low) / span, (hand_high - p_mocap) / span)))
                chain_res.append({
                    "reachable": reachable,
                    "pos_err_m": pos_err,
                    "rot_err_deg": 0.0,
                    "manipulability": 1.0 if reachable else 0.0,
                    "joint_margin": max(0.0, min(0.5, margin)),
                })
            results.append(chain_res)
        return {"results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--variant", type=int, default=0, help="zero-based task index across successive MT1 seeds")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21001)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = MetaWorldPort(a.task, a.variant, a.out, float(os.environ.get("MW_FRAME_DT", "0.25")))
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction},
              open(os.path.join(a.out, "tcp_check0.json"), "w"))
    lb.serve(bot, a.host, a.port, banner=f"task={a.task} variant={a.variant} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("metaworld")
    main()
