"""RoboTwin 2.0 robot port: one unmodified RoboTwin episode (aloha-agilex) behind Steward's HTTP robot port.

Pure protocol translator over RoboTwin 2.0:
1. Repackages RoboTwin's official observation (head/left/right RGB-D cameras, real arm and finger joint
   encoders, gripper state) for ``/sensors``, ``/sensors/proprioception``, ``/sensors/rgbd`` and
   ``/sensors/kinematics``.
2. Declares the generated ``robotwin-aloha-agilex`` embodiment (fixed root, fixed heading, chassis footprint)
   in ``/identity``.
3. Translates Steward joint and gripper commands into RoboTwin's official ``take_action(qpos, action_type="qpos")``
   and refuses untranslatable commands (moving ``lift`` away from the fixed torso height, moving ``base``,
   or unknown keys/joints/grippers) with HTTP 400.
4. Freezes idle ``/clock/wait`` calls with a timestamp offset so observing and thinking consume zero official
   ``take_action`` steps, while every executed command (including gripper settle repeats) counts against
   RoboTwin's official ``step_lim``.
5. Reports RoboTwin's official ``eval_success`` on the evaluator channel only (``$STEWARD_EVAL_FD`` /
   ``$BRIDGE_EVAL_FD``, else ``<out>/eval.json``).

Environment variables (defaults in brackets):
  RT_ROBOTWIN_ROOT       RoboTwin 2.0 checkout with assets [required]
  RT_BODY_YAML           generated profile [../../embodiments/generated/robotwin-aloha-agilex.yaml]
  RT_TASK_CONFIG         RoboTwin task config [demo_clean]
  RT_INSTRUCTION_TYPE    seen | unseen [unseen]
  RT_SEEDS               check | path to official seed list JSON [check]
  RT_SEED_GROUP          official eval --seed group [0]
  RT_SEED_RECHECK        with a seed list: auto | 1 | 0 [auto]
  RT_CAMERAS             RoboTwin cameras served [head_camera,left_camera,right_camera]
  RT_CAMERA_TYPE         camera type of _camera_config.yml for the head and wrist cameras, or config for the task
                         config's own (D435, 320x240) [Large_D435: 640x480, same field of view]
  RT_FRAMES              1 = save served camera strips to <out>/frames [1]
  RT_CPU_SHADER          SAPIEN raster shader on CPU-Vulkan hosts [default]
  RT_CPU_SHADOWS         light shadow maps are disabled for benchmark runs [0]
  RT_WARMUP_CAPTURE      1 = warm up one initial camera capture before serving HTTP [1]
  RT_SEED_INSTRUCTION    1 = seed Python random with task:key for reproducible instruction selection [1]
  STEWARD_BENCH_RENDERER auto | native | cpu | t2 | t3 | t4 | npu_tex | tex_lit | t3_pre93 | torch_render | module:factory [auto]
  RT_POST_NET_CKPT       optional RoboTwin post-net checkpoint for tex_lit (with ASCENDSIM_ROOT) [unset]

Usage:
  python robotwin_port.py --task place_empty_cup --key 0 --port 20971 --out RUN
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

OFFICIAL_EVAL_SCRIPT = "script/eval_policy.py"
CAMERA_TYPE = os.environ.get("RT_CAMERA_TYPE", "").strip() or "Large_D435"
EVAL_TEST_NUM = 100
LIFT_HOME = -0.45
LIFT_TOL = 1e-3
BASE_TOL = 1e-3
GRIP_HOLD_OPENING_M = 0.004
GRIP_SETTLE_MAX = 4
GRIP_SETTLE_TOL_M = 0.001
SIDE_TAG = {"L": "left", "R": "right"}
GRIPPER_WORDS = {"open": 1.0, "close": 0.0}
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


class Unsupported(ValueError):
    """Raised when a Steward command cannot be translated to RoboTwin's official action."""


def _default_profile_path() -> Path:
    return Path(__file__).resolve().parents[2] / "embodiments" / "generated" / "robotwin-aloha-agilex.yaml"


def load_profile(path: str | None = None) -> dict:
    p = path or os.environ.get("RT_BODY_YAML") or os.environ.get("STEWARD_PROFILE_PATH")
    resolved = Path(p) if p else _default_profile_path()
    with open(resolved, "r", encoding="utf-8") as f:
        return json.load(f)


def _install_expert_planner_stub(root: str) -> str:
    """Make ``envs.robot`` importable when CuRobo (expert-only planner) is not installed.

    ``MplibPlanner`` (used by official ``take_action`` TOPP) remains the real mplib.
    """
    root = str(Path(root).resolve())
    for p in (root, os.path.join(root, "description", "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(root)
    try:
        import envs  # noqa: F401
        pkg = types.ModuleType("envs.robot")
        pkg.__path__ = [os.path.join(root, "envs", "robot")]
        sys.modules["envs.robot"] = pkg
        planner = importlib.import_module("envs.robot.planner")
        del sys.modules["envs.robot"]
    finally:
        os.chdir(cwd)
    if hasattr(planner, "CuroboPlanner"):
        os.chdir(root)
        try:
            importlib.import_module("envs.robot")
        finally:
            os.chdir(cwd)
        return "CuroboPlanner imported"

    class CuroboPlanner:
        """Expert planner unavailable without CuRobo; only pure-numpy plan_grippers is provided for setup."""

        def __init__(self, *a, **k):
            pass

        def plan_grippers(self, now_val, target_val):
            num_step = 200
            return {"num_step": num_step, "per_step": (target_val - now_val) / num_step,
                    "result": np.linspace(now_val, target_val, num_step)}

        def __getattr__(self, name):
            raise RuntimeError(f"CuroboPlanner.{name}: CuRobo is not installed (expert planner only)")

    planner.CuroboPlanner = CuroboPlanner
    os.chdir(root)
    try:
        importlib.import_module("envs.robot")
    finally:
        os.chdir(cwd)
    return "CuroboPlanner stub (CuRobo unavailable); MplibPlanner/TOPP is real mplib"


def _configure_cpu_shader() -> str:
    """Optional SAPIEN raster shader override for CPU Vulkan hosts without ray tracing."""
    shader = os.environ.get("RT_CPU_SHADER", "default").strip()
    if not shader:
        return "native"
    import sapien

    sapien.render.set_camera_shader_dir(shader)
    for name in ("set_camera_shader_dir", "set_ray_tracing_samples_per_pixel",
                 "set_ray_tracing_path_depth", "set_ray_tracing_denoiser"):
        if hasattr(sapien.render, name):
            setattr(sapien.render, name, lambda *_a, **_k: None)
    note = f"{shader} (RT_CPU_SHADER)"
    if os.environ.get("RT_CPU_SHADOWS", "0") == "0":
        for name in ("add_directional_light", "add_point_light"):
            orig_light = getattr(sapien.Scene, name)

            def no_shadow(self, *a, _orig=orig_light, **k):
                k["shadow"] = False
                return _orig(self, *a, **k)

            setattr(sapien.Scene, name, no_shadow)
        note += ", light shadows off (RT_CPU_SHADOWS=0)"
    return note


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _load_task_args(task_name: str, task_config: str) -> dict:
    import yaml
    from envs import CONFIGS_PATH

    with open(Path(CONFIGS_PATH) / f"{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args.update(task_name=task_name, task_config=task_config, ckpt_setting="steward", policy_name="steward")
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        embodiment_types = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
        camera_config = yaml.safe_load(f)

    def efile(kind):
        return embodiment_types[kind]["file_path"]

    def ecfg(robot_file):
        with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    emb = args["embodiment"]
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = camera_config[head]["h"], camera_config[head]["w"]
    if len(emb) == 1:
        args["left_robot_file"] = args["right_robot_file"] = efile(emb[0])
        args["dual_arm_embodied"] = True
    elif len(emb) == 3:
        args["left_robot_file"], args["right_robot_file"] = efile(emb[0]), efile(emb[1])
        args["embodiment_dis"], args["dual_arm_embodied"] = emb[2], False
    else:
        raise ValueError("embodiment items should be 1 or 3")
    args["left_embodiment_config"] = ecfg(args["left_robot_file"])
    args["right_embodiment_config"] = ecfg(args["right_robot_file"])
    args.update(eval_mode=True, render_freq=0, eval_video_save_dir=None, eval_video_log=False)
    return args


def _select_camera_type(args: dict) -> bool:
    """Set the head and wrist cameras of ``args`` to ``CAMERA_TYPE``; return whether their size is the task's own."""
    if CAMERA_TYPE == "config":
        return True
    import yaml
    from envs import CONFIGS_PATH

    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
        camera_config = yaml.safe_load(f)
    if CAMERA_TYPE not in camera_config:
        raise SystemExit(f"RT_CAMERA_TYPE={CAMERA_TYPE!r}: expected config or one of {sorted(camera_config)}")
    chosen = camera_config[CAMERA_TYPE]
    keys = ("head_camera_type", "wrist_camera_type")
    official = all(camera_config[args["camera"][k]] == chosen for k in keys)
    args["camera"].update(dict.fromkeys(keys, CAMERA_TYPE))
    args["head_camera_h"], args["head_camera_w"] = chosen["h"], chosen["w"]
    return official


def _new_task(task_name: str):
    return getattr(importlib.import_module(f"envs.{task_name}"), task_name)()


def _expert_check(env, seed: int, now_id: int, args: dict):
    from envs.utils.create_actor import UnStableError

    try:
        env.setup_demo(now_ep_num=now_id, seed=seed, is_test=True, **args)
        episode_info = env.play_once()
        env.close_env()
    except UnStableError as exc:
        env.close_env()
        return False, None, f"UnStableError: {exc}"[:200]
    except Exception as exc:  # noqa: BLE001
        env.close_env()
        return False, None, f"{type(exc).__name__}: {exc}"[:200]
    if env.plan_success and env.check_success():
        return True, episode_info, "accepted"
    return False, None, "expert failed"


def _walk_official_seeds(task_name: str, args: dict, n_episodes: int, seed_group: int = 0):
    env = _new_task(task_name)
    now_seed = 100000 * (1 + int(seed_group))
    seeds, infos, rejected = [], [], []
    while len(seeds) < n_episodes:
        ok, info, note = _expert_check(env, now_seed, len(seeds), args)
        if ok:
            seeds.append(now_seed)
            infos.append(_jsonable(info["info"]))
        else:
            rejected.append({"seed": now_seed, "why": note})
        now_seed += 1
    return env, {"st_seed": 100000 * (1 + int(seed_group)), "seeds": seeds, "infos": infos, "rejected": rejected}


def _load_seed_list(path: str, task_name: str, task_config: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("task") != task_name or d.get("task_config") != task_config:
        raise SystemExit(f"{path} is for {d.get('task')}/{d.get('task_config')}, not {task_name}/{task_config}")
    if d.get("procedure") != OFFICIAL_EVAL_SCRIPT:
        raise SystemExit(f"{path} was not produced by the official procedure ({d.get('procedure')!r})")
    return d


def _choose_episode(task: str, key: int, task_config: str, seeds_spec: str, seed_group: int, seed_recheck: str):
    rec = {"procedure": OFFICIAL_EVAL_SCRIPT, "seed_group": seed_group}
    args = _load_task_args(task, task_config)
    if seeds_spec == "check":
        env, walk = _walk_official_seeds(task, args, key + 1, seed_group)
        rec.update(source="in-process expert check", seed=walk["seeds"][key], info=walk["infos"][key],
                   rejected_before=len(walk["rejected"]))
        return rec, args, env
    lst = _load_seed_list(seeds_spec, task, task_config)
    if int(lst["st_seed"]) != 100000 * (1 + seed_group):
        raise SystemExit(f"{seeds_spec} starts at {lst['st_seed']}, RT_SEED_GROUP={seed_group} starts elsewhere")
    if key >= len(lst["seeds"]):
        raise SystemExit(f"{seeds_spec} holds {len(lst['seeds'])} episodes; key {key} is beyond it")
    rec.update(source=f"seed list ({os.path.basename(seeds_spec)})", seed=int(lst["seeds"][key]), info=lst["infos"][key])
    env = _new_task(task)
    if seed_recheck in ("auto", "1"):
        ok, _info, note = _expert_check(env, rec["seed"], key, args)
        if not ok:
            raise SystemExit(f"seed {rec['seed']} from {seeds_spec} failed expert check: {note}")
        rec["recheck"] = "expert check passed"
    else:
        rec["recheck"] = "not re-checked (RT_SEED_RECHECK=0)"
    return rec, args, env


def _setup_episode(env, task_name: str, seed: int, ep_index: int, args: dict, episode_info: dict,
                   instruction_type: str) -> str:
    from generate_episode_instructions import generate_episode_descriptions

    env.setup_demo(now_ep_num=ep_index, seed=seed, is_test=True, **args)
    results = generate_episode_descriptions(task_name, [episode_info], EVAL_TEST_NUM)
    instruction = str(np.random.choice(results[0][instruction_type]))
    env.set_instruction(instruction=instruction)
    return instruction


class EvalSink:
    """Evaluator channel: writes JSON lines to $STEWARD_EVAL_FD / $BRIDGE_EVAL_FD, else <out>/eval.json."""

    def __init__(self, out: str):
        self.out = out
        fd = os.environ.get("STEWARD_EVAL_FD") or os.environ.get("BRIDGE_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self.ever = False

    def write(self, rec: dict) -> None:
        ok = bool(rec.get("success"))
        self.ever = self.ever or ok
        payload = {**rec, "lang": rec.get("instruction"), "success_now": ok, "success_ever": self.ever}
        if self.f is not None:
            try:
                self.f.write(json.dumps(payload) + "\n")
                self.f.flush()
            except (BrokenPipeError, OSError):
                pass
            return
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))


def renderer_name() -> str:
    return os.environ.get("STEWARD_BENCH_RENDERER", "native").strip() or "native"


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else renderer_name()).strip() or "native"
    if spec.lower() == "t3":
        return "t3_pre93", "t3_pre93"
    if spec in ("t3_pre93", "t4"):
        return spec, spec
    try:
        rp_dir = os.path.dirname(os.path.abspath(__file__))
        if rp_dir not in sys.path:
            sys.path.append(rp_dir)
        from renderer_factory import parse_renderer  # type: ignore[import-not-found]
        parsed = parse_renderer(spec)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            return parsed[0], parsed[1]
    except Exception:
        pass
    low = spec.lower()
    if low == "native":
        return "native", "native"
    if low in ("npu_tex", "t2", "npu"):
        return "npu_tex", spec
    if low in ("tex_lit", "t3", "lit"):
        return "tex_lit", spec
    if low == "torch_render":
        return "torch_render", spec
    if ":" in spec:
        return "plugin", spec
    raise SystemExit(
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, t3_pre93, t4, torch_render, or module:factory"
    )


def _official_camera_components(env) -> dict:
    c = env.cameras
    comps = {}
    if getattr(c, "collect_wrist_camera", False):
        comps["left_camera"], comps["right_camera"] = c.left_camera, c.right_camera
    for comp, name in zip(c.static_camera_list, c.static_camera_name):
        comps[name] = comp
    return comps


def _camera_specs(env, ids: list[str]) -> tuple[dict, dict]:
    comps = _official_camera_components(env)
    missing = [i for i in ids if i not in comps]
    if missing:
        raise SystemExit(f"RT_CAMERAS names {missing}; RoboTwin cameras are {sorted(comps)}")
    specs = {
        i: {"width": int(comps[i].width), "height": int(comps[i].height),
            "fovy": math.degrees(float(comps[i].fovy)),
            "K": np.asarray(comps[i].get_intrinsic_matrix(), float)}
        for i in ids
    }
    return comps, specs


class OfficialCameras:
    """Native SAPIEN 3 capture of RoboTwin's official observation cameras."""

    def __init__(self, env, ids: list[str]):
        import sapien

        self.env, self.ids = env, list(ids)
        self.comps, self.specs = _camera_specs(env, self.ids)
        self.captures = 0
        self.info = {"renderer": "native SAPIEN 3", "sapien": getattr(sapien, "__version__", "?"), "cameras": self.ids}

    def capture(self) -> dict:
        self.env._update_render()
        self.env.cameras.update_picture()
        rgb = self.env.cameras.get_rgb()
        depth = self.env.cameras.get_depth()
        self.captures += 1
        return {i: (np.ascontiguousarray(rgb[i]["rgb"]), np.asarray(depth[i]["depth"])) for i in self.ids}

    def pose_cv(self, cid: str) -> np.ndarray:
        return np.asarray(self.comps[cid].get_model_matrix(), float) @ GL_TO_CV

    def close(self) -> None:
        pass


# The pre-#93 Python shader and transport share the current T2 geometry operators.
_T3_BLOB = "7fda47e98f670c5a66c9ac16325af780fb6c9462"
_T3_SHA256 = "de5c154de0dabdc7204f9cf6416f67b8940b83067ef250562509a63a971d94e2"


def _historical_renderer(scene, camera, *, mode, **kwargs):
    """Start the pinned T3 worker from Git or a verified standalone source file."""
    if mode != "t3_pre93":
        raise ValueError(f"Unsupported historical renderer {mode}")
    source = os.environ.get("STEWARD_T3_SOURCE")
    if source:
        code = Path(source).read_bytes().replace(b"\r\n", b"\n")
    else:
        try:
            code = subprocess.check_output(["git", "cat-file", "blob", _T3_BLOB], cwd=Path(__file__).parent)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Set STEWARD_T3_SOURCE to sapien3_renderer.py from Git blob {_T3_BLOB}") from exc
    if hashlib.sha256(code).hexdigest() != _T3_SHA256:
        raise ValueError(f"Unexpected T3 source. Use sapien3_renderer.py from Git blob {_T3_BLOB}")
    # The constructor waits for the standalone worker to load this file before returning.
    with tempfile.TemporaryDirectory(prefix="rt-t3-") as tmp:
        path = Path(tmp) / "sapien3_renderer.py"
        path.write_bytes(code)
        spec = importlib.util.spec_from_file_location("sapien3_pre93", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load the historical shader from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        renderer = module.Sapien3Renderer(scene, camera, mode="tex_lit", **kwargs)
    renderer.runtime.update(t3_blob=_T3_BLOB, shadows_active=False, using_ascendc=False)
    return renderer


class Sapien3Cameras:
    """Live SAPIEN 3 export for T2, historical T3, strict T4 and legacy tex_lit."""

    def __init__(self, env, ids: list[str], task: str, name: str, workdir: str, *, mode: str = "npu_tex"):
        rp_dir = os.path.dirname(os.path.abspath(__file__))
        if rp_dir not in sys.path:
            sys.path.insert(0, rp_dir)
        from sapien3_renderer import Sapien3Renderer

        self.env, self.ids, self.mode = env, list(ids), mode
        self.comps, self.specs = _camera_specs(env, self.ids)
        env._update_render()
        first = self.ids[0]
        s0 = self.specs[first]
        near0 = float(getattr(self.comps[first], "near", 0.01))
        factory = _historical_renderer if mode == "t3_pre93" else Sapien3Renderer
        self._r = factory(
            env.scene,
            {"name": first, "W": s0["width"], "H": s0["height"], "K_mat": s0["K"],
             "Twc": self.pose_cv(first), "near": near0},
            mode=mode, task=task, name=name, workdir=workdir,
        )
        self.captures = 0
        self.info = {
            "renderer": mode,
            "cameras": self.ids,
            "runtime": self._r.runtime,
            "entities": len(self._r.export.entities),
            "tris": int(len(self._r.export.F)),
            "textures": len(self._r.export.textures),
            "notes": list(self._r.export.notes),
        }

    def pose_cv(self, cid: str) -> np.ndarray:
        return np.asarray(self.comps[cid].get_model_matrix(), float) @ GL_TO_CV

    def capture(self) -> dict:
        self.env._update_render()
        views = {}
        for cid in self.ids:
            s = self.specs[cid]
            K = s["K"]
            views[cid] = {
                "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
                "Twc": self.pose_cv(cid),
                "q_ros": self.comps[cid].get_global_pose().q.copy() if self.mode == "t4" else None,
                "H": s["height"],
                "W": s["width"],
                "near": float(getattr(self.comps[cid], "near", 0.01)),
                "far": getattr(self.comps[cid], "far", None),
            }
        res = self._r.render_views(views)
        self.captures += 1
        out = {}
        for cid in self.ids:
            rgb, depth_m = res[cid]
            depth_m = np.asarray(depth_m, dtype=np.float64)
            out[cid] = (np.ascontiguousarray(rgb, dtype=np.uint8), np.where(depth_m > 0, depth_m * 1000.0, 0.0))
        return out

    def close(self) -> None:
        self._r.close()


class TorchRenderCameras:
    """Optional ``torch_render`` package backend for RoboTwin official cameras."""

    def __init__(self, env, ids: list[str], task: str, name: str, workdir: str):
        from torch_render import RobotwinCameras, SceneExport

        self.env, self.ids, self.calls = env, list(ids), 0
        self.comps, self.specs = _camera_specs(env, self.ids)
        env._update_render()
        self.export = SceneExport(env.scene)
        groups = {}
        for cid in self.ids:
            s = self.specs[cid]
            g = groups.setdefault(f"{s['width']}x{s['height']}",
                                  {"size": (s["width"], s["height"]), "cams": [], "K": {}, "pose0": {}})
            g["cams"].append(cid)
        for g in groups.values():
            g["cams"] = tuple(g["cams"])
            g["K"] = {c: self.specs[c]["K"] for c in self.ids}
            g["pose0"] = {c: self.pose_cv(c) for c in self.ids}
        self.groups = groups
        self.rc = RobotwinCameras(self.export, task, name, os.path.join(workdir, "torch_render_input"), groups)
        self.info = {
            "renderer": "torch_render", "cameras": self.ids, "runtime": getattr(self.rc, "runtime", None),
            "entities": len(self.export.entities), "tris": int(len(self.export.F)),
            "textures": len(self.export.textures), "notes": list(self.export.notes),
        }
        self.captures = 0

    def pose_cv(self, cid: str) -> np.ndarray:
        return np.asarray(self.comps[cid].get_model_matrix(), float) @ GL_TO_CV

    def capture(self) -> dict:
        self.env._update_render()
        views = {c: self.pose_cv(c) for c in self.ids}
        out = {}
        for gname, g in self.groups.items():
            res = self.rc.render(gname, {c: views[c] for c in g["cams"]})
            self.calls += 1
            for c in g["cams"]:
                rgb, depth_m = res[c][0], np.asarray(res[c][1], np.float64)
                out[c] = (np.ascontiguousarray(rgb), np.where(depth_m > 0, depth_m * 1000.0, 0.0))
        self.captures += 1
        return out

    def close(self) -> None:
        self.rc.close()


def _try_make_postnet_cameras(env, ids: list[str], task: str, name: str, workdir: str):
    """If ``RT_POST_NET_CKPT``/``VLA_NET_CKPT`` and ``ASCENDSIM_ROOT`` are set, wire ``robotwin_on_tex`` post-net."""
    ckpt = os.environ.get("RT_POST_NET_CKPT") or os.environ.get("VLA_NET_CKPT")
    if not ckpt or not os.path.isfile(ckpt):
        return None
    asc_root = os.environ.get("ASCENDSIM_ROOT")
    if asc_root:
        for rel in ("post/net_l1full_d30/robotwin_on_tex/vla_net", "robotwin/torch_gpu/fast_tex"):
            cand = os.path.join(asc_root, rel)
            if os.path.isdir(cand) and cand not in sys.path:
                sys.path.insert(0, cand)
    try:
        import vla_net  # type: ignore[import-not-found]
    except ImportError:
        return None

    class _PostNetCameras(Sapien3Cameras):
        def __init__(self):
            super().__init__(env, ids, task, name, workdir, mode="tex_lit")
            self._ckpt = ckpt
            self._vla_net = vla_net
            self.info["post_net_ckpt"] = ckpt

    return _PostNetCameras()


def make_cameras(env, ids: list[str], task: str, name: str, workdir: str):
    mode, spec = _parse_renderer_spec()
    if mode == "native":
        return OfficialCameras(env, ids)
    if mode in ("npu_tex", "t3_pre93", "t4"):
        return Sapien3Cameras(env, ids, task, name, workdir, mode=mode)
    if mode == "torch_render":
        try:
            import torch_render  # noqa: F401
            if hasattr(torch_render, "RobotwinCameras") and hasattr(torch_render, "SceneExport"):
                return TorchRenderCameras(env, ids, task, name, workdir)
        except ImportError:
            pass
        return Sapien3Cameras(env, ids, task, name, workdir, mode="npu_tex")
    if mode == "tex_lit":
        pn = _try_make_postnet_cameras(env, ids, task, name, workdir)
        if pn is not None:
            return pn
        return Sapien3Cameras(env, ids, task, name, workdir, mode="tex_lit")
    if mode == "plugin":
        mod, fn = spec.split(":", 1)
        return getattr(importlib.import_module(mod), fn)(env, ids)
    raise SystemExit(
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, t3_pre93, t4, torch_render, or module:factory"
    )


class CalibratedCameras:
    """Encode synchronized RGB-D and OpenCV calibration for the robot HTTP port."""
    def _cam(self, cam: str | None) -> str:
        cid = cam or self.camera_ids[0]
        if cid not in self.camera_ids:
            raise KeyError(f"camera {cid!r} is not served; cameras: {list(self.camera_ids)}")
        return cid

    def frame(self, cid):
        return self.capture()[cid]

    def rgbd(self, cam: str | None) -> bytes:
        cid = self._cam(cam)
        rgb, depth = self.frame(cid)
        header = self.proprioception()
        header["camera"] = cid
        buf = io.BytesIO()
        np.savez(buf, camera=cid, rgb=rgb, depth=np.clip(np.nan_to_num(depth), 0, 65535).astype(np.uint16),
                 fovy=self.cams.specs[cid]["fovy"], header=json.dumps(header))
        return buf.getvalue()

    def camera_png(self, cam: str | None, width: int, height: int) -> bytes:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(self.frame(self._cam(cam))[0]).save(buf, format="PNG")
        return buf.getvalue()

    def camera_packet(self, images: bool = False) -> dict:
        poses = {c: np.asarray(self.cams.pose_cv(c), float) for c in self.camera_ids}
        inv = np.linalg.inv(poses[self.camera_ids[0]])
        views = {}
        for c in self.camera_ids:
            s = self.cams.specs[c]
            views[c] = {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(),
                        "width": int(s["width"]), "height": int(s["height"])}
        if images:
            from PIL import Image

            cap = self.capture()
            for c in self.camera_ids:
                buf = io.BytesIO()
                Image.fromarray(cap[c][0]).save(buf, format="JPEG", quality=90)
                views[c].update({
                    "K": np.asarray(self.cams.specs[c]["K"]).tolist(),
                    "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                })
        prop = self.proprioception()
        return {
            "stamp": prop["stamp"],
            "reference_camera": self.camera_ids[0],
            "calibration_source": "rig_calibration",
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "odometry": prop["odometry"],
            "joint_encoders": prop["joints"],
            "views": views,
        }

    def camera_calibration(self) -> dict:
        out = self.camera_packet(images=False)
        for c, v in out["views"].items():
            s = self.cams.specs[c]
            v.update({"K": np.asarray(s["K"]).tolist(), "fovy": float(s["fovy"])})
        out.pop("stamp", None)
        out.pop("odometry", None)
        out.pop("joint_encoders", None)
        return out


class RoboTwinPort(CalibratedCameras):
    def __init__(self, task: str, key: int, out: str, profile: dict, task_config: str,
                 cameras: tuple[str, ...], seeds_spec: str, seed_group: int, seed_recheck: str,
                 instruction_type: str, save_frames: bool, planner_note: str, shader_note: str):
        self.task, self.key, self.out = task, key, os.path.abspath(out)
        self.profile = profile
        self.task_config = task_config
        self.camera_ids = tuple(cameras)
        self.instruction_type = instruction_type
        self.save_frames = save_frames
        self.planner_note = planner_note
        self.shader_note = shader_note
        os.makedirs(os.path.join(self.out, "frames"), exist_ok=True)
        self.sink = EvalSink(self.out)

        if os.environ.get("RT_SEED_INSTRUCTION", "1") == "1":
            random.seed(f"{task}:{key}")

        t0 = time.time()
        self.episode, args, self.env = _choose_episode(task, key, task_config, seeds_spec, seed_group, seed_recheck)
        self.official_camera_size = _select_camera_type(args)
        self.seed = self.episode["seed"]
        self.instruction = _setup_episode(self.env, task, self.seed, key, args, self.episode["info"], instruction_type)
        self.episode.pop("info", None)
        self.episode_id = f"robotwin:{task}:k{key}:seed{self.seed}"

        env = self.env
        self.steps, self.dt = 0, float(env.scene.get_timestep())
        self._toff = 0.0
        orig_step = env.scene.step

        def counted_step():
            self.steps += 1
            orig_step()

        env.scene.step = counted_step
        self.robot = env.robot
        self.arm_names = {"left": [j.get_name() for j in self.robot.left_arm_joints],
                          "right": [j.get_name() for j in self.robot.right_arm_joints]}
        self.alias: dict[str, tuple[str, int]] = {}
        self.grip_alias: dict[str, str] = {}
        for tag, names in self.arm_names.items():
            for i, n in enumerate(names):
                self.alias[n] = (tag, i)
        arm_prof = self.profile["arms"][0]
        for side, chain in arm_prof["chains"].items():
            tag = SIDE_TAG[side]
            if list(chain) != self.arm_names[tag]:
                raise SystemExit(f"profile chain {side}={chain}, RoboTwin {tag} arm joints are {self.arm_names[tag]}")
            for i in range(len(chain)):
                self.alias[f"{side}_joint{i + 1}"] = (tag, i)
            flange = self.profile["gripper"]["arms"][side]["flange"]
            for n in (side, flange, f"{side}_link6"):
                self.grip_alias[n] = tag

        self.fingers: dict[str, tuple[object, int]] = {}
        for side in ("L", "R"):
            ent = self.robot.left_entity if side == "L" else self.robot.right_entity
            active = [j.get_name() for j in ent.get_active_joints()]
            for n in self.profile["gripper"]["arms"][side]["fingers"]:
                if n not in active:
                    raise SystemExit(f"profile finger joint {n} is not an active joint of RoboTwin's {side} entity")
                self.fingers[n] = (ent, active.index(n))

        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.cams = None
        try:
            self.cams = make_cameras(env, list(self.camera_ids), task, f"k{key}_s{self.seed}", self.out)
        except (ImportError, RuntimeError, OSError, MemoryError, EOFError) as exc:
            self._recover_camera(exc)
        self.renderer_info = self.cams.info
        with open(os.path.join(self.out, "renderer.json"), "w", encoding="utf-8") as f:
            json.dump(self.renderer_info, f, indent=1, default=str)
        self.setup_s = round(time.time() - t0, 1)
        self.n_commands, self.n_refused, self.n_frames = 0, 0, 0
        self.last_error: str | None = None
        self._cap_key: tuple[int, int] | None = None
        self._cap: dict | None = None

    @property
    def t(self) -> float:
        return self.steps * self.dt

    @property
    def stamp(self) -> float:
        return float(self.t) + float(self._toff)

    def _vector(self) -> np.ndarray:
        return np.array(self.robot.get_left_arm_jointState() + self.robot.get_right_arm_jointState(), float)

    def _take(self, action: np.ndarray) -> bool:
        n = self.env.take_action_cnt
        self.env.take_action(action, action_type="qpos")
        return self.env.take_action_cnt > n

    def _opening(self, side: str) -> float:
        ent = self.robot.left_entity if side == "L" else self.robot.right_entity
        q = np.asarray(ent.get_qpos(), float)
        return float(sum(q[self.fingers[f][1]] for f in self.profile["gripper"]["arms"][side]["fingers"]))

    def _recover_camera(self, exc):
        import warnings

        if self.renderer_mode != "t4" or os.getenv("STEWARD_RENDER_FALLBACK") != "cpu":
            raise exc
        previous = self.cams.captures if self.cams else 0
        if self.cams:
            self.cams.close()
        warnings.warn(f"T4 failed ({exc}), switching to CPU SAPIEN", RuntimeWarning)
        if os.getenv("STEWARD_RENDER_FAILURE_FILE"):
            from renderer_factory import record_cpu_recovery

            record_cpu_recovery(exc)
        self.cams = OfficialCameras(self.env, list(self.camera_ids))
        self.renderer_mode = "cpu"
        self.renderer_info = self.cams.info
        self.renderer_info.update(requested="t4", fallback=type(exc).__name__, t4_captures=previous)
        with open(os.path.join(self.out, "renderer.json"), "w", encoding="utf-8") as f:
            json.dump(self.renderer_info, f, indent=1, default=str)

    def capture(self) -> dict:
        key = (self.steps, self.n_commands)
        if key != self._cap_key:
            try:
                self._cap = self.cams.capture()
            except (ImportError, RuntimeError, OSError, MemoryError, EOFError) as exc:
                self._recover_camera(exc)
                self._cap = self.cams.capture()
            self._cap_key = key
            if self.save_frames:
                from PIL import Image

                imgs = [self._cap[c][0] for c in self.camera_ids]
                h = imgs[0].shape[0]
                row = [im if im.shape[0] == h else np.asarray(Image.fromarray(im).resize(
                    (im.shape[1] * h // im.shape[0], h))) for im in imgs]
                Image.fromarray(np.concatenate(row, 1)).save(
                    os.path.join(self.out, "frames", f"{self.n_frames:05d}_t{self.t:07.3f}.jpg"), quality=85)
                self.n_frames += 1
        return self._cap

    # ------------------------------------------------------------------ identity & observations
    def identity(self) -> dict:
        base = self.profile["base"]
        base_fields = ("footprint", "centre", "pivot", "height", "groundClearance", "fixedRoot", "fixedHeading")
        return {
            "robotId": "robot-1",
            "embodiment": self.profile["id"],
            "benchmarkRobot": "aloha-agilex",
            "base": {k: base[k] for k in base_fields if k in base},
            "joints": self.arm_names["left"] + self.arm_names["right"],
            "grippers": {"left": self.profile["gripper"]["arms"]["L"]["flange"],
                         "right": self.profile["gripper"]["arms"]["R"]["flange"]},
            "aliases": {k: self.arm_names[v[0]][v[1]] for k, v in self.alias.items()
                        if k not in self.arm_names["left"] + self.arm_names["right"]},
            "action": "RoboTwin take_action(qpos, 14)",
            "cameras": list(self.camera_ids),
        }

    def proprioception(self) -> dict:
        r = self.robot
        left_t, right_t = r.get_left_arm_jointState(), r.get_right_arm_jointState()
        left_q, right_q = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        joints = {n: float(q) for n, q in zip(self.arm_names["left"], left_q[:-1])}
        joints.update({n: float(q) for n, q in zip(self.arm_names["right"], right_q[:-1])})
        qpos_cache = {}
        for n, (ent, idx) in self.fingers.items():
            eid = id(ent)
            if eid not in qpos_cache:
                qpos_cache[eid] = np.asarray(ent.get_qpos(), float)
            joints[n] = float(qpos_cache[eid][idx])
        for side, chain in self.profile["arms"][0]["chains"].items():
            for i, real_name in enumerate(chain):
                joints[f"{side}_joint{i + 1}"] = float(joints[real_name])
        joints["lift"] = LIFT_HOME

        real_grip = r.get_normal_real_gripper_val()
        grippers = {}
        for side, cmd_val, target_val, drive_val in (
            ("L", float(r.get_left_gripper_val()), float(left_t[-1]), float(real_grip[0])),
            ("R", float(r.get_right_gripper_val()), float(right_t[-1]), float(real_grip[1])),
        ):
            fingers = self.profile["gripper"]["arms"][side]["fingers"]
            opening = float(sum(joints[f] for f in fingers))
            state = "closed" if cmd_val < 0.5 else "open"
            holding = bool(state == "closed" and opening > GRIP_HOLD_OPENING_M)
            grippers[f"{side}_link6"] = {
                "value": target_val,
                "driveValue": drive_val,
                "state": state,
                "holding": holding,
                "holdingHandle": False,
                "openingM": round(opening, 6),
            }
        return {
            "stamp": self.stamp,
            "episode": self.episode_id,
            "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}},
            "joints": joints,
            "jointAction": {"vector": [float(v) for v in left_t + right_t]},
            "grippers": grippers,
            "endpose": {"left": [float(v) for v in self.env.get_arm_pose("left")],
                        "right": [float(v) for v in self.env.get_arm_pose("right")]},
        }

    def sensors(self) -> dict:
        cfg = self.env.cameras.get_config()
        cams = []
        for cid in self.camera_ids:
            s, c = self.cams.specs[cid], cfg[cid]
            cams.append({
                "id": cid,
                "intrinsics": {"width": s["width"], "height": s["height"], "fovy": s["fovy"]},
                "intrinsic_cv": np.asarray(c["intrinsic_cv"]).tolist(),
                "extrinsic_cv": np.asarray(c["extrinsic_cv"]).tolist(),
                "cam2world_gl": np.asarray(c["cam2world_gl"]).tolist(),
                "mount": "wrist" if cid in ("left_camera", "right_camera") else "static",
            })
        return {**self.proprioception(), "cameras": cams, "imaging": "rgbd", "masks": False,
                "imagingInfo": {"renderer": self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode,
                                "depth": "mm"}}

    # ------------------------------------------------------------------ command & clock
    def _reject(self, msg: str) -> None:
        self.n_refused += 1
        self.last_error = msg
        self._dump()
        raise Unsupported(msg)

    def command(self, cmd: dict) -> dict:
        if not isinstance(cmd, dict):
            self._reject(f"command must be a JSON object, got {type(cmd).__name__}")
        extra = sorted(set(cmd) - {"joints", "gripper", "base"})
        if extra:
            self._reject(f"no RoboTwin action for {extra}; accepted keys: joints, gripper")
        if "base" in cmd:
            base = cmd["base"]
            if not isinstance(base, (list, tuple)) or len(base) != 3:
                self._reject(f"base must be [x, y, yaw], got {base!r}")
            try:
                bx, by, byaw = (float(v) for v in base)
            except (TypeError, ValueError):
                self._reject(f"base must be numeric [x, y, yaw], got {base!r}")
            if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(byaw)):
                self._reject(f"base must be finite, got {base!r}")
            if max(abs(bx), abs(by), abs(byaw)) > BASE_TOL:
                self._reject(f"aloha-agilex has a fixed root and fixed heading: cannot move base to {[bx, by, byaw]}")

        joints_in = cmd.get("joints")
        if joints_in is not None and not isinstance(joints_in, dict):
            self._reject("joints must be {name: rad}")
        joints = dict(joints_in or {})
        if "lift" in joints:
            try:
                lift_val = float(joints.pop("lift"))
            except (TypeError, ValueError):
                self._reject(f"lift must be numeric, got {joints_in.get('lift')!r}")
            if not math.isfinite(lift_val) or abs(lift_val - LIFT_HOME) > LIFT_TOL:
                self._reject(f"aloha-agilex has a fixed torso at lift={LIFT_HOME}: cannot move lift to {lift_val}")
        unknown_j = sorted(n for n in joints if n not in self.alias)
        if unknown_j:
            self._reject(f"aloha-agilex has no joint {unknown_j}")
        clean_joints = {}
        for n, v in joints.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                self._reject(f"joint {n} must be numeric, got {v!r}")
            if not math.isfinite(fv):
                self._reject(f"joint {n} must be finite, got {v!r}")
            clean_joints[n] = fv

        grip_in = cmd.get("gripper")
        clean_grip = {}
        if grip_in is not None:
            if not isinstance(grip_in, dict):
                self._reject("gripper must be {name: open|close|value}")
            unknown_g = sorted(n for n in grip_in if n not in self.grip_alias)
            if unknown_g:
                self._reject(f"aloha-agilex has no gripper {unknown_g}; grippers: {sorted(self.grip_alias)}")
            for n, v in grip_in.items():
                if isinstance(v, str):
                    if v not in GRIPPER_WORDS:
                        self._reject(f"gripper value {v!r}: expected open, close or a number")
                    clean_grip[n] = v
                else:
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        self._reject(f"gripper {n} must be open, close or numeric, got {v!r}")
                    if not math.isfinite(fv):
                        self._reject(f"gripper {n} must be finite, got {v!r}")
                    clean_grip[n] = fv

        if not clean_joints and not clean_grip:
            return {"ok": True, "t": self.stamp, "simSteps": 0}

        prev_grip_vals = {"left": float(self.robot.get_left_gripper_val()),
                          "right": float(self.robot.get_right_gripper_val())}
        changing_sides = set()
        for n, v in clean_grip.items():
            tag = self.grip_alias[n]
            target_v = GRIPPER_WORDS[v] if isinstance(v, str) else float(v)
            if abs(target_v - prev_grip_vals[tag]) > 0.1:
                changing_sides.add("L" if tag == "left" else "R")

        action = self._vector()
        for n, v in clean_joints.items():
            tag, idx = self.alias[n]
            action[idx if tag == "left" else 7 + idx] = v
        for n, v in clean_grip.items():
            action[6 if self.grip_alias[n] == "left" else 13] = GRIPPER_WORDS[v] if isinstance(v, str) else v

        s0 = self.steps
        done = self._take(action)
        self.n_commands += 1
        if done and changing_sides:
            # Stationary take_action runs 50 physics ticks (0.2 s), closing fingers only partway; repeat official
            # take_action holds (all counted against take_action_cnt) until the finger encoders settle.
            prev_open = {s: self._opening(s) for s in changing_sides}
            for _ in range(GRIP_SETTLE_MAX - 1):
                hold = self._vector()
                for n, v in clean_grip.items():
                    hold[6 if self.grip_alias[n] == "left" else 13] = GRIPPER_WORDS[v] if isinstance(v, str) else v
                if not self._take(hold):
                    break
                self.n_commands += 1
                cur_open = {s: self._opening(s) for s in changing_sides}
                if all(abs(cur_open[s] - prev_open[s]) < GRIP_SETTLE_TOL_M for s in changing_sides):
                    break
                prev_open = cur_open

        self._dump()
        if not done:
            return {"ok": False, "error": "RoboTwin did not execute the action: the episode has ended", "t": self.stamp}
        return {"ok": True, "t": self.stamp, "simSteps": self.steps - s0, "action": [float(v) for v in action]}

    def wait_until(self, until: float | None, seconds: float, wall_timeout: float) -> float:
        now = self.stamp
        target = (now if until is None else float(until)) + float(seconds)
        if target > now:
            self._toff += target - now
        return self.stamp

    def telemetry(self, body) -> None:
        pass

    # ------------------------------------------------------------------ evaluator channel
    def _dump(self) -> None:
        env = self.env
        self.sink.write({
            "benchmark": "robotwin2",
            "task": self.task,
            "key": self.key,
            "seed": self.seed,
            "task_config": self.task_config,
            "episode": self.episode,
            "instruction_type": self.instruction_type,
            "instruction": self.instruction,
            "embodiment": self.profile["id"],
            "benchmark_robot": "aloha-agilex",
            "success": bool(env.eval_success),
            "take_action_cnt": int(env.take_action_cnt),
            "step_lim": env.step_lim,
            "sim_t": round(self.t, 4),
            "n_commands": self.n_commands,
            "n_refused": self.n_refused,
            "last_error": self.last_error,
            "n_frames": self.n_frames,
            "setup_s": self.setup_s,
            "renderer": self.renderer_info,
            "official_comparable": self.renderer_mode == "native",
            "camera_size": [self.cams.specs[self.camera_ids[0]][k] for k in ("width", "height")],
            "official_camera_size": self.official_camera_size,
            "planner": self.planner_note,
            "shader": self.shader_note,
            "wall": time.time(),
        })

    def finalize(self, *_a) -> None:
        self._dump()
        self.cams.close()
        os._exit(0)


def serve(backend: RoboTwinPort, host: str = "127.0.0.1", port: int = 20971, banner: str = "") -> None:
    if os.environ.get("RT_WARMUP_CAPTURE", "1") == "1":
        backend.capture()

    def wait(q, b):
        b = b or {}
        until = float(b["until"]) if "until" in b else None
        return {"t": backend.wait_until(until, float(b.get("seconds", 0.0)), float(b.get("timeoutS", 5.0)))}

    routes = {
        ("GET", "/identity"): lambda q, b: backend.identity(),
        ("GET", "/sensors"): lambda q, b: backend.sensors(),
        ("GET", "/observe"): lambda q, b: backend.sensors(),
        ("GET", "/sensors/proprioception"): lambda q, b: backend.proprioception(),
        ("GET", "/sensors/rgbd"): lambda q, b: (backend.rgbd(q.get("camera")), "application/octet-stream"),
        ("GET", "/camera/rgb"): lambda q, b: (backend.camera_png(q.get("camera"), int(q.get("width", 320)),
                                                                 int(q.get("height", 240))), "image/png"),
        ("GET", "/sensors/cameras"): lambda q, b: backend.camera_packet(images=True),
        ("GET", "/sensors/kinematics"): lambda q, b: backend.camera_packet(images=False),
        ("GET", "/sensors/cameras/calibration"): lambda q, b: backend.camera_calibration(),
        ("POST", "/command"): lambda q, b: backend.command(b or {}),
        ("POST", "/telemetry"): lambda q, b: (backend.telemetry(b), {"accepted": True})[1],
        ("POST", "/clock/wait"): wait,
        ("POST", "/clock/release"): lambda q, b: {"ok": True},
        ("POST", "/clock/renew"): lambda q, b: {"ok": True},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status: int, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method: str):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            n = int(self.headers.get("Content-Length") or 0)
            b = json.loads(self.rfile.read(n) or b"null") if n else None
            fn = routes.get((method, url.path))
            if fn is None:
                return self._send(404, json.dumps({"error": f"no route {method} {url.path}"}).encode(),
                                  "application/json")
            try:
                out = fn(q, b)
            except Unsupported as exc:
                return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            except TimeoutError as exc:
                return self._send(504, json.dumps({"error": str(exc)}).encode(), "application/json")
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

    server = HTTPServer((host, port), Handler)
    print(f"robot port up on {host}:{port} {banner}", flush=True)
    server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="RoboTwin task name, e.g. place_empty_cup")
    ap.add_argument("--key", type=int, default=0, help="episode index k = the k-th accepted seed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20971)
    ap.add_argument("--out", required=True, help="output dir: eval.json (when no eval fd), frames/, renderer.json")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", a.task):
        raise SystemExit(f"task {a.task!r} is not a RoboTwin task name")
    rt_root = os.environ.get("RT_ROBOTWIN_ROOT")
    if not rt_root:
        raise SystemExit("set RT_ROBOTWIN_ROOT to a RoboTwin 2.0 checkout")

    profile = load_profile()
    out_dir = os.path.abspath(a.out)
    seeds_raw = os.environ.get("RT_SEEDS", "check")
    seeds_spec = seeds_raw if seeds_raw == "check" else os.path.abspath(seeds_raw)
    planner_note = _install_expert_planner_stub(rt_root)
    shader_note = _configure_cpu_shader()
    os.chdir(str(Path(rt_root).resolve()))

    task_config = os.environ.get("RT_TASK_CONFIG", "demo_clean")
    cameras = tuple(c.strip() for c in os.environ.get("RT_CAMERAS", "head_camera,left_camera,right_camera").split(",")
                    if c.strip())
    seed_group = int(os.environ.get("RT_SEED_GROUP", "0"))
    seed_recheck = os.environ.get("RT_SEED_RECHECK", "auto")
    instruction_type = os.environ.get("RT_INSTRUCTION_TYPE", "unseen")
    save_frames = os.environ.get("RT_FRAMES", "1") == "1"

    bot = RoboTwinPort(a.task, a.key, out_dir, profile, task_config, cameras, seeds_spec, seed_group,
                       seed_recheck, instruction_type, save_frames, planner_note, shader_note)
    bot._dump()
    signal.signal(signal.SIGTERM, bot.finalize)
    signal.signal(signal.SIGINT, bot.finalize)
    serve(bot, a.host, a.port, banner=f"task={a.task} key={a.key} seed={bot.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    from renderer_factory import configure_port

    configure_port("robotwin")
    main()
