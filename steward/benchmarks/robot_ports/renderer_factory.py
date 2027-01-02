"""Shared renderer selection and loading for benchmark robot ports.

Port scripts resolve auto before importing the simulator. The factory accepts these resolved modes:
  - ``native``: the benchmark environment's built-in renderer (official-comparable).
  - ``npu_tex`` (alias ``t2``): textured clay NPU renderer (``steward_npu.renderer_tex.TexNpuRenderer``),
    in-process when MuJoCo >= 3 and importable (unless ``STEWARD_RENDER_SIDECAR=1`` or ``LB_SIDE_PY`` is set),
    otherwise isolated via ``render_sidecar.py --mode npu_tex``.
  - ``tex_lit`` (aliases ``t3``, ``torch_lit``): PyTorch lit rasterizer (lighting, textures, shadows,
    reflections, transparency, and metric depth) via ``render_sidecar.py --mode tex_lit``.
  - ``t4``: fused MuJoCo Gouraud or GGX, and Ascend C PBR for RoboTwin and ManiSkill3. Other ports reject this mode.
  - ``torch_render``: backward-compatible sidecar alias (``render_sidecar.py --mode torch_render``).
  - ``module.path:factory_fn``: external pluggable renderer factory returning either an object with
    ``.render(cam, width, height) -> (rgb_u8, depth_f64)`` or a ``mujoco.Renderer``-compatible object/class.
"""
from __future__ import annotations

import atexit
import copy
from functools import partial
import importlib
import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import warnings
from typing import Any

import numpy as np

SUPPORTED_RENDERERS = "native, npu_tex (t2), tex_lit (t3, torch_lit), t4, torch_render, or module.path:factory_fn"

_ALIASES = {
    "native": ("native", "native"),
    "t4": ("t4", "t4"),
    "npu_tex": ("npu_tex", "npu_tex"),
    "t2": ("npu_tex", "npu_tex"),
    "tex_lit": ("tex_lit", "tex_lit"),
    "t3": ("tex_lit", "tex_lit"),
    "torch_lit": ("tex_lit", "tex_lit"),
    "torch_render": ("torch_render", "torch_render"),
}


def camera_size(variable: str, default: str = "640x480") -> tuple[int, int] | None:
    """``(width, height)`` asked for by the environment variable ``variable``: ``N`` for N x N, ``WxH``, or ``0`` for
    the benchmark's own size (returned as None). Unset means ``default``, the RGB mode of the DaBai DC1 cameras on
    Steward's Cobot robot. The vertical field of view stays the camera's own, so a wider image also sees wider."""
    value = os.environ.get(variable, "").strip().lower() or default
    if value == "0":
        return None
    try:
        sizes = [int(p) for p in value.split("x")]
    except ValueError:
        sizes = []
    if len(sizes) not in (1, 2) or min(sizes, default=0) <= 0:
        raise SystemExit(f"{variable}={value!r}: expected N, WxH or 0, e.g. 128 or 640x480")
    return sizes[0], sizes[-1]


def record_cpu_recovery(exc: Exception) -> None:
    """Keep a late CPU switch visible even when the simulator exits before its next score dump."""
    marker = os.getenv("STEWARD_RENDER_FAILURE_FILE")
    if marker:
        with open(marker, "w", encoding="utf-8") as out:
            out.write(type(exc).__name__ + "\n")


def configure_port(group: str) -> None:
    """Resolve a directly launched port once, before importing a simulator or GL."""
    if os.getenv("STEWARD_RENDER_REQUESTED"):
        return  # A launcher already selected the backend and configured recovery.
    import runpy
    from pathlib import Path

    requested = os.getenv("STEWARD_BENCH_RENDERER") or "auto"
    root = Path(__file__).resolve().parents[2]
    policy = root / "src/steward/render_policy.py"
    if policy.is_file():
        configure = runpy.run_path(str(policy))["configure"]
    else:
        # A standalone adapter bundle may have neither the checkout nor the Python SDK.
        try:
            from steward.render_policy import configure
        except ModuleNotFoundError as exc:
            if exc.name not in ("steward", "steward.render_policy"):
                raise
            if requested == "auto":
                warnings.warn("No Steward render policy installed, using native rendering", RuntimeWarning)
                os.environ["STEWARD_BENCH_RENDERER"] = "native"
            return
    configure(group, requested, os.environ, root.parent)


def parse_renderer(value: str | None = None) -> tuple[str, str]:
    """Parse ``STEWARD_BENCH_RENDERER`` into ``(kind, canonical_spec)``."""
    raw = os.environ.get("STEWARD_BENCH_RENDERER", "native") if value is None else value
    spec = (raw or "").strip()
    if not spec:
        return ("native", "native")
    low = spec.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if ":" in spec:
        mod_path, attr = spec.split(":", 1)
        if mod_path.strip() and attr.strip():
            return ("plugin", spec)
        raise ValueError(f"invalid plugin renderer spec {spec!r}; expected 'module.path:factory_fn'")
    raise ValueError(f"unsupported STEWARD_BENCH_RENDERER {spec!r}; expected one of: {SUPPORTED_RENDERERS}")


def renderer_choice(value: str | None = None) -> str:
    """Return the normalized renderer name or plugin spec."""
    return parse_renderer(value)[1]


def is_native(value: str | None = None) -> bool:
    """Return True when the active renderer is ``native``."""
    return parse_renderer(value)[0] == "native"


def render_step_camera(port, cam: str):
    """Reuse raw T4 pixels between steps in single-threaded LIBERO and RoboCasa ports."""
    renderer = port.renderer
    w, h = port.cameras[cam]
    if not isinstance(renderer, (SidecarCameras, InProcessMjCameras, RecoveringCameras)) or renderer.info["mode"] != "t4":
        return renderer.render(cam, w, h)

    # RoboCasa can move during idle steps that don't count toward the episode horizon.
    step = port.sim_steps if hasattr(port, "sim_steps") else port.steps
    factor = os.environ.get("STEWARD_T4_RGB_SSAA", "1")
    if factor not in ("1", "2"):
        raise ValueError("STEWARD_T4_RGB_SSAA must be 1 or 2")
    key = (step, float(port.d.time), w, h, factor)
    frames = getattr(renderer, "_step_frames", None)
    if frames is None:
        frames = renderer._step_frames = {}
    if cam not in frames or frames[cam][0] != key:
        rgb, depth = renderer.render(cam, w, h)
        if factor == "2":
            # Keep the center ray's metric depth. Mixing foreground and background invents surfaces.
            depth = depth.copy()
            if renderer.info["mode"] != "t4":
                return rgb, depth
            high, _ = renderer.render(cam, 2 * w, 2 * h)
            if renderer.info["mode"] != "t4":
                return renderer.render(cam, w, h)
            total = high.reshape(h, 2, w, 2, 3).sum(axis=(1, 3), dtype=np.uint16)
            rgb = ((total + 2) // 4).astype(np.uint8)
        renderer.info["rgb_ssaa"] = int(factor)
        frames[cam] = key, rgb.copy(), depth.copy()
        return rgb, depth
    renderer.info["cache_hits"] = renderer.info.get("cache_hits", 0) + 1
    _, rgb, depth = frames[cam]
    return rgb.copy(), depth.copy()


def _make_mj_option(hide_groups=(0,), hide_sites: bool = False):
    import mujoco

    option = mujoco.MjvOption()
    for g in hide_groups:
        option.geomgroup[int(g)] = 0
    if hide_sites:
        option.sitegroup[:] = 0
    return option


class DeferredCameras:
    """The env's own camera images, rendered when read instead of inside every ``env.step``.

    robosuite samples a camera observable on the first physics substep of each control step. Here that sample stores a
    copy of the simulation state, and ``read`` renders the stored state with robosuite's own camera sensor, so the
    pixels equal those of per-step rendering while steps nobody looks at cost physics only. The model is not copied:
    a colour the env changes after a step shows in that step's image. ``obs`` supplies the images of the step taken
    before the sensors were replaced; ``env`` is the robosuite environment."""

    def __init__(self, env, cameras, obs: dict):
        from robosuite.utils.observables import sensor

        self._sim, self._state = env.sim, None
        self._sensors = {c: env._observables[f"{c}_image"]._sensor for c in cameras}
        self._frames = {c: (obs[f"{c}_image"], obs[f"{c}_depth"]) for c in cameras}

        @sensor(modality="image")
        def store(_cache):
            self._state = copy.copy(self._sim.data._data)
            self._frames = {}
            return 0.0

        @sensor(modality="image")
        def skip(_cache):
            return 0.0

        for name in [f"{c}_{kind}" for c in cameras for kind in ("image", "depth")]:
            env._observables[name]._sensor = skip
        env._observables[f"{cameras[0]}_image"]._sensor = store

    def read(self, cam: str):
        """``(rgb, normalized depth)`` of ``cam`` as robosuite's ``<cam>_image`` / ``<cam>_depth`` observations."""
        if cam not in self._frames:
            context = self._sim._render_context_offscreen
            live, cache = context.data, {}
            context.data = SimpleNamespace(_data=self._state)
            try:
                rgb = np.array(self._sensors[cam](cache))
            finally:
                context.data = live
            self._frames[cam] = (rgb, np.array(cache[f"{cam}_depth"]))
        return self._frames[cam]


def camera_policy_enabled():
    """The wire protocol and fused shader are shared with T4."""
    return os.getenv("STEWARD_RENDER_PIPELINE") in ("t5", "t6")


def _camera_sampling(port):
    policy = getattr(type(port), "t4_camera_sampling", None)
    return policy(port) if policy else {}


def _record_capture(renderer, cam, width, height, worker):
    """Count distinct camera settings, retaining evidence across changes and cache hits."""
    info = renderer.info
    info["captures"] += 1
    if info["mode"] != "t4" or not isinstance(worker, dict) or worker.get("ascendc_batches", 0) < 1:
        return
    # The worker reply already passed _require_t4. Missing evidence leaves a gap in the total.
    profile = {k: worker[k] for k in (
        "operator", "status_checked", "shading", "coverage", "rgb_samples", "msaa4",
        "adaptive_room", "rgb_depth_sample",
    ) if k in worker}
    if isinstance(profile.get("rgb_depth_sample"), tuple):
        profile["rgb_depth_sample"] = list(profile["rgb_depth_sample"])
    sampling = _camera_sampling(renderer.port) if camera_policy_enabled() else {}
    profile.update(camera=str(cam), width=int(width), height=int(height), camera_samples=sampling.get(cam, 1))
    profiles = info.setdefault("camera_profiles", [])
    for row in profiles:
        if row == {**profile, "captures": row["captures"]}:
            row["captures"] += 1
            break
    else:
        profiles.append(dict(profile, captures=1))


class InProcessMjCameras:
    """In-process wrapper around a ``mujoco.Renderer``-compatible class (such as ``TexNpuRenderer``)."""

    def __init__(self, port, renderer_cls, *, hide_groups=(0,), hide_sites: bool = False):
        self.port = port
        self.renderer_cls = renderer_cls
        self.info = dict(mode=renderer_choice(), captures=0)
        if self.info["mode"] == "t4":
            self.info["pipeline"] = os.getenv("STEWARD_RENDER_PIPELINE", "t4") if camera_policy_enabled() else "t4"
        self.renderers: dict[tuple[int, int], Any] = {}
        self.option = _make_mj_option(hide_groups=hide_groups, hide_sites=hide_sites)

    def render(self, cam, width: int, height: int):
        key = (int(width), int(height))
        r = self.renderers.get(key)
        if r is None:
            r = self.renderer_cls(self.port.m, height=key[1], width=key[0])
            if self.info["mode"] == "t4" and camera_policy_enabled():
                if hasattr(type(self.port), "t4_shadow_limit"):
                    r.shadow_limit = self.port.t4_shadow_limit
                sampling = _camera_sampling(self.port)
                if sampling:
                    r.camera_sampling = sampling
            configure = getattr(type(self.port), "configure_t4_camera", None)
            if self.info["mode"] == "t4" and camera_policy_enabled() and configure is not None:
                try:
                    configure(self.port, r)
                except Exception:
                    r.close()
                    raise
            self.renderers[key] = r
        if self.info["mode"] == "t4" and hasattr(self.port, "camera_pose"):
            r.update_from_pose(self.port.d, self.port.camera_pose(cam), scene_option=self.option)
        else:
            r.update_scene(self.port.d, camera=cam, scene_option=self.option)
        r.disable_depth_rendering()
        rgb = r.render()
        r.enable_depth_rendering()
        metres = r.render()
        if self.info["mode"] == "t4" and camera_policy_enabled():
            adapt = getattr(self.port, "adapt_t4_depth", None)
            if adapt is not None:
                metres = adapt(r, metres)
        timing = getattr(r, "last_timing", None)
        _record_capture(self, cam, width, height, timing.get("worker") if isinstance(timing, dict) else None)
        r.disable_depth_rendering()
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)

    def close(self) -> None:
        for r in self.renderers.values():
            if hasattr(r, "close"):
                try:
                    r.close()
                except Exception:  # noqa: BLE001
                    pass
        self.renderers.clear()


class _MjRendererInstanceAdapter:
    """Adapter for a plugin factory that returns a single ``mujoco.Renderer``-compatible instance."""

    def __init__(self, port, renderer_obj, *, hide_groups=(0,), hide_sites: bool = False):
        self.port = port
        self.renderer = renderer_obj
        self.option = _make_mj_option(hide_groups=hide_groups, hide_sites=hide_sites)

    def render(self, cam, width: int, height: int):
        r = self.renderer
        r.update_scene(self.port.d, camera=cam, scene_option=self.option)
        if hasattr(r, "disable_depth_rendering"):
            r.disable_depth_rendering()
        rgb = r.render()
        if hasattr(r, "enable_depth_rendering"):
            r.enable_depth_rendering()
            metres = r.render()
            r.disable_depth_rendering()
        else:
            metres = np.zeros((int(height), int(width)), dtype=np.float64)
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)

    def close(self) -> None:
        if hasattr(self.renderer, "close"):
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001
                pass


def _extract_xml(port) -> str | None:
    sim = getattr(port, "sim", None)
    if sim is not None and hasattr(sim, "model") and hasattr(sim.model, "get_xml"):
        try:
            return sim.model.get_xml()
        except Exception:  # noqa: BLE001
            pass
    env = getattr(port, "env", None)
    env_sim = getattr(env, "sim", None) if env is not None else None
    if env_sim is not None and hasattr(env_sim, "model") and hasattr(env_sim.model, "get_xml"):
        try:
            return env_sim.model.get_xml()
        except Exception:  # noqa: BLE001
            pass
    import mujoco

    with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
        try:
            mujoco.mj_saveLastXML(f.name, port.m)
        except Exception:  # noqa: BLE001
            return None
        with open(f.name) as rf:
            return rf.read()


def _ensure_exporter_paths() -> None:
    lib_root = (os.environ.get("ASCENDSIM_COMMON_LIB") or os.environ.get("ASCENDSIM_LIB") or "").strip()
    if lib_root:
        if os.path.isdir(os.path.join(lib_root, "common", "lib")):
            lib_root = os.path.join(lib_root, "common", "lib")
        for rel in ("torch_render/core", "bench_full", "bench_probe", "raster_cpu", "raster_torch"):
            sub = os.path.join(lib_root, rel)
            if os.path.isdir(sub) and sub not in sys.path:
                sys.path.insert(0, sub)
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        for rel in (
            ("steward", "npu", "ascendsim", "common", "tex_lit"),
            ("npu", "ascendsim", "common", "tex_lit"),
        ):
            cand = os.path.join(cur, *rel)
            if os.path.isdir(cand):
                if cand not in sys.path:
                    sys.path.append(cand)
                return
        parent = os.path.dirname(cur)
        if parent == cur:
            return
        cur = parent


def _export_scene_pack(port, *, mode: str, hide_groups=(0,), hide_sites: bool = False):
    """Store a live model for the sidecar. T4 owns a persistent export cache, other modes use temporary packs."""
    vopt = _make_mj_option(hide_groups=hide_groups, hide_sites=hide_sites)
    if mode == "t4":
        source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "npu", "src"))
        if os.path.isdir(source) and source not in sys.path:
            sys.path.insert(0, source)
        from steward_npu.renderer_tex import scene_export
        from steward_npu.renderer_tex.mujoco_gl import shading_mode

        export = scene_export.export_model(port.m, vopt, deferred=True, gouraud=shading_mode() == "gouraud")
        near = float(port.m.vis.map.znear) * float(port.m.stat.extent)
        far = float(port.m.vis.map.zfar) * float(port.m.stat.extent)
        return str(export.directory.resolve()), export.ent_bodies, near, far

    _ensure_exporter_paths()
    import mjx_dump as MX
    import mujoco_export as TE

    mc = copy.deepcopy(port.m)
    MX.hide_invisible(mc, vopt)
    pack, _pinfo, aux = MX.build_pack(mc, vopt)
    tex, _ = TE.build_texpack(mc, vopt, pack)
    ent_bodies = np.asarray(aux["ent_bodies"], dtype=np.int64)

    td = tempfile.mkdtemp(prefix="steward_sidepack_")
    try:
        np.savez(os.path.join(td, "pack.npz"), **pack)
        np.save(os.path.join(td, "ent_bodies.npy"), ent_bodies)
        if mode == "tex_lit":
            import mujoco_glfixed as GLF
            import mujoco_glplane as GPL

            tex["lights"] = np.array(json.dumps(TE.export_lights(mc, port.d)))
            gp_np = GLF.export_glprims(mc, pack)
            pl_np = GPL.export_planes(mc, {"tri_geom": pack["tri_geom"]})
            TE.save_texpack(os.path.join(td, "texpack.npz"), tex)
            GLF.save_glprims(os.path.join(td, "glprims.npz"), gp_np)
            np.savez(os.path.join(td, "glplane.npz"), **pl_np)
        else:
            np.savez(os.path.join(td, "texpack.npz"), **tex)
    except Exception:
        shutil.rmtree(td, ignore_errors=True)
        raise

    near = float(pack["near"])
    far = float(port.m.vis.map.zfar) * float(port.m.stat.extent)
    return td, ent_bodies, near, far


def _model_cam_pose(port, cam) -> dict:
    import mujoco

    if isinstance(cam, (int, np.integer)):
        cid = int(cam)
    else:
        cid = mujoco.mj_name2id(port.m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
    if cid < 0 or cid >= port.m.ncam:
        raise KeyError(f"unknown camera {cam!r}")
    return {
        "pos": np.asarray(port.d.cam_xpos[cid], dtype=np.float64).reshape(3).tolist(),
        "mat": np.asarray(port.d.cam_xmat[cid], dtype=np.float64).reshape(3, 3).tolist(),
        "fovy": float(port.m.cam_fovy[cid]),
    }


class SidecarCameras:
    """Run ``render_sidecar.py`` in a dedicated Python subprocess (``$LB_SIDE_PY`` or ``sys.executable``).

    Sends the episode's compiled MJCF XML (or binary MJB / exported scene pack for MjSpec-compiled models) once and
    kinematic state per frame.
    """

    def __init__(self, port, *, mode: str = "torch_render", hide_groups=(0,), hide_sites: bool = False):
        side = os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_sidecar.py")
        env = dict(os.environ)
        if os.environ.get("LB_SIDE_PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["LB_SIDE_PYTHONPATH"]
        if os.environ.get("LB_SIDE_LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LB_SIDE_LD_LIBRARY_PATH"]
        if os.environ.get("NPU_DEVICE") and not env.get("ASCEND_RT_VISIBLE_DEVICES"):
            env["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]
        env["MUJOCO_GL"] = "disable"
        env.pop("PYOPENGL_PLATFORM", None)
        env.setdefault("LB_SIDE_HIDE_GROUPS", ",".join(str(int(g)) for g in hide_groups))
        env.setdefault("LB_SIDE_HIDE_SITES", "1" if hide_sites else "0")

        py = os.environ.get("LB_SIDE_PY") or sys.executable
        self.mode = mode
        self.port = port
        self._pack_tmpdir: str | None = None
        self._ent_bodies: np.ndarray | None = None
        t4_fd = env.get("STEWARD_T4_FD") if mode == "t4" else None
        self.proc = subprocess.Popen(
            # Only the T4 sidecar shares this episode's private channel.
            [py, "-u", side, "--mode", mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=() if t4_fd is None else (int(t4_fd),),
            env=env,
        )
        atexit.register(self.close)
        try:
            info = self._init_model(port, mode=mode, hide_groups=hide_groups, hide_sites=hide_sites)
        except BaseException:
            self.close()
            raise
        if info["nq"] != port.m.nq or info["nmocap"] != port.m.nmocap:
            self.close()
            raise SystemExit(
                f"render sidecar model differs: {info} vs nq={port.m.nq} nmocap={port.m.nmocap}"
            )
        self.info = dict(info, captures=0)
        if self.info["mode"] == "t4":
            self.info["pipeline"] = os.getenv("STEWARD_RENDER_PIPELINE", "t4") if camera_policy_enabled() else "t4"
        print("render sidecar:", json.dumps(info), flush=True)

    def _init_model(self, port, *, mode: str, hide_groups, hide_sites: bool) -> dict:
        xml = _extract_xml(port)
        if xml is not None:
            return self._call({"op": "init", "xml": xml})

        import mujoco

        mjb_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", suffix=".mjb", delete=False) as tf:
                mjb_path = tf.name
            mujoco.mj_saveModel(port.m, mjb_path, None)
            return self._call({"op": "init", "mjb_path": mjb_path})
        except RuntimeError:
            pass
        finally:
            if mjb_path and os.path.exists(mjb_path):
                try:
                    os.unlink(mjb_path)
                except OSError:
                    pass

        td, ent_bodies, near, far = _export_scene_pack(
            port, mode=mode, hide_groups=hide_groups, hide_sites=hide_sites
        )
        self._pack_tmpdir = None if mode == "t4" else td
        self._ent_bodies = ent_bodies
        return self._call({
            "op": "init",
            "pack_dir": td,
            "nq": int(port.m.nq),
            "nmocap": int(port.m.nmocap),
            "near": near,
            "far": far,
        })

    def _call(self, msg: dict) -> dict:
        if self.proc.poll() is not None:
            raise RuntimeError(f"render sidecar exited (rc={self.proc.poll()})")
        raw = pickle.dumps(msg, protocol=4)
        self.proc.stdin.write(struct.pack("<Q", len(raw)) + raw)
        self.proc.stdin.flush()
        head = self.proc.stdout.read(8)
        if len(head) < 8:
            raise RuntimeError(f"render sidecar exited (rc={self.proc.poll()})")
        reply = pickle.loads(self.proc.stdout.read(struct.unpack("<Q", head)[0]))
        if isinstance(reply, dict) and reply.get("error"):
            raise RuntimeError(f"render sidecar ({self.mode}) error: {reply['error']}")
        return reply

    def render(self, cam, width: int, height: int):
        d = self.port.d
        cam_pose = self.port.camera_pose(cam) if hasattr(self.port, "camera_pose") else None
        if self._ent_bodies is not None:
            eb = self._ent_bodies
            if cam_pose is None:
                cam_pose = _model_cam_pose(self.port, cam)
            req = {
                "op": "render",
                "ent_xpos": np.asarray(d.xpos[eb], dtype=np.float64).tolist(),
                "ent_xmat": np.asarray(d.xmat[eb], dtype=np.float64).tolist(),
                "ent_xquat": np.asarray(d.xquat[eb], dtype=np.float64).tolist(),
                "cam": cam,
                "cam_pose": cam_pose,
                "width": int(width),
                "height": int(height),
            }
        else:
            req = {
                "op": "render",
                "qpos": np.asarray(d.qpos, dtype=np.float64).tolist(),
                "mocap_pos": np.asarray(d.mocap_pos, dtype=np.float64).tolist() if self.port.m.nmocap else [],
                "mocap_quat": np.asarray(d.mocap_quat, dtype=np.float64).tolist() if self.port.m.nmocap else [],
                "cam": cam,
                "width": int(width),
                "height": int(height),
            }
            if cam_pose is not None:
                req["cam_pose"] = cam_pose
        if self.mode == "t4" and camera_policy_enabled():
            if hasattr(type(self.port), "t4_shadow_limit"):
                req["shadow_limit"] = self.port.t4_shadow_limit
            sampling = _camera_sampling(self.port)
            if sampling:
                req["camera_sampling"] = sampling
        if self.mode == "t4" and camera_policy_enabled() and getattr(type(self.port), "project_cubes", False):
            req["project_cubes"] = True
        rep = self._call(req)
        _record_capture(self, cam, width, height, rep.get("worker"))

        def _arr(v):
            return np.frombuffer(v[0], dtype=np.dtype(v[1])).reshape(v[2]).copy() if isinstance(v, tuple) else v

        return (
            np.ascontiguousarray(_arr(rep["rgb"]), dtype=np.uint8),
            np.asarray(_arr(rep["depth"]), dtype=np.float64),
        )

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is not None:
            self.proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
        td = getattr(self, "_pack_tmpdir", None)
        if td is not None:
            self._pack_tmpdir = None
            shutil.rmtree(td, ignore_errors=True)


def load_plugin(spec: str, port, *, hide_groups=(0,), hide_sites: bool = False):
    """Import ``module.path:factory_fn`` and return ``factory_fn(port)``."""
    mod_path, attr_path = spec.split(":", 1)
    obj = importlib.import_module(mod_path.strip())
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    renderer = obj(port)
    if isinstance(renderer, type):
        return InProcessMjCameras(port, renderer, hide_groups=hide_groups, hide_sites=hide_sites)
    if hasattr(renderer, "update_scene") and callable(getattr(renderer, "render", None)):
        return _MjRendererInstanceAdapter(port, renderer, hide_groups=hide_groups, hide_sites=hide_sites)
    if not callable(getattr(renderer, "render", None)):
        raise TypeError(
            f"plugin renderer {spec!r} returned {type(renderer).__name__!r} without a callable .render method"
        )
    return renderer


def _mujoco_major() -> int:
    try:
        import mujoco

        return int(str(mujoco.__version__).split(".", 1)[0])
    except Exception:  # noqa: BLE001
        return 0


def _try_import_npu_tex():
    try:
        from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

        return TexNpuRenderer
    except Exception:  # noqa: BLE001
        return None


def dm_control_rgbd(physics, cam, width, height):
    """Read the named model camera with dm_control's native depth conversion."""
    rgb = physics.render(camera_id=cam, height=height, width=width, depth=False)
    depth = physics.render(camera_id=cam, height=height, width=width, depth=True)
    return np.ascontiguousarray(rgb, dtype=np.uint8), np.ascontiguousarray(depth, dtype=np.float64)


class _NativeCameras:
    """Use the simulator's own camera mapping after an automatic T4 failure."""

    def __init__(self, capture):
        self.capture = capture
        self.info = dict(mode="cpu", captures=0)

    def render(self, cam, width, height):
        frame = self.capture(cam, width, height)
        self.info["captures"] += 1
        return frame

    def close(self):
        """The port owns the simulator and its cameras."""


def load_mujoco_renderer(port, *, hide_groups=(0,), hide_sites: bool = False, native_render=None):
    """Shared renderer entrypoint for MuJoCo benchmark ports.

    The optional native_render(cam, width, height) handles CPU recovery for simulator-specific cameras.
    Returns ``None`` for ``native``; otherwise returns an object providing
    ``.render(cam, width, height) -> (rgb_u8, depth_f64)``.
    """
    kind, spec = parse_renderer()
    if kind == "native":
        return None
    if kind == "plugin":
        return load_plugin(spec, port, hide_groups=hide_groups, hide_sites=hide_sites)
    options = dict(hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "t4" and os.getenv("STEWARD_RENDER_FALLBACK") == "cpu":
        return RecoveringCameras(port, options, native_render)
    return _accelerated(port, kind, **options)


class RecoveringCameras:
    """Keep the live model and data when an automatic T4 camera fails."""

    def __init__(self, port, options, native_render=None):
        self.native_render = native_render
        self.port, self.options = port, options
        self.backend = None
        try:
            self.backend = _accelerated(port, "t4", **options)
        except (ImportError, RuntimeError, OSError, MemoryError, EOFError) as exc:
            self._recover(exc)

    @property
    def info(self):
        return self.backend.info

    def _recover(self, exc):
        previous = self.info["captures"] if self.backend else 0
        if self.backend:
            self.backend.close()
        if os.getenv("MUJOCO_GL") != "osmesa":
            raise RuntimeError("CPU fallback requires MUJOCO_GL=osmesa before startup") from exc
        warnings.warn(f"T4 failed ({exc}), switching to CPU MuJoCo", RuntimeWarning)
        record_cpu_recovery(exc)
        if self.native_render is None:
            import mujoco

            self.backend = InProcessMjCameras(self.port, mujoco.Renderer, **self.options)
        else:
            self.backend = _NativeCameras(self.native_render)
        self.info.update(mode="cpu", requested=os.getenv("STEWARD_RENDER_PIPELINE", "t4"), fallback=type(exc).__name__, t4_captures=previous)

    def render(self, cam, width, height):
        if self.info["mode"] == "t4":
            try:
                return self.backend.render(cam, width, height)
            except (ImportError, RuntimeError, OSError, MemoryError, EOFError) as exc:
                self._recover(exc)
        return self.backend.render(cam, width, height)

    def close(self):
        self.backend.close()


def effective_renderer(port):
    """Distinguish a recovered episode from a strict renderer run."""
    info = getattr(port.renderer, "info", None) or {}
    if os.getenv("STEWARD_RENDER_FAILURE"):
        return "cpu"
    return info.get("mode", renderer_choice())


def _accelerated(port, kind, *, hide_groups, hide_sites):
    if kind in ("npu_tex", "t4"):
        force_sidecar = os.environ.get("STEWARD_RENDER_SIDECAR", "").strip() == "1"
        side_py_set = bool(os.environ.get("LB_SIDE_PY", "").strip()) and os.environ.get(
            "STEWARD_RENDER_SIDECAR", ""
        ).strip() != "0"
        if not force_sidecar and not side_py_set and _mujoco_major() >= 3:
            tex_cls = _try_import_npu_tex()
            if tex_cls is not None:
                if kind == "t4":
                    tex_cls = partial(tex_cls, t4=True)
                return InProcessMjCameras(port, tex_cls, hide_groups=hide_groups, hide_sites=hide_sites)
        if kind == "t4" and camera_policy_enabled() and (os.getenv("MS_T4_RGB") == "adaptive" or os.getenv("RC_T4_RGB") == "msaa4"):
            raise RuntimeError("Adaptive room and multisample kitchen cameras require the in-process MuJoCo renderer")
        return SidecarCameras(port, mode=kind, hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "tex_lit":
        return SidecarCameras(port, mode="tex_lit", hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "torch_render":
        return SidecarCameras(port, mode="torch_render", hide_groups=hide_groups, hide_sites=hide_sites)
    raise ValueError(f"unsupported renderer kind {kind!r}")
