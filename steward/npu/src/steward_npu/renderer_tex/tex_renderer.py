"""mujoco.Renderer-compatible adapter that renders live MuJoCo scenes with the T2 NPU worker."""

import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

import mujoco
import numpy as np

from . import paths, protocol, scene_export
from .mujoco_gl import gl8_enabled, shading_mode

_ORIGINAL = mujoco.Renderer
_lock = threading.RLock()
_worker = None
_loaded = set()  # scene keys resident in the current worker
_models = {}  # id(model) -> (model, static signature, {dynamic signature: SceneExport})
_blocks = {}  # pixel count -> shared memory block


class _TaskWorker:
    """Client for the validation controller's worker. It never owns the NPU process."""

    def __init__(self, fd):
        self.owner_pid = os.getpid()
        self.fd = fd
        with socket.socket(fileno=os.dup(int(fd))) as channel:
            self.stream = channel.makefile("rwb")

    def request(self, message):
        try:
            protocol.send(self.stream, message)
            reply = protocol.receive(self.stream)
        except (EOFError, OSError) as error:
            self.close()
            raise RuntimeError("Lost the shared T4 render worker") from error
        if not reply.get("ok"):
            raise RuntimeError("T4 renderer: " + reply.get("error", "unknown error"))
        return reply

    def alive(self):
        return not self.stream.closed

    def close(self):
        self.stream.close()


class _Worker:
    def __init__(self):
        device = os.environ.get("NPU_DEVICE")
        if device is None or not device.isdecimal():
            raise RuntimeError("NPU_DEVICE must name one physical NPU card index")
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = device
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        pkg_src = str(Path(__file__).resolve().parents[2])
        cur_pp = env.get("PYTHONPATH", "")
        if pkg_src not in cur_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{pkg_src}{os.pathsep}{cur_pp}" if cur_pp else pkg_src
        env.setdefault("ASCEND_HOME_PATH", env.get("ASCEND_TOOLKIT_HOME") or "/usr/local/Ascend/cann-9.1.0")
        vendor = paths.vendor_dir()
        if (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
            v_str = str(vendor)
            cur_opp = env.get("ASCEND_CUSTOM_OPP_PATH", "")
            if v_str not in cur_opp.split(os.pathsep):
                env["ASCEND_CUSTOM_OPP_PATH"] = f"{v_str}{os.pathsep}{cur_opp}" if cur_opp else v_str
            v_lib = str(vendor / "op_api" / "lib")
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            if v_lib not in cur_ld.split(os.pathsep):
                env["LD_LIBRARY_PATH"] = f"{v_lib}{os.pathsep}{cur_ld}" if cur_ld else v_lib
        python = os.environ.get("STEWARD_NPU_TEX_PYTHON") or os.environ.get("STEWARD_NPU_PYTHON") or sys.executable
        started = time.perf_counter()
        self.owner_pid = os.getpid()
        self.process = subprocess.Popen([python, "-m", "steward_npu.renderer_tex.worker"], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.spawn_s = time.perf_counter() - started

    def request(self, message):
        try:
            protocol.send(self.process.stdin, message)
            reply = protocol.receive(self.process.stdout)
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError("NPU tex render worker exited") from error
        if not reply.get("ok"):
            raise RuntimeError("NPU tex renderer: " + reply.get("error", "unknown error"))
        return reply

    def alive(self):
        return self.process.poll() is None

    def close(self):
        process = self.process
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


def _cull():
    """Back-face culling like MuJoCo's OpenGL renderer (1, default) or none (0)."""
    value = os.environ.get("STEWARD_NPU_TEX_CULL", "1")
    if value not in ("0", "1"):
        raise ValueError("STEWARD_NPU_TEX_CULL must be 0 or 1")
    return float(value)


def _get_worker(*, t4=False):
    global _worker
    fd = os.environ.get("STEWARD_T4_FD") if t4 else None
    if _worker is not None and _worker.owner_pid == os.getpid() and getattr(_worker, "fd", None) != fd:
        _worker.close()
        _worker = None
    # A worker belongs to the process that started it; a forked child starts its own.
    if _worker is None or _worker.owner_pid != os.getpid() or not _worker.alive():
        _loaded.clear()
        _worker = _Worker() if fd is None else _TaskWorker(fd)
    return _worker


def _block(pixels):
    block = _blocks.get(pixels)
    if block is None:
        block = shared_memory.SharedMemory(create=True, size=pixels * 15)  # rgb 3 + depth 4 + segmentation 8 bytes
        _blocks[pixels] = block
    return block


def _scene_for(model, option, *, t4=False, bindings=(), shininess=(), project_cubes=False):
    entry = _models.get(id(model))
    if entry is None or entry[0] is not model:
        if t4:
            _models.clear()
        entry = (model, scene_export.static_signature(model), {})
        _models[id(model)] = entry
    _, static_key, exports = entry
    mode = shading_mode() if t4 else None
    gl8 = t4 and gl8_enabled()
    dynamic = (mode, gl8, bindings, shininess, project_cubes, scene_export.dynamic_signature(model, option, lighting=t4))
    export = exports.get(dynamic)
    if export is None:
        export = scene_export.export_model(model, option, static_key=static_key, gouraud=mode == "gouraud",
                                           deferred=t4, gl8=gl8, bindings=bindings, shininess=shininess,
                                           project_cubes=project_cubes)
        if t4:
            exports.clear()
        exports[dynamic] = export
    return export


def _load_scene(worker, key, pack, texpack, entities, *, t4, room_shadows=False, room_msaa4=False, shadow_limit=4096):
    """Called under _lock. Release the previous T4 geometry before uploading its replacement."""
    if key in _loaded:
        return None
    if _loaded and (t4 or any(k.startswith("t4:") for k in _loaded)):
        _loaded.clear()
        worker.request({"op": "clear"})
    if isinstance(worker, _TaskWorker):
        # The controller and the benchmark port can have different working directories.
        pack, texpack = Path(pack).resolve(), Path(texpack).resolve()
    reply = worker.request(dict(op="load", key=key, t4=t4, gl8=t4 and gl8_enabled(), shading=shading_mode() if t4 else None,
                                pack=str(pack), texpack=str(texpack), entities=entities, room_shadows=room_shadows,
                                room_msaa4=room_msaa4, shadow_limit=shadow_limit))
    if shadow_limit != reply.get("shadow_limit", 4096):
        raise RuntimeError("The T4 worker did not confirm the requested shadow resolution limit")
    if room_msaa4 and not reply.get("room_msaa4"):
        raise RuntimeError("The T4 worker does not support room MSAA4")
    if room_shadows and not reply.get("room_shadows"):
        raise RuntimeError("The T4 worker does not support room shadows")
    _loaded.add(key)
    return reply["timing"]


def _require_t4(reply, *, depth_sites=False, sample=None):
    """Reject older workers that cannot confirm MuJoCo texture modulation."""
    if reply.get("using_ascendc") is not True or reply.get("mujoco_modulate") is not True:
        raise RuntimeError("T4 requires confirmed fused PBR with MuJoCo modulation. Rebuild the worker and operators.")
    if reply.get("timing", {}).get("shading") != shading_mode():
        raise RuntimeError("T4 worker did not confirm the requested MuJoCo shading mode")
    if gl8_enabled() and reply["timing"].get("coverage") != "gl8":
        raise RuntimeError("T4 worker did not confirm GL8 coverage")
    if reply["timing"].get("rgb_depth_sample") != sample:
        raise RuntimeError("The T4 worker did not confirm the requested RGB-pass depth sample")
    if depth_sites and reply["timing"].get("depth_site_pass") is not True:
        raise RuntimeError("T4 worker did not confirm the MuJoCo depth site pass")


def clear_scene_cache():
    """Release all exported World models and device scenes between independent previews."""
    with _lock:
        _loaded.clear()
        _models.clear()
        if _worker is not None and _worker.owner_pid == os.getpid() and _worker.alive():
            _worker.request({"op": "clear"})


def shutdown_worker():
    global _worker
    with _lock:
        worker, _worker = _worker, None
        _loaded.clear()
        if worker is not None and worker.owner_pid == os.getpid():
            worker.close()
        for block in _blocks.values():
            block.close()
            try:
                block.unlink()
            except FileNotFoundError:
                pass
        _blocks.clear()


atexit.register(shutdown_worker)


def _headlight_dir(free_camera):
    """MuJoCo sets the headlight before MolmoSpaces overrides the stereo view."""
    if not free_camera:
        return None
    camera = mujoco.MjvCamera()
    az, el = np.radians([camera.azimuth, camera.elevation])
    return [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]


class TexNpuRenderer:
    """Drop-in for ``mujoco.Renderer``: RGB (unlit textured clay), depth and segmentation."""

    def __init__(self, model, height=240, width=320, max_geom=10000, font_scale=None, *, t4=False):
        self._t4 = t4
        self._model = model
        self.project_cubes = False
        self.shadow_limit = 4096
        self.legacy_uv_binding = False
        self.resolve_shininess = False
        self.supersample_rgb = False
        self.msaa4 = False
        self.camera_sampling = {}
        self._samples = 0
        self.adaptive_room = False
        self.rgb_depth_sample = None
        self._height = int(height)
        self._width = int(width)
        self._scene = mujoco.MjvScene(model, maxgeom=max_geom)
        self._scene_option = mujoco.MjvOption()
        self._mode = 0
        self._data = None
        self._option = self._scene_option
        self._buffers = None
        self._rgb_misses = None
        self._pending_ids = None
        self._handed_out = set()
        self._closed = False
        self.last_timing = None

    @property
    def scene(self):
        return self._scene

    @property
    def model(self):
        return self._model

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def update_scene(self, data, camera=-1, scene_option=None):
        _ORIGINAL.update_scene(self, data, camera, scene_option)
        if self.camera_sampling:
            name = camera
            if isinstance(camera, (int, np.integer)) and camera >= 0:
                name = self._model.cam(int(camera)).name
            self._samples = self.camera_sampling.get(name, 0) if isinstance(name, str) else 0
            if self._samples not in (0, 1, 2, 3, 4):
                raise ValueError("Unsupported T4 color sample count")
            self.supersample_rgb = self.msaa4 = self._samples > 1
        self._port_camera = None
        self._free_camera_headlight = False
        self._room_shadows = False
        self._data = data
        self._option = scene_option or self._scene_option
        self._buffers = None
        self._rgb_misses = None
        self._pending_ids = None

    def update_from_pose(self, data, pose, scene_option=None):
        """Use a port camera in MuJoCo axes without modifying model cameras or simulation data."""
        position = np.asarray(pose["pos"], dtype=np.float64).reshape(3)
        rotation = np.asarray(pose["mat"], dtype=np.float64).reshape(3, 3)
        fovy = float(pose["fovy"])
        if not 0 < fovy < 180 or not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise ValueError("Expected a finite camera pose and vertical FOV in (0, 180)")
        self.update_scene(data, camera=-1, scene_option=scene_option)
        # Preserve the port's float64 projection for rasterization. Rounding through
        # mjvGLCamera can turn a shared edge into a background pixel at the far plane.
        transform = np.eye(4)
        transform[:3, :3] = rotation @ np.diag([1., -1., -1.])
        transform[:3, 3] = position
        focal = .5 * self._height / np.tan(np.deg2rad(fovy) / 2.)
        self._port_camera = (focal, focal, self._width / 2., self._height / 2.), transform
        self._free_camera_headlight = pose.get("free_camera_headlight", False)
        self._room_shadows = pose.get("room_shadows", False)
        for eye in self.scene.camera:
            eye.pos = position
            eye.up = rotation[:, 1]
            eye.forward = -rotation[:, 2]
            eye.orthographic = False
            eye.frustum_center = eye.frustum_width = 0.
            eye.frustum_top = eye.frustum_near * np.tan(np.radians(fovy) / 2)
            eye.frustum_bottom = -eye.frustum_top

    def enable_depth_rendering(self):
        self._mode = 1

    def disable_depth_rendering(self):
        self._mode = 0

    def enable_segmentation_rendering(self):
        self._mode = 2

    def disable_segmentation_rendering(self):
        self._mode = 0

    def render(self, *, out=None):
        with _lock:
            if self._closed:
                raise RuntimeError("Renderer closed")
            if self._data is None:
                raise RuntimeError("update_scene must be called before render")
            if self._buffers is None:
                self._buffers = self._render_all()
                self._handed_out = set()
            if self._mode == 2 and self._pending_ids is not None:
                ids = self._geometry_ids(*self._pending_ids)
                self._buffers = (*self._buffers[:2], ids)
                self._pending_ids = None
            result = self._buffers[self._mode]
            if out is not None:
                np.copyto(out, result)
                return out
            # Like mujoco.Renderer, every call returns an array the caller owns: the first
            # request of each mode gets the frame buffer itself, later ones a copy.
            if self._mode in self._handed_out:
                return result.copy()
            self._handed_out.add(self._mode)
            return result

    def rgb_depth_misses(self):
        """Return background pixels of the independent opaque depth sample before sky fill."""
        if self._rgb_misses is None:
            raise RuntimeError("Render RGB with an independent depth sample before reading misses")
        return self._rgb_misses.copy()

    def _geometry_ids(self, message, export, room_shadows):
        """Render object IDs at the pixel center, including transparent objects and sites."""
        worker = _get_worker(t4=True)
        _load_scene(worker, message["key"], export.pack, export.texpack, len(export.ent_bodies),
                    t4=True, room_shadows=room_shadows, shadow_limit=self.shadow_limit)
        h, w = self._height, self._width
        block = _block(h * w)
        reply = worker.request(dict(message, supersample_rgb=False, msaa4=False, rgb_depth_sample=None, shm=block.name))
        _require_t4(reply, depth_sites=message["site_poses"] is not None)
        if reply["timing"].get("supersample_rgb"):
            raise RuntimeError("T4 object IDs require the output resolution")
        self.last_timing["segmentation_worker"] = reply["timing"]
        return np.ndarray((h, w, 2), np.int32, block.buf, h * w * 7).copy()

    def _render_all(self):
        started = time.perf_counter()
        # Start CANN imports before CPU scene conversion on a standalone T4 launch.
        worker = _get_worker(t4=True) if self._t4 else None
        exporting = time.perf_counter()
        bindings = ()
        if self._t4 and self.legacy_uv_binding:
            bindings = scene_export.legacy_uv_bindings(self._model, self._scene)
        shininess = scene_export.inherited_shininess(self._scene) if self.resolve_shininess else ()
        export = _scene_for(self._model, self._option, t4=self._t4, bindings=bindings, shininess=shininess,
                            project_cubes=self.project_cubes)
        exported = time.perf_counter()
        if worker is None:
            worker = _get_worker()
        key = "t4:" + export.key if self._t4 else export.key
        room_shadows = self._t4 and self._room_shadows and shading_mode() == "gouraud"
        if self.adaptive_room and (not room_shadows or self.msaa4 or self.rgb_depth_sample is not None):
            raise ValueError("Adaptive RGB requires a T4 Gouraud room with center depth")
        room_msaa4 = room_shadows and (self.msaa4 or self.adaptive_room) and self.rgb_depth_sample is None
        if self.msaa4 and self.rgb_depth_sample is None and not (room_msaa4 or self._samples):
            raise ValueError("Center-depth MSAA4 requires a T4 Gouraud room camera")
        if room_shadows:
            key = ("t4:room-msaa4:" if room_msaa4 else "t4:room:") + export.key
        if self._t4 and self.shadow_limit != 4096:
            key = f"t4:shadow-{self.shadow_limit}:" + key
        load = _load_scene(worker, key, export.pack, export.texpack, len(export.ent_bodies),
                           t4=self._t4, room_shadows=room_shadows, room_msaa4=room_msaa4,
                           shadow_limit=self.shadow_limit if self._t4 else 4096)
        loaded = time.perf_counter()
        intrinsics, world_from_camera, near, far = scene_export.camera_from_scene(self._scene, self._width, self._height)
        if self._port_camera is not None:
            intrinsics, world_from_camera = self._port_camera
        pixels = self._width * self._height
        block = _block(pixels)
        site_poses = None
        if export.depth_sites:
            from .mujoco_sites import site_transforms

            site_poses = site_transforms(self._data, export.depth_sites)
        message = {"op": "render", "key": key,
                   "adaptive_room": self.adaptive_room, "center_msaa": self._samples if self.msaa4 else 0,
                   "supersample_rgb": self.supersample_rgb, "msaa4": self.msaa4,
                   "site_poses": site_poses, "rgb_depth_sample": self.rgb_depth_sample,
                   "poses": scene_export.entity_poses(self._data, export.ent_bodies),
                   "intrinsics": intrinsics, "world_from_camera": world_from_camera,
                   "headlight_dir": _headlight_dir(self._free_camera_headlight),
                   "near": near, "far": far, "width": self._width, "height": self._height,
                   "cull": _cull(),
                   "shm": block.name}
        reply = worker.request(message)
        if self._t4:
            _require_t4(reply, depth_sites=site_poses is not None and self.rgb_depth_sample is None,
                        sample=self.rgb_depth_sample)
            if reply["timing"].get("supersample_rgb", False) != self.supersample_rgb:
                raise RuntimeError("T4 worker did not confirm RGB supersampling")
            if self._samples and reply["timing"].get("rgb_samples") != self._samples:
                raise RuntimeError("T4 worker did not confirm the requested camera sample count")
            if reply["timing"].get("adaptive_room", False) != self.adaptive_room:
                raise RuntimeError("T4 worker did not confirm adaptive room sampling")
            if reply["timing"].get("msaa4", False) != self.msaa4:
                raise RuntimeError("T4 worker did not confirm the requested RGB sample positions")
        h, w = self._height, self._width
        rgb = np.ndarray((h, w, 3), np.uint8, block.buf, 0).copy()
        depth = np.ndarray((h, w), np.float32, block.buf, pixels * 3).copy()
        # A shifted opaque depth sample cannot identify all visible MuJoCo objects.
        # The request owns the pose arrays, even if the simulator advances before IDs are read.
        if self._t4 and self.rgb_depth_sample is not None:
            self._pending_ids = (message, export, room_shadows)
            indices = np.ndarray((h, w, 2), np.int32, block.buf, pixels * 7)
            self._rgb_misses = indices[..., 1] == -1
            seg = None
        else:
            seg = np.ndarray((h, w, 2), np.int32, block.buf, pixels * 7).copy()
        done = time.perf_counter()
        self.last_timing = {"export_s": exported - exporting, "export_from_cache": export.from_cache,
                            "worker_start_s": exporting - started, "load_wait_s": loaded - exported,
                            "shared_worker": isinstance(worker, _TaskWorker),
                            "worker_load": load, "worker": reply["timing"], "frame_s": done - loaded,
                            "adapter_wall_s": done - started, "width": w, "height": h}
        recording = os.environ.get("STEWARD_OPERATOR_RECORD_DIR")
        if recording:
            with (Path(recording).parent / "npu_tex_render_timing.jsonl").open("a") as f:
                f.write(json.dumps(self.last_timing) + "\n")
        if self._samples == 1:
            # Mild four-neighbor reconstruction for fine edges at the native resolution.
            center = rgb[1:-1, 1:-1].astype(np.uint16)
            total = rgb[1:-1, :-2].astype(np.uint16) + rgb[1:-1, 2:]
            total += rgb[:-2, 1:-1]
            total += rgb[2:, 1:-1]
            rgb[1:-1, 1:-1] = (28 * center + total + 16) >> 5
        return rgb, depth, seg

    def close(self):
        self._closed = True
        self._buffers = None
        self._rgb_misses = None
        self._pending_ids = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def install():
    if os.environ.get("STEWARD_RENDER_BACKEND") != "npu_tex":
        raise RuntimeError("STEWARD_RENDER_BACKEND=npu_tex required")
    mujoco.Renderer = TexNpuRenderer
    # Start the worker and wait for its torch_npu/CANN import (several seconds) here, before
    # Steward starts, so it does not delay the first frame, which may be requested by a mission
    # thread that waits only 10 s for the main thread to render.
    if os.environ.get("STEWARD_NPU_TEX_EAGER", "1") != "0" and os.environ.get("NPU_DEVICE", "").isdecimal():
        with _lock:
            _get_worker().request({"op": "ping"})
