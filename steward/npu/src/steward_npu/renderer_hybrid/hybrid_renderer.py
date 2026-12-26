"""mujoco.Renderer-compatible adapter combining T2 NPU mesh rendering with NPU 3DGS compositing."""

from __future__ import annotations

import atexit
from multiprocessing import shared_memory
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import mujoco
import numpy as np

from steward_npu.renderer_tex import protocol, scene_export, tex_renderer
from . import bindings as gs_bindings

_ORIGINAL = mujoco.Renderer
_lock = threading.RLock()
_gs_worker = None
_loaded_gs: set[str] = set()
_blocks: dict[int, shared_memory.SharedMemory] = {}


def _gs_python() -> str:
    return (
        os.environ.get("STEWARD_NPU_HYBRID_PYTHON")
        or os.environ.get("VELD_PY")
        or os.environ.get("STEWARD_NPU_PYTHON")
        or sys.executable
    )


def _gs_device() -> str:
    device = os.environ.get("STEWARD_NPU_HYBRID_DEVICE") or os.environ.get("NPU_DEVICE")
    if device is None or not device.isdecimal():
        raise RuntimeError("NPU_DEVICE (or STEWARD_NPU_HYBRID_DEVICE) must name one physical NPU card index")
    return device


class _GsWorker:
    def __init__(self) -> None:
        device = _gs_device()
        python = _gs_python()
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = device
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env.pop("PYTORCH_INSTALL_PATH", None)
        env.pop("PYTORCH_NPU_INSTALL_PATH", None)
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        # Prepend the interpreter's sibling lib/ so conda's libstdc++ satisfies GLIBCXX_3.4.31.
        py_lib = Path(python).resolve().parent.parent / "lib"
        if py_lib.is_dir():
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{py_lib}:{existing_ld}" if existing_ld else str(py_lib)
        # Build an isolated PYTHONPATH: keep Ascend CANN paths (needed by tbe_op_adapter),
        # drop foreign conda/system site-packages that could shadow veld's torch ABI.
        pkg_src = str(Path(__file__).resolve().parents[2])
        pp_parts = [pkg_src]
        for entry in env.get("PYTHONPATH", "").split(":"):
            if entry and "/Ascend/" in entry and entry not in pp_parts:
                pp_parts.append(entry)
        veld_root = env.get("VELD_ROOT") or env.get("ORA_INFER_ROOT")
        if veld_root:
            ora = Path(veld_root) / "ora_infer" if Path(veld_root).name != "ora_infer" else Path(veld_root)
            if ora.is_dir():
                pp_parts.insert(0, str(ora))
        env["PYTHONPATH"] = ":".join(pp_parts)

        started = time.perf_counter()
        self.owner_pid = os.getpid()
        self.process = subprocess.Popen(
            [python, "-m", "steward_npu.renderer_hybrid.worker"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.spawn_s = time.perf_counter() - started

    def request(self, message: dict) -> dict:
        try:
            protocol.send(self.process.stdin, message)
            reply = protocol.receive(self.process.stdout)
        except (BrokenPipeError, EOFError, OSError) as error:
            raise RuntimeError("NPU hybrid 3DGS render worker exited") from error
        if not reply.get("ok"):
            raise RuntimeError("NPU hybrid 3DGS renderer: " + reply.get("error", "unknown error"))
        return reply

    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        process = self.process
        try:
            if process.stdin is not None:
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
        if process.stdout is not None:
            process.stdout.close()


def _get_gs_worker() -> _GsWorker:
    global _gs_worker
    if _gs_worker is None or _gs_worker.owner_pid != os.getpid() or not _gs_worker.alive():
        _loaded_gs.clear()
        _gs_worker = _GsWorker()
    return _gs_worker


def _block(pixels: int) -> shared_memory.SharedMemory:
    block = _blocks.get(pixels)
    if block is None:
        # rgb uint8 (3 bytes/px) + depth float32 (4 bytes/px)
        block = shared_memory.SharedMemory(create=True, size=pixels * 7)
        _blocks[pixels] = block
    return block


def _cleanup() -> None:
    global _gs_worker
    with _lock:
        if _gs_worker is not None:
            _gs_worker.close()
            _gs_worker = None
        for block in _blocks.values():
            try:
                block.close()
                block.unlink()
            except OSError:
                pass
        _blocks.clear()
        _loaded_gs.clear()


atexit.register(_cleanup)


def _mesh_backend() -> str:
    backend = os.environ.get("STEWARD_HYBRID_MESH_BACKEND", "npu_tex")
    if backend not in ("npu_tex", "mujoco"):
        raise ValueError(f"STEWARD_HYBRID_MESH_BACKEND must be 'npu_tex' or 'mujoco', got {backend!r}")
    return backend


class HybridNpuRenderer:
    """``mujoco.Renderer`` drop-in combining mesh RGB-D (T2 NPU or native MuJoCo) with NPU 3DGS props."""

    def __init__(
        self,
        model: mujoco.MjModel,
        height: int = 240,
        width: int = 320,
        max_geom: int = 10000,
        *,
        bindings: list[gs_bindings.BodyBinding] | None = None,
    ) -> None:
        self._model = model
        self._mesh_kind = _mesh_backend()
        if self._mesh_kind == "npu_tex":
            self._mesh = tex_renderer.TexNpuRenderer(model, height=height, width=width, max_geom=max_geom)
        else:
            self._mesh = _ORIGINAL(model, height=height, width=width, max_geom=max_geom)
        self._bindings = list(bindings) if bindings is not None else gs_bindings.resolve_bindings(model)
        self._gs_key = gs_bindings.bindings_key(self._bindings) if self._bindings else None
        self._data: mujoco.MjData | None = None
        self._camera = -1
        self._scene_option = None
        self._mode = 0
        self._buffers: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._handed_out: set[int] = set()
        self._closed = False
        self.last_timing: dict | None = None

    @property
    def scene(self) -> mujoco.MjvScene:
        return self._mesh.scene

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def width(self) -> int:
        return self._mesh.width

    @property
    def height(self) -> int:
        return self._mesh.height

    def _hide_mesh_props(self) -> bool:
        return os.environ.get("STEWARD_HYBRID_HIDE_MESH_PROPS", "1") != "0" and bool(self._bindings)

    def _update_mesh_scene(self, *, hide_props: bool) -> None:
        if hide_props:
            with gs_bindings.hide_bound_geoms(self._model, self._bindings):
                self._mesh.update_scene(self._data, camera=self._camera, scene_option=self._scene_option)
        else:
            self._mesh.update_scene(self._data, camera=self._camera, scene_option=self._scene_option)

    def update_scene(self, data: mujoco.MjData, camera=-1, scene_option=None) -> None:
        self._data = data
        self._camera = camera
        self._scene_option = scene_option
        self._buffers = None
        # Keep bound props in the mesh scene so camera depth can use their geometry.
        # RGB hiding happens in the render pass.
        self._mesh.update_scene(data, camera=camera, scene_option=scene_option)

    def enable_depth_rendering(self) -> None:
        self._mode = 1

    def disable_depth_rendering(self) -> None:
        self._mode = 0

    def enable_segmentation_rendering(self) -> None:
        self._mode = 2

    def disable_segmentation_rendering(self) -> None:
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
            result = self._buffers[self._mode]
            if result is None and self._mode == 2 and self._mesh_kind == "mujoco":
                hide_props = self._hide_mesh_props()
                if hide_props:
                    self._update_mesh_scene(hide_props=True)
                self._mesh.enable_segmentation_rendering()
                try:
                    result = self._mesh.render().copy()
                finally:
                    self._mesh.disable_segmentation_rendering()
                    if hide_props:
                        self._update_mesh_scene(hide_props=False)
                self._buffers = (self._buffers[0], self._buffers[1], result)
            if out is not None:
                np.copyto(out, result)
                return out
            if self._mode in self._handed_out:
                return result.copy()
            self._handed_out.add(self._mode)
            return result

    def _render_mesh_layers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        hide_props = self._hide_mesh_props()
        if self._mesh_kind == "npu_tex":
            if hide_props:
                with gs_bindings.hide_bound_geoms(self._model, self._bindings):
                    rgb, _depth_hidden, seg = self._mesh._render_all()
                _rgb_full, depth, _seg_full = self._mesh._render_all()
                return rgb, depth, seg
            return self._mesh._render_all()
        # Native mujoco.Renderer path: RGB (and optional segmentation) hide 3DGS-bound
        # mesh props; depth keeps those props so the camera depth map still contains them.
        self._update_mesh_scene(hide_props=hide_props)
        self._mesh.disable_depth_rendering()
        self._mesh.disable_segmentation_rendering()
        rgb = self._mesh.render().copy()
        if hide_props:
            self._update_mesh_scene(hide_props=False)
        self._mesh.enable_depth_rendering()
        try:
            depth = self._mesh.render().copy().astype(np.float32)
        finally:
            self._mesh.disable_depth_rendering()
        seg = None
        if self._mode == 2:
            if hide_props:
                self._update_mesh_scene(hide_props=True)
            self._mesh.enable_segmentation_rendering()
            try:
                seg = self._mesh.render().copy()
            finally:
                self._mesh.disable_segmentation_rendering()
                if hide_props:
                    self._update_mesh_scene(hide_props=False)
        return rgb, depth, seg

    def _render_all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        started = time.perf_counter()
        rgb, depth, seg = self._render_mesh_layers()
        mesh_timing = getattr(self._mesh, "last_timing", None)

        if not self._bindings or self._gs_key is None:
            self.last_timing = {"mesh": mesh_timing, "gs": None, "total_s": time.perf_counter() - started}
            return rgb, depth, seg

        worker = _get_gs_worker()
        load_timing = None
        if self._gs_key not in _loaded_gs:
            load_reply = worker.request(
                {
                    "op": "load",
                    "key": self._gs_key,
                    "assets": [
                        {"ply": str(b.ply), "import_shift": list(b.import_shift)} for b in self._bindings
                    ],
                    "max_per_object": int(os.environ.get("STEWARD_HYBRID_MAX_PER_OBJECT", "0")),
                }
            )
            load_timing = load_reply["timing"]
            _loaded_gs.add(self._gs_key)

        h, w = self.height, self.width
        pixels = h * w
        block = _block(pixels)
        np.ndarray((h, w, 3), np.uint8, block.buf, 0)[:] = rgb
        np.ndarray((h, w), np.float32, block.buf, pixels * 3)[:] = depth

        intrinsics, world_from_camera, _near, _far = scene_export.camera_from_scene(self.scene, w, h)
        poses = gs_bindings.binding_poses(self._data, self._bindings)
        reply = worker.request(
            {
                "op": "composite",
                "key": self._gs_key,
                "poses": poses,
                "intrinsics": intrinsics,
                "world_from_camera": world_from_camera,
                "width": w,
                "height": h,
                "alpha_thr": float(os.environ.get("STEWARD_HYBRID_ALPHA_THR", "0.08")),
                "depth_eps": float(os.environ.get("STEWARD_HYBRID_DEPTH_EPS", "0.12")),
                "alpha_over": os.environ.get("STEWARD_HYBRID_ALPHA_OVER", "0") == "1",
                "shm": block.name,
            }
        )
        hybrid_rgb = np.ndarray((h, w, 3), np.uint8, block.buf, 0).copy()
        self.last_timing = {
            "mesh": mesh_timing,
            "gs_load": load_timing,
            "gs": reply.get("timing"),
            "calibration": reply.get("calibration"),
            "gs_cover": reply.get("gs_cover"),
            "total_s": time.perf_counter() - started,
        }
        return hybrid_rgb, depth, seg

    def close(self) -> None:
        self._closed = True
        self._buffers = None
        self._mesh.close()

    def __enter__(self) -> HybridNpuRenderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def install() -> None:
    """Install :class:`HybridNpuRenderer` as ``mujoco.Renderer`` when ``STEWARD_RENDER_BACKEND=npu_hybrid``."""
    if os.environ.get("STEWARD_RENDER_BACKEND") != "npu_hybrid":
        raise RuntimeError("STEWARD_RENDER_BACKEND=npu_hybrid required")
    mujoco.Renderer = HybridNpuRenderer
    if os.environ.get("STEWARD_NPU_HYBRID_EAGER", "1") != "0" and os.environ.get("NPU_DEVICE", "").isdecimal():
        if _mesh_backend() == "npu_tex":
            with tex_renderer._lock:
                tex_renderer._get_worker().request({"op": "ping"})
        with _lock:
            _get_gs_worker().request({"op": "ping"})
