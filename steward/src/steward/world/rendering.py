"""Choose a camera backend for one World model without replacing MuJoCo globally."""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import mujoco

from steward.scene.schema import SceneState


def world_backend() -> str:
    """Choose a mesh renderer unless the caller explicitly requests a different backend."""
    explicit = os.getenv("STEWARD_RENDER_BACKEND")
    if explicit and explicit != "auto":
        return {"native": "mujoco", "t2": "npu_tex"}.get(explicit, explicit)
    return "t4" if os.getenv("NPU_DEVICE") else "mujoco"


def _warn_fallback(exc):
    warnings.warn(f"T4 failed ({exc}), switching to CPU MuJoCo", RuntimeWarning)
    if marker := os.getenv("STEWARD_RENDER_FAILURE_FILE"):
        Path(marker).write_text(type(exc).__name__, encoding="utf-8")


class _AutoCamera:
    """Retry a failed capture once on the same model, with the same camera and output mode."""

    def __init__(self, renderer, native):
        self.current = renderer
        self.native = native
        self.mode = None
        self.view = None

    def __getattr__(self, name):
        return getattr(self.current, name)

    def update_scene(self, *args, **kwargs):
        self.view = args, kwargs
        self.current.update_scene(*args, **kwargs)

    def enable_depth_rendering(self):
        self.current.enable_depth_rendering()
        self.mode = "depth"

    def disable_depth_rendering(self):
        self.current.disable_depth_rendering()
        self.mode = None

    def enable_segmentation_rendering(self):
        self.current.enable_segmentation_rendering()
        self.mode = "segmentation"

    def disable_segmentation_rendering(self):
        self.current.disable_segmentation_rendering()
        self.mode = None

    def render(self, **kwargs):
        if self.native is None or self.view is None:
            return self.current.render(**kwargs)
        try:
            return self.current.render(**kwargs)
        except (ImportError, OSError, RuntimeError, MemoryError, EOFError) as exc:
            _warn_fallback(exc)
            flags = self.current.scene.flags.copy()
            self.current.close()
            self.current = self.native()
            self.native = None
            args, options = self.view
            self.current.update_scene(*args, **options)
            self.current.scene.flags[:] = flags
            if self.mode:
                getattr(self.current, f"enable_{self.mode}_rendering")()
            return self.current.render(**kwargs)


def world_renderer(model: mujoco.MjModel, height: int, width: int, *, scene: SceneState | None):
    """Use one backend for the camera's RGB, depth and instance IDs."""
    backend = world_backend()
    if backend == "mujoco":
        return mujoco.Renderer(model, height, width)
    if backend not in {"npu_hybrid", "npu_tex", "npu_dynamic", "t4"}:
        raise ValueError(f"Unknown STEWARD_RENDER_BACKEND {backend!r}")
    device = os.environ.get("NPU_DEVICE", "")
    if not device.isdecimal():
        raise ValueError(f"NPU_DEVICE must name one physical NPU card index for {backend}")

    try:
        if backend in ("npu_tex", "t4"):
            fallback = backend == "t4" and os.getenv("STEWARD_RENDER_FALLBACK") == "cpu"

            def native():
                return mujoco.Renderer(model, height, width)

            try:
                from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

                if backend == "npu_tex":
                    return TexNpuRenderer(model, height, width)
                renderer = TexNpuRenderer(model, height, width, t4=True)
            except (ImportError, RuntimeError, OSError, MemoryError) as exc:
                if not fallback:
                    raise
                _warn_fallback(exc)
                return native()
            return _AutoCamera(renderer, native) if fallback else renderer
        if backend == "npu_dynamic":
            from steward_npu.renderer.dynamic_renderer import DynamicNpuRenderer

            return DynamicNpuRenderer(model, height, width)
        from steward_npu.renderer_hybrid import HybridNpuRenderer

        return HybridNpuRenderer(model, height, width)
    except ModuleNotFoundError as exc:
        if exc.name != "steward_npu":
            raise
        raise RuntimeError(
            f"{backend} requires steward-npu. Install the npu package or set STEWARD_RENDER_BACKEND=mujoco."
        ) from exc
