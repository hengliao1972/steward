"""Batched visible-only deferred PBR shader for Ascend NPU (SAPIEN 3 / USD).

Ascend 910B3 Da Vinci micro-architecture optimizations:
  1. Visible-only vertex transform with Vector-core 3x3 math (avoids Cube 16x16
     ``FRACTAL_NZ`` padding on ``(N, 3, 3)`` batched matmuls).
  2. 32-byte-aligned packed tables + ``index_select`` everywhere (avoids slow
     ``aclnnIndex`` 1D/2D advanced indexing which costs 8-24 ms per call on NPU).
  3. Sparse-pixel compaction for texture sampling (in RoboTwin scenes only ~3-5%
     of pixels carry albedo/roughness/metallic/normal textures).
  4. On-device depth bitcast (``.to(int32).view(float32)``) & analytic dual-vector
     screen-space UV derivatives (exact perspective differential, 1 pass vs 4x ``bary``).
  5. Shared device geometry from T2 ``Renderer.scene`` (zero duplicate HBM/IO).
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any
import warnings

import numpy as np
import torch
import torch.nn.functional as F

INT32_MAX = np.iinfo(np.int32).max
MAX_PBR_LIGHTS = 16
MUJOCO_GOURAUD = 128  # mat_f[18] holds normalized shininess, light[20:23] specular RGB.
MUJOCO_MODULATE = 64
MUJOCO_LIGHTS = 32  # Extended rows require matching host tiling and vector kernels.


def status_check_enabled():
    """Whether the fused shader checks device error counters before returning."""
    return os.environ.get("STEWARD_NPU_PBR_CHECK_STATUS", "1") not in ("", "0", "false", "False")


def _pack_mujoco_light(row, light):
    """Append the fixed-function spotlight parameters to a positional light."""
    direction = np.asarray(light["direction_world"], np.float32)
    coeff = np.asarray(light["mujoco_attenuation"], np.float32)
    ambient = np.asarray(light["ambient"], np.float32)
    angle, power = float(light["cutoff_deg"]), float(light["exponent"])
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (direction, coeff, ambient))
            or np.any(coeff < 0) or not np.any(coeff > 0) or not (0 <= angle <= 90 or angle == 180)
            or not 0 <= power <= 128):
        raise ValueError("Invalid MuJoCo light parameters")
    norm = np.linalg.norm(direction)
    if angle != 180 and (norm == 0 or not np.isfinite(norm)):
        raise ValueError("Invalid spotlight direction")
    row[3] = 2
    row[7] = power
    row[8:11] = direction / norm if angle != 180 else 0
    row[11] = -1 if angle == 180 else (0 if angle == 90 else math.cos(math.radians(angle)))
    row[12:15] = coeff
    row[16:19] = ambient


def _mujoco_falloff(row, ld, distance):
    """ld points from the surface to the light. A cutoff of 180 degrees disables the cone."""
    att = (row[12] + distance * (row[13] + distance * row[14])).clamp_min(1e-12).reciprocal()
    cosine = -(ld * row[8:11]).sum(1, keepdim=True)
    cone = torch.where(cosine >= row[11], cosine.clamp(0, 1).pow(row[7]), 0.0)
    return torch.where(row[11] < 0, att, att * cone)


def _check_npu_budget(device: torch.device, additional: int, operation: str) -> None:
    limit_mb = int(os.environ.get("STEWARD_NPU_HBM_BUDGET_MB", "7680"))
    if limit_mb <= 0:
        raise ValueError("STEWARD_NPU_HBM_BUDGET_MB must be positive")
    needed = torch.npu.memory_allocated(device) + additional
    if needed > limit_mb * 1024**2:
        raise MemoryError(f"{operation} needs an estimated {needed / 1024**2:.1f} MiB, above the {limit_mb} MiB HBM budget")


class _AclCleanupError(RuntimeError):
    """ACL resources could not be safely released."""


class _PbrStreamWorkspace:
    def __init__(self, device: torch.device, stream: torch.npu.Stream) -> None:
        self.device = device
        self.stream = stream
        self.buffer: torch.Tensor | None = None

    def address(self, size: int) -> int | None:
        if not size:
            return None
        if self.buffer is None or self.buffer.numel() < size:
            if self.buffer is not None:
                self.stream.synchronize()
                self.buffer = None
            with torch.npu.stream(self.stream):
                _check_npu_budget(self.device, size, "PBR workspace")
                self.buffer = torch.empty(size, dtype=torch.uint8, device=self.device)
        return self.buffer.data_ptr()


class _PbrAclRunner:
    """Persistent ACLNN binding + staged device buffers for ``SapienBatchPbrShade``."""

    def __init__(
        self,
        shader: DeferredPBRShader,
        lib: ctypes.CDLL,
        nnopbase: ctypes.CDLL,
        workspace: _PbrStreamWorkspace,
        *,
        views: int,
        H: int,
        W: int,
        k_ent: int,
        s_eff: int,
        s_light_eff: int,
        bias_bits: int,
        strength_bits: int,
        k_batch: tuple[tuple[float, float, float, float], ...],
    ) -> None:
        self.device = shader.dev
        self.workspace = workspace
        self.stream = workspace.stream
        ptr = ctypes.c_void_p
        dim_ptr = ctypes.POINTER(ctypes.c_int64)
        self._destroy = nnopbase.aclDestroyTensor
        self._destroy.argtypes = [ptr]
        self._destroy.restype = ctypes.c_int32
        self._create = nnopbase.aclCreateTensor
        self._create.argtypes = [
            dim_ptr, ctypes.c_uint64, ctypes.c_int32, dim_ptr, ctypes.c_int64,
            ctypes.c_int32, dim_ptr, ctypes.c_uint64, ptr,
        ]
        self._create.restype = ptr
        self._nnopbase = nnopbase
        self._get_ws = lib.aclnnSapienBatchPbrShadeGetWorkspaceSize
        self._exec = lib.aclnnSapienBatchPbrShade

        self.views = views
        self.H = H
        self.W = W
        self.pixels = H * W
        self.pixel_pitch = ((self.pixels + 7) // 8) * 8
        self.blocks = (self.pixels + 63) // 64
        self.rgb_elements = 3 * self.pixels
        self.rgb_pitch = ((self.rgb_elements + 31) // 32) * 32
        self.s_eff = s_eff
        self._k_batch: tuple[tuple[float, float, float, float], ...] | None = None

        inputs = views * (12 * self.pixel_pitch + 96) + 64 * k_ent
        if s_eff > 0:
            inputs += 4 * s_eff**2 + 64
        outputs = views * (self.rgb_pitch + 4 * self.pixel_pitch + 64 * self.blocks + 7 * self.pixels)
        _check_npu_budget(self.device, inputs + outputs, "PBR batch")

        f32 = torch.float32
        self._in_tri = torch.full((views, self.pixel_pitch), INT32_MAX, device=self.device, dtype=torch.int32)
        self._in_depth = torch.zeros((views, self.pixel_pitch), device=self.device, dtype=torch.int64)
        self._in_poses = torch.empty((k_ent, 16), device=self.device, dtype=f32)
        self._in_wfc = torch.empty((views, 16), device=self.device, dtype=f32)
        self._in_cams = torch.empty((views, 8), device=self.device, dtype=f32)
        self._set_cameras(k_batch)

        if s_eff > 0:
            self._in_shadow = torch.empty((s_eff, s_eff), device=self.device, dtype=f32)
            self._in_lvp = torch.empty((16,), device=self.device, dtype=f32)
        else:
            self._in_shadow = shader._dummy_shadow_map
            self._in_lvp = shader._dummy_light_vp

        self._out_rgb = torch.empty((views, self.rgb_pitch), device=self.device, dtype=torch.uint8)
        self._out_depth = torch.empty((views, self.pixel_pitch), device=self.device, dtype=f32)
        self._out_shade_st = torch.empty((views, self.blocks, 8), device=self.device, dtype=torch.int32)
        self._out_sample_st = torch.empty((views, self.blocks, 8), device=self.device, dtype=torch.int32)

        te_t = shader.te if (shader.has_e and shader.te is not None) else shader._dummy_te
        inputs = (
            self._in_tri, self._in_depth, shader.V4, shader.mat_f, shader.tri_meta,
            te_t, shader.buf4, shader.mip_meta, self._in_poses, self._in_wfc,
            self._in_cams, shader.lights_tensor, shader.ambient4, self._in_shadow, self._in_lvp,
        )
        outputs = (self._out_rgb, self._out_depth, self._out_shade_st, self._out_sample_st)
        attrs = (
            self.pixels, W, H, self.pixel_pitch, self.blocks,
            int(shader.V4.shape[0]), shader.num_tris, k_ent,
            shader.ntex, shader.max_levels, int(shader.buf4.shape[0]),
            self.rgb_pitch, views, shader.num_lights, shader.feature_flags,
            s_eff, s_light_eff, int(bias_bits), int(strength_bits),
        )

        self._descriptors: dict[int, tuple[Any, torch.Tensor]] = {}
        try:
            in_desc = tuple(self._describe(t) for t in inputs)
            out_desc = tuple(self._describe(t) for t in outputs)
            c_attrs = tuple(ctypes.c_int64(int(a)) for a in attrs)
            self._get_ws.argtypes = (
                [ptr] * len(inputs) + [ctypes.c_int64] * len(attrs) + [ptr] * len(outputs)
                + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ptr)]
            )
            self._get_ws.restype = ctypes.c_int32
            self._exec.argtypes = [ptr, ctypes.c_uint64, ptr, ptr]
            self._exec.restype = ctypes.c_int32
            self._ws_size = ctypes.c_uint64()
            self._executor = ptr()
            self._args = (*in_desc, *c_attrs, *out_desc, ctypes.byref(self._ws_size), ctypes.byref(self._executor))
        except BaseException:
            self.close()
            raise

    def _set_cameras(self, k_batch: tuple[tuple[float, float, float, float], ...]) -> None:
        if k_batch == self._k_batch:
            return
        cam_rows = torch.tensor(
            [[fx, fy, cx, cy, 0.0, 0.0, float(self.W), float(self.H)] for fx, fy, cx, cy in k_batch],
            device=self.device,
            dtype=torch.float32,
        )
        self._in_cams.copy_(cam_rows)
        self._k_batch = k_batch

    def _describe(self, tensor: torch.Tensor):
        key = id(tensor)
        reg = self._descriptors.get(key)
        if reg is not None:
            return reg[0]
        rank = tensor.ndim
        dims = (ctypes.c_int64 * rank)(*tensor.shape)
        strides = (ctypes.c_int64 * rank)(*tensor.stride())
        dtype = {torch.float32: 0, torch.int8: 2, torch.uint8: 4, torch.int32: 3, torch.int64: 9}[tensor.dtype]
        desc = self._create(dims, rank, dtype, strides, 0, 2, dims, rank, tensor.data_ptr())
        if not desc:
            raise RuntimeError("aclCreateTensor failed for SapienBatchPbrShade")
        self._descriptors[key] = (desc, tensor)
        return desc

    def _destroy_pending_executor(self) -> None:
        destroy = getattr(self._nnopbase, "aclDestroyAclOpExecutor", None)
        if destroy is not None:
            # CANN's explicit destroy API expects an executor in the reusable state.
            repeatable = getattr(self._nnopbase, "aclSetAclOpExecutorRepeatable", None)
            if repeatable is not None:
                repeatable.argtypes = [ctypes.c_void_p]
                repeatable.restype = ctypes.c_int32
                status = repeatable(self._executor)
                if status:
                    raise _AclCleanupError(f"Preparing the unused ACL executor for cleanup returned {status}")
        else:
            destroy = getattr(self._nnopbase, "aclDestroyOpExecutor", None)
        if destroy is None:
            raise _AclCleanupError("CANN does not export an ACL executor destroy function")
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = ctypes.c_int32
        status = destroy(self._executor)
        if status:
            raise _AclCleanupError(f"ACL executor cleanup returned {status}")
        self._executor.value = None

    def run(
        self,
        tri_i32: torch.Tensor,
        depth_i64: torch.Tensor,
        poses16: torch.Tensor,
        wfc16: torch.Tensor,
        k_batch: tuple[tuple[float, float, float, float], ...],
        shadow_map: torch.Tensor | None,
        light_vp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.npu.stream(self.stream):
            self._in_tri[:, :self.pixels].copy_(tri_i32)
            self._in_depth[:, :self.pixels].copy_(depth_i64)
            self._in_poses.copy_(poses16)
            self._in_wfc.copy_(wfc16)
            self._set_cameras(k_batch)
            if self.s_eff > 0 and shadow_map is not None and light_vp is not None:
                self._in_shadow.copy_(shadow_map)
                self._in_lvp.copy_(light_vp.reshape(16))

            status = self._get_ws(*self._args)
            if status:
                self._executor.value = None
                raise RuntimeError(f"SapienBatchPbrShade GetWorkspaceSize returned {status}")
            ws_size = self._ws_size.value
            try:
                ws_addr = self.workspace.address(ws_size)
            except BaseException:
                if self._executor.value:
                    self._destroy_pending_executor()
                raise

            # The second phase consumes the normal ACLNN executor.
            try:
                status = self._exec(ws_addr, ws_size, self._executor, self.stream.npu_stream)
            finally:
                self._executor.value = None
            if status:
                raise RuntimeError(f"SapienBatchPbrShade launch returned {status}")

            rgb = self._out_rgb[:, :self.rgb_elements].reshape(self.views, self.H, self.W, 3).clone()
            depth = self._out_depth[:, :self.pixels].reshape(self.views, self.H, self.W).clone()
            return rgb, depth

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not self._descriptors:
            return
        self.stream.synchronize()
        for key, (handle, _) in tuple(self._descriptors.items()):
            status = self._destroy(handle)
            if status:
                raise _AclCleanupError(f"aclDestroyTensor returned {status} for SapienBatchPbrShade")
            del self._descriptors[key]


def build_directional_shadow_camera(
    direction_world: np.ndarray | list[float] | tuple[float, float, float],
    center: np.ndarray | list[float] | tuple[float, float, float],
    half_extent: float = 1.8,
    shadow_size: int = 1024,
    distance_factor: float = 50.0,
) -> tuple[np.ndarray, tuple[float, float, float, float], float, np.ndarray]:
    """Construct a virtual narrow-FOV directional light camera for T2 depth-only shadow pass.

    Returns ``(Twc_L (4,4) f64, K_tuple (fx, fy, cx, cy), near_m, light_vp (4,4) f32)``
    where ``clip = [Xw, Yw, Zw, 1] @ light_vp.T`` yields ``(sx*w, sy*w, z_light_m, w)``.
    """
    z_axis = np.asarray(direction_world, dtype=np.float64).reshape(3)
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-8:
        z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        z_axis = z_axis / z_norm
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(z_axis[1]) < 0.99 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_hint, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)

    half_ext = max(float(half_extent), 0.25)
    dist = float(distance_factor) * half_ext
    ctr = np.asarray(center, dtype=np.float64).reshape(3)
    eye = ctr - z_axis * dist

    R_wc = np.column_stack((x_axis, y_axis, z_axis))
    Twc_L = np.eye(4, dtype=np.float64)
    Twc_L[:3, :3] = R_wc
    Twc_L[:3, 3] = eye

    S = float(shadow_size)
    cx = cy = 0.5 * S
    fx = fy = (0.5 * S) * dist / half_ext
    near = max(0.01, dist - 4.0 * half_ext)

    w2c_L = np.eye(4, dtype=np.float64)
    w2c_L[:3, :3] = R_wc.T
    w2c_L[:3, 3] = -(R_wc.T @ eye)
    K_pix = np.array(
        [
            [fx, 0.0, cx, 0.0],
            [0.0, fy, cy, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    light_vp = (K_pix @ w2c_L).astype(np.float32)
    return Twc_L, (float(fx), float(fy), float(cx), float(cy)), float(near), light_vp


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_device(arr: np.ndarray, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    a = np.ascontiguousarray(arr)
    if dtype is not None:
        return torch.as_tensor(a, device=device, dtype=dtype)
    return torch.as_tensor(a, device=device)


def _mip_sizes(height, width, area):
    """Enumerate exactly the levels written to the aligned texture atlas."""
    if height <= 0 or width <= 0:
        raise ValueError("Texture dimensions must be positive")
    for _ in range(12):
        yield height, width
        if max(height, width) == 1 or (not area and (height % 2 or width % 2)):
            break
        height, width = max(1, height // 2), max(1, width // 2)


def _texture_atlas(tp, metadata, device, area):
    """Allocate the final atlas once. Only one texture's conversion buffers are live at a time."""
    sizes = []
    for i, meta in enumerate(metadata):
        shape = meta.get("shape") or tp[f"tex_{i}"].shape
        levels = list(_mip_sizes(*shape[:2], area))
        if not area and os.getenv("SAPIEN3_NPU_RASTER") == "1":
            levels = levels[:max(1, int(meta.get("mips", 1) or 1))]
        sizes.append(levels)
    pixels = sum(h * w for levels in sizes for h, w in levels)
    if device.type == "npu":
        _check_npu_budget(device, 16 * pixels, "PBR texture atlas")
    atlas = torch.empty((pixels, 4), dtype=torch.float32, device=device)
    offset = 0
    offsets = []
    for i, levels in enumerate(sizes):
        img = tp[f"tex_{i}"]
        if img.shape[:2] != levels[0]:
            raise ValueError(f"Texture {i} dimensions differ from the scene metadata")
        if device.type == "npu":
            _check_npu_budget(device, 64 * img.size, "PBR texture conversion")
        x = _to_device(img.astype(np.float32), device, torch.float32).div_(255.0)
        if x.ndim == 2:
            x = x[..., None]
        if x.shape[2] == 1:
            x = x.repeat(1, 1, 3)
        elif x.shape[2] == 2:
            x = torch.cat((x, x[..., :1]), dim=2)
        x = x[..., :3]
        if metadata[i].get("srgb", True):
            x = _srgb_to_linear(x)
        row = []
        for level, (h, w) in enumerate(levels):
            if level:
                image = x.permute(2, 0, 1)[None]
                if image.shape[2] % 2 or image.shape[3] % 2:
                    reduced = F.interpolate(image.cpu(), size=(h, w), mode="area").to(device)
                else:
                    reduced = F.avg_pool2d(image, 2)
                x = reduced[0].permute(1, 2, 0)
                del image, reduced
            row.append(offset)
            # A contiguous four-channel copy avoids strided writes to the full device atlas.
            atlas[offset:offset + h * w].copy_(F.pad(x.reshape(-1, 3), (0, 1)))
            offset += h * w
        offsets.append(row)
        del x
    return atlas, offsets, [[h for h, _ in a] for a in sizes], [[w for _, w in a] for a in sizes]


def _tri3_mat3(V_tri: torch.Tensor, R_T: torch.Tensor) -> torch.Tensor:
    """Vector-core ``(N, 3, 3) @ (N, 3, 3)`` avoiding Ascend Cube 16x16 FRACTAL_NZ padding."""
    return (
        V_tri[:, :, 0:1] * R_T[:, 0:1, :]
        + V_tri[:, :, 1:2] * R_T[:, 1:2, :]
        + V_tri[:, :, 2:3] * R_T[:, 2:3, :]
    )


def _mat3_vec3(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Vector-core ``(N, 3, 3) @ (N, 3)`` avoiding Ascend Cube 16x16 FRACTAL_NZ padding."""
    return (
        R[:, :, 0] * v[:, 0:1]
        + R[:, :, 1] * v[:, 1:2]
        + R[:, :, 2] * v[:, 2:3]
    )


def _vec3_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Vector-core 3D cross product ``(N, 3) x (N, 3)``."""
    return torch.stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ),
        dim=1,
    )


class DeferredPBRShader:
    """Deferred GGX PBR shader tuned for Ascend 910B3 (also runs on CPU/CUDA)."""

    def __init__(
        self,
        pack_path: Path | None,
        scene_dir: Path,
        device: torch.device | str,
        *,
        shared_geometry: dict[str, torch.Tensor] | None = None,
        host_scene=None,
        sparse_texture_eval: bool = True,
        mujoco_modulate: bool = False,
        mujoco_gouraud: bool = False,
        vendor: Path | str | None = None,
        cann_path: Path | str | None = None,
    ) -> None:
        self.dev = torch.device(device)
        self.sparse_texture_eval = bool(sparse_texture_eval)
        self._vendor_path = Path(vendor) if vendor is not None else None
        self._cann_path = Path(cann_path) if cann_path is not None else None
        self._force_torch = os.environ.get("STEWARD_NPU_PBR_BACKEND", "").strip().lower() == "torch"
        self._acl_lock = threading.RLock()
        self._acl_lib: ctypes.CDLL | None = None
        self._acl_nnopbase: ctypes.CDLL | None = None
        self._acl_workspaces: dict[int, _PbrStreamWorkspace] = {}
        self.ascendc_batches = 0
        self._acl_runners: OrderedDict[tuple[Any, ...], _PbrAclRunner] = OrderedDict()
        self._acl_probe_done = False
        f32 = torch.float32

        if shared_geometry is not None:
            V_raw = shared_geometry["V"].to(device=self.dev, dtype=f32)
            F_raw = shared_geometry["Fg"].to(device=self.dev, dtype=torch.long)
            vobj_raw = shared_geometry["vobj"].to(device=self.dev, dtype=torch.long)
            if "tri_obj" in shared_geometry:
                tobj_raw = shared_geometry["tri_obj"].to(device=self.dev, dtype=torch.long)
            else:
                tobj_raw = vobj_raw.index_select(0, F_raw[:, 0])
        else:
            if pack_path is None:
                raise ValueError("Either pack_path or shared_geometry must be provided")
            with np.load(pack_path, allow_pickle=False) as pk:
                V_raw = _to_device(pk["V"].astype(np.float32), self.dev, f32)
                F_raw = _to_device(pk["F"].astype(np.int64), self.dev, torch.long)
                vobj_raw = _to_device(pk["vobj"].astype(np.int64), self.dev, torch.long)
                tobj_raw = _to_device(pk["tri_obj"].astype(np.int64), self.dev, torch.long)

        self.overlaps = []
        aliases = []
        self.num_tris = int(F_raw.shape[0])
        # Pad vertex table to width=4 (16-byte aligned) for fast NPU index_select
        self.V4 = torch.cat(
            (V_raw, torch.zeros((V_raw.shape[0], 1), device=self.dev, dtype=f32)), dim=1
        ).contiguous()
        self.V = V_raw
        self.F = F_raw
        self.vobj = vobj_raw
        self.tobj = tobj_raw

        def archive(name):
            if host_scene is not None:
                from contextlib import nullcontext

                return nullcontext(host_scene[2][name].result())
            return np.load(scene_dir / name, allow_pickle=False)

        with archive("lit_extra.npz") as extra:
            cn_np = extra["cn"].astype(np.float32, copy=False).reshape(self.num_tris, 9)
        with archive("template.npz") as tp:
            base_np = tp["base"][:, :3].astype(np.float32, copy=False)
            uv_np = tp["uv"].astype(np.float32, copy=False).reshape(self.num_tris, 6)
            tb_np = tp["tb"].astype(np.int32, copy=False)
            tmpl = json.loads((scene_dir / "template.json").read_text())
            tex_meta = tmpl.get("textures", [])
            if host_scene is not None:
                from collections import ChainMap
                from .sapien_planes import apply_decals

                pack, entities, _, staged = host_scene
                mat_f_np, blocks = staged.result()
                for block in blocks:
                    block.result()
                # Decals update the packed UVs after all concurrent readers have finished.
                uv_np = mat_f_np[:, 3:9]
                overlays = apply_decals((pack["V"], pack["F"]), entities, tex_meta,
                                        tb_np, uv_np, base_np, cn_np, tp, self.overlaps, extra, aliases)
                if overlays:
                    tp = ChainMap(overlays, tp)
            self.ntex = len(tex_meta)
            self.max_levels = 1
            if self.ntex > 0:
                self.buf4, loff, lh, lw = _texture_atlas(tp, tex_meta, self.dev, area=mujoco_gouraud)
                nlev = [len(row) for row in loff]
                engmips = [max(1, int(meta.get("mips", 1) or 1)) for meta in tex_meta]
                self.max_levels = max(nlev)
                pad_np = lambda rows: np.array([r + [r[-1]] * (self.max_levels - len(r)) for r in rows], np.int64)
                loff_a, lh_a, lw_a = pad_np(loff), pad_np(lh), pad_np(lw)
                maxl_np = np.minimum(np.array(nlev, np.int64), np.array(engmips, np.int64))
                maxl_col = np.repeat(maxl_np, self.max_levels)
                # Pack (lh, lw, loff, maxl) into 1D 32-byte aligned (ntex*L, 4) int64 table
                mip_meta = np.stack(
                    (lh_a.reshape(-1), lw_a.reshape(-1), loff_a.reshape(-1), maxl_col),
                    axis=1,
                )
                self.mip_meta = _to_device(mip_meta, self.dev, torch.long)
                self.mip_meta0 = _to_device(
                    np.stack((lh_a[:, 0], lw_a[:, 0], loff_a[:, 0], maxl_np), axis=1),
                    self.dev,
                    torch.long,
                )
                self.maxl_lut = _to_device(maxl_np, self.dev, torch.long)
                self.tex_size0_f = _to_device(
                    np.stack((lw_a[:, 0].astype(np.float32), lh_a[:, 0].astype(np.float32)), axis=1),
                    self.dev,
                    f32,
                )
            else:
                self.buf4 = torch.zeros((8, 4), device=self.dev, dtype=f32)
                self.mip_meta = torch.zeros((1, 4), device=self.dev, dtype=torch.long)
                self.mip_meta0 = self.mip_meta
                self.maxl_lut = torch.ones((1,), device=self.dev, dtype=torch.long)
                self.tex_size0_f = torch.ones((1, 2), device=self.dev, dtype=f32)

        with archive("lit_extra.npz") as ex:
            tr_np = ex["tr"].astype(np.int32, copy=False)
            tm_np = ex["tm"].astype(np.int32, copy=False)
            tn_np = ex["tn"].astype(np.int32, copy=False)
            te_np = ex["te"].astype(np.int32, copy=False)
            rough_np = ex["rough"].astype(np.float32, copy=False).reshape(self.num_tris, 1)
            metal_np = ex["metal"].astype(np.float32, copy=False).reshape(self.num_tris, 1)
            spec_np = ex["spec"].astype(np.float32, copy=False).reshape(self.num_tris, 1)
            emis_np = ex["emis"].astype(np.float32, copy=False).reshape(self.num_tris, 3)

            self.frame_count = 0
            if os.getenv("SAPIEN3_NPU_RASTER") == "1" and "corner_ids" in ex:
                ids, axes = ex["corner_ids"], ex["corner_axes"]
                count = len(ids)
                if (not count or ids.shape != (count,) or axes.shape != (count, 3, 2, 3)
                        or ids.min() < 0 or ids.max() >= self.num_tris or np.any(np.diff(ids) <= 0)
                        or not np.isfinite(axes).all() or (tn_np[ids] < 0).any()
                        or (tn_np[ids] >= self.ntex).any() or (count + 1) * self.ntex > 2**31):
                    raise ValueError("Invalid SAPIEN corner frames")
                self.frame_count = count
                tn_np = tn_np.copy()
                tn_np[ids] += self.ntex * np.arange(count, 0, -1, dtype=np.int32)
                padded = np.pad(axes, ((0, 0), (0, 0), (0, 0), (0, 1))).reshape(-1, 4)
                self.V4 = torch.cat((self.V4, _to_device(padded, self.dev, f32)))

        self.has_b = self.ntex > 0 and bool((tb_np >= 0).any())
        self.has_r = self.ntex > 0 and bool((tr_np >= 0).any())
        self.has_m = self.ntex > 0 and bool((tm_np >= 0).any())
        self.has_n = self.ntex > 0 and bool((tn_np >= 0).any())
        self.has_e = self.ntex > 0 and bool((te_np >= 0).any())

        # Pack ALL 24 per-triangle float attributes into ONE 32-byte-aligned (num_tris, 24) tensor:
        #   [0:3]=base, [3:9]=uv(3x2), [9:18]=cn(3x3), [18]=rough, [19]=metal, [20]=spec, [21:24]=emis
        if host_scene is None:
            mat_f_np = np.concatenate((base_np, uv_np, cn_np, rough_np, metal_np, spec_np, emis_np), axis=1)
        if aliases:
            # Append shader-only materials. The renderer's face table and instance IDs stay fixed.
            src = np.concatenate([ids for ids, slot in aliases])
            slots = np.concatenate([np.full(len(ids), slot, np.int32) for ids, slot in aliases])
            mat_f_np = np.concatenate((mat_f_np, mat_f_np[src]))
            te_np = np.concatenate((te_np, te_np[src]))
        self.mat_f = _to_device(mat_f_np, self.dev, f32)
        del mat_f_np

        # Pack (F0, F1, F2, tobj, tb, tr, tm, tn) into ONE 32-byte-aligned (num_tris, 8) int32 tensor
        if self.num_tris > 0 and (int(F_raw.max().item()) > INT32_MAX or int(tobj_raw.max().item()) > INT32_MAX):
            raise OverflowError("Vertex or entity index exceeds int32 range in tri_meta")
        tri_i32 = torch.stack(
            (
                F_raw[:, 0].to(torch.int32),
                F_raw[:, 1].to(torch.int32),
                F_raw[:, 2].to(torch.int32),
                tobj_raw.to(torch.int32),
                _to_device(tb_np, self.dev, torch.int32),
                _to_device(tr_np, self.dev, torch.int32),
                _to_device(tm_np, self.dev, torch.int32),
                _to_device(tn_np, self.dev, torch.int32),
            ),
            dim=1,
        ).contiguous()
        if aliases:
            extra_rows = tri_i32.index_select(0, _to_device(src, self.dev, torch.long))
            extra_rows[:, 4] = _to_device(slots, self.dev, torch.int32)
            tri_i32 = torch.cat((tri_i32, extra_rows))
            self.num_tris = len(tri_i32)
        self.tri_meta = tri_i32
        self.te = _to_device(te_np, self.dev, torch.int32) if self.has_e else None

        lj = json.loads((scene_dir / "lights.json").read_text())
        amb_np = np.array((lj.get("ambient") or [0.0, 0.0, 0.0])[:3], np.float32)
        self.ambient = _to_device(amb_np, self.dev, f32)
        self.ambient4 = _to_device(np.array([amb_np[0], amb_np[1], amb_np[2], 0.0], np.float32), self.dev, f32)
        self.lights: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        if mujoco_gouraud and (self.has_r or self.has_m or self.has_n or self.has_e):
            raise ValueError("MuJoCo Gouraud supports only albedo textures")
        extended = mujoco_gouraud or any("mujoco_attenuation" in light for light in lj.get("lights", []))
        lights_packed = np.zeros((MAX_PBR_LIGHTS, 24 if extended else 8), dtype=np.float32)
        self.primary_shadow_light_idx: int = -1
        self.primary_shadow_dir_world: np.ndarray | None = None
        self.primary_shadow_half_size: float = 0.0
        first_dir_idx = -1
        first_dir_vec: np.ndarray | None = None
        first_dir_half = 0.0
        for lg in lj.get("lights", []):
            if len(self.lights) >= MAX_PBR_LIGHTS:
                break
            ltype = str(lg.get("type", ""))
            col_np = np.array(lg["color"][:3], np.float32)
            col = _to_device(col_np, self.dev, f32)
            idx_l = len(self.lights)
            if mujoco_gouraud:
                specular = np.asarray(lg["mujoco_specular"], np.float32)
                if specular.shape != (3,) or not np.isfinite(specular).all():
                    raise ValueError("Invalid MuJoCo light specular RGB")
                if "Directional" not in ltype and "mujoco_attenuation" not in lg:
                    raise ValueError("Missing MuJoCo light attenuation")
                lights_packed[idx_l, 20:23] = specular
            if "Directional" in ltype:
                d_raw = np.array(lg["direction_world"][:3], np.float64)
                d_norm = float(np.linalg.norm(d_raw))
                d_unit = (d_raw / d_norm) if d_norm > 1e-8 else np.array([0.0, 0.0, -1.0], np.float64)
                d = _to_device(d_unit.astype(np.float32), self.dev, f32)
                self.lights.append(("dir", col, -d))
                lights_packed[idx_l, 0:3] = col_np
                lights_packed[idx_l, 3] = 0.0
                lights_packed[idx_l, 4:7] = (-d_unit).astype(np.float32)
                if first_dir_idx < 0:
                    first_dir_idx = idx_l
                    first_dir_vec = d_unit.astype(np.float64)
                    first_dir_half = float(lg.get("shadow_half_size", 0.0) or 0.0)
                if self.primary_shadow_light_idx < 0 and bool(lg.get("shadow", False)):
                    self.primary_shadow_light_idx = idx_l
                    self.primary_shadow_dir_world = d_unit.astype(np.float64)
                    self.primary_shadow_half_size = float(lg.get("shadow_half_size", 0.0) or 0.0)
            elif "Point" in ltype or "Spot" in ltype:
                pos_np = np.array(lg["position_world"][:3], np.float32)
                pos = _to_device(pos_np, self.dev, f32)
                local = "mujoco_attenuation" in lg
                self.lights.append(("mujoco" if local else "point", col, pos))
                lights_packed[idx_l, 0:3] = col_np
                lights_packed[idx_l, 3] = 1.0
                lights_packed[idx_l, 4:7] = pos_np
                if local:
                    _pack_mujoco_light(lights_packed[idx_l], lg)
        if self.primary_shadow_light_idx < 0 and first_dir_idx >= 0:
            self.primary_shadow_light_idx = first_dir_idx
            self.primary_shadow_dir_world = first_dir_vec
            self.primary_shadow_half_size = first_dir_half
        self.num_lights = len(self.lights)
        self.lights_tensor = _to_device(lights_packed, self.dev, f32)
        self.feature_flags = (
            (1 if self.has_b else 0)
            | (2 if self.has_r else 0)
            | (4 if self.has_m else 0)
            | (8 if self.has_n else 0)
            | (16 if self.has_e else 0)
            | (MUJOCO_LIGHTS if extended else 0)
            | (MUJOCO_MODULATE if mujoco_modulate or mujoco_gouraud else 0)
            | (MUJOCO_GOURAUD if mujoco_gouraud else 0)
        )
        self._dummy_te = torch.zeros((8,), device=self.dev, dtype=torch.int32)
        self._dummy_shadow_map = torch.zeros((8, 8), device=self.dev, dtype=f32)
        self._dummy_light_vp = torch.zeros((16,), device=self.dev, dtype=f32)

        self._rays_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._view_offsets_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._acl_runtime_failed = False
        self._ensure_acl_backend()
        self._tables_ready = torch.npu.current_stream(self.dev).record_event() if self.dev.type == "npu" else None

    def set_headlight(self, toward_camera: np.ndarray) -> None:
        """Keep the reference and fused headlight direction in sync for a single camera."""
        if not self.lights or self.lights[0][0] != "dir":
            raise ValueError("Expected a directional headlight in slot zero")
        self.lights_tensor[0, 4:7].copy_(torch.from_numpy(np.ascontiguousarray(toward_camera, dtype=np.float32)))
        self.lights[0] = ("dir", self.lights[0][1], self.lights_tensor[0, 4:7])

    def _ensure_acl_backend(self) -> bool:
        """Load compiled ``aclnnSapienBatchPbrShade`` bindings when available on NPU."""
        backend = os.environ.get("STEWARD_NPU_PBR_BACKEND", "").strip().lower()
        if self.dev.type != "npu" or self._force_torch or backend == "torch" or self._acl_runtime_failed:
            return False
        if self._acl_lib is not None:
            return True
        if self._acl_probe_done:
            if backend in ("ascendc", "acl"):
                raise RuntimeError("SapienBatchPbrShade AscendC symbol is unavailable in vendor package")
            return False
        self._acl_probe_done = True

        vendor = self._vendor_path
        if vendor is None:
            try:
                from steward_npu.renderer_tex import paths

                vendor = paths.vendor_dir()
            except Exception:
                vendor = None
        cann = self._cann_path or os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
        if vendor is None or not cann:
            if backend in ("ascendc", "acl"):
                raise RuntimeError(f"Cannot resolve vendor ({vendor}) or CANN ({cann}) for SapienBatchPbrShade")
            return False

        if os.getenv("SAPIEN3_NPU_RASTER") == "1":
            record = Path(vendor).parents[2] / "build_record.json"
            if not record.is_file() or not json.loads(record.read_text()).get("sapien3_raster_sha256"):
                raise RuntimeError("SAPIEN3_NPU_RASTER requires an operator built with --sapien3-raster")
        opapi_so = Path(vendor) / "op_api" / "lib" / "libcust_opapi.so"
        nnopbase_so = Path(cann) / "lib64" / "libnnopbase.so"
        if not opapi_so.is_file() or not nnopbase_so.is_file():
            if backend in ("ascendc", "acl"):
                raise RuntimeError(f"Missing ACL libraries: {opapi_so} or {nnopbase_so}")
            return False

        try:
            lib = ctypes.CDLL(str(opapi_so))
            if not (
                hasattr(lib, "aclnnSapienBatchPbrShadeGetWorkspaceSize")
                and hasattr(lib, "aclnnSapienBatchPbrShade")
            ):
                if backend in ("ascendc", "acl"):
                    raise RuntimeError(f"{opapi_so} does not export aclnnSapienBatchPbrShade")
                return False
            nnopbase = ctypes.CDLL(str(nnopbase_so))
        except Exception as exc:
            if backend in ("ascendc", "acl"):
                raise RuntimeError(f"Failed loading SapienBatchPbrShade from {opapi_so}: {exc}") from exc
            return False

        self._acl_lib = lib
        self._acl_nnopbase = nnopbase
        return True

    @property
    def using_ascendc(self) -> bool:
        """Whether ``SapienBatchPbrShade`` AscendC execution is active for this shader."""
        backend = os.environ.get("STEWARD_NPU_PBR_BACKEND", "").strip().lower()
        with self._acl_lock:
            return (
                self.dev.type == "npu"
                and not self._force_torch
                and backend != "torch"
                and self._ensure_acl_backend()
            )

    def close(self) -> None:
        """Release synchronized ACLNN runners and their workspace buffers."""
        with self._acl_lock:
            for key, runner in tuple(self._acl_runners.items()):
                runner.close()
                del self._acl_runners[key]
            for stream_ptr, ws in tuple(self._acl_workspaces.items()):
                ws.stream.synchronize()
                del self._acl_workspaces[stream_ptr]

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _batch_rays(
        self,
        K_batch: tuple[tuple[float, float, float, float], ...],
        H: int,
        W: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stream = torch.npu.current_stream(self.dev) if self.dev.type == "npu" else None
        key = (stream, K_batch, H, W)
        cached = self._rays_cache.get(key)
        if cached is not None:
            return cached
        f32 = torch.float32
        yy, xx = torch.meshgrid(
            torch.arange(H, device=self.dev, dtype=f32),
            torch.arange(W, device=self.dev, dtype=f32),
            indexing="ij",
        )
        xf = xx.reshape(-1) + 0.5
        yf = yy.reshape(-1) + 0.5
        rxs, rys, inv_fxs, inv_fys = [], [], [], []
        hw = H * W
        for fx, fy, cx, cy in K_batch:
            rxs.append((xf - cx) / fx)
            rys.append((yf - cy) / fy)
            inv_fxs.append(torch.full((hw,), 1.0 / fx, device=self.dev, dtype=f32))
            inv_fys.append(torch.full((hw,), 1.0 / fy, device=self.dev, dtype=f32))
        cached = (
            torch.cat(rxs, dim=0),
            torch.cat(rys, dim=0),
            torch.cat(inv_fxs, dim=0),
            torch.cat(inv_fys, dim=0),
        )
        self._rays_cache[key] = cached
        return cached

    def _view_entity_offsets(self, num_views: int, hw: int, num_entities: int) -> torch.Tensor:
        stream = torch.npu.current_stream(self.dev) if self.dev.type == "npu" else None
        key = (stream, num_views, hw, num_entities)
        cached = self._view_offsets_cache.get(key)
        if cached is None:
            cached = (
                torch.arange(num_views, device=self.dev, dtype=torch.long) * num_entities
            ).repeat_interleave(hw)
            self._view_offsets_cache[key] = cached
        return cached

    def _bilin_flat(self, meta_table: torch.Tensor, flat_idx: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        """Fast 1D ``index_select`` bilinear lookup with 16-byte aligned ``buf4``."""
        f32 = torch.float32
        meta = meta_table.index_select(0, flat_idx)
        th = meta[:, 0]
        tw = meta[:, 1]
        to = meta[:, 2]
        u = uv[:, 0] - torch.floor(uv[:, 0])
        v = uv[:, 1] - torch.floor(uv[:, 1])
        x = u * tw.to(f32) - 0.5
        y = v * th.to(f32) - 0.5
        x0 = torch.floor(x)
        y0 = torch.floor(y)
        ax = (x - x0)[:, None]
        ay = (y - y0)[:, None]
        x0i = x0.long()
        y0i = y0.long()
        xa = torch.remainder(x0i, tw)
        xb = torch.remainder(x0i + 1, tw)
        ya = torch.remainder(y0i, th)
        yb = torch.remainder(y0i + 1, th)
        row_a = to + ya * tw
        row_b = to + yb * tw
        b = self.buf4
        c0 = b.index_select(0, row_a + xa)[:, :3] * (1.0 - ax) + b.index_select(0, row_a + xb)[:, :3] * ax
        c1 = b.index_select(0, row_b + xa)[:, :3] * (1.0 - ax) + b.index_select(0, row_b + xb)[:, :3] * ax
        return c0 * (1.0 - ay) + c1 * ay

    def _sample(
        self,
        tt: torch.Tensor,
        uv: torch.Tensor,
        dux: torch.Tensor,
        duy: torch.Tensor,
        maxlev: torch.Tensor,
    ) -> torch.Tensor:
        f32 = torch.float32
        sz0 = self.tex_size0_f.index_select(0, tt)
        tw0 = sz0[:, 0]
        th0 = sz0[:, 1]
        rho = torch.maximum(
            torch.sqrt((dux[:, 0] * tw0) ** 2 + (dux[:, 1] * th0) ** 2),
            torch.sqrt((duy[:, 0] * tw0) ** 2 + (duy[:, 1] * th0) ** 2),
        )
        maxl_f = (maxlev - 1).to(f32)
        lod = torch.minimum(torch.log2(rho.clamp(min=1e-8)).clamp(min=0.0), maxl_f)
        l0 = torch.floor(lod).long()
        l1 = torch.minimum(l0 + 1, maxlev - 1)
        frac = (lod - l0.to(f32))[:, None]
        base_off = tt * self.max_levels
        c0 = self._bilin_flat(self.mip_meta, base_off + l0, uv)
        c1 = self._bilin_flat(self.mip_meta, base_off + l1, uv)
        return c0 * (1.0 - frac) + c1 * frac

    @staticmethod
    def depth_bits_to_float(depth_raw: torch.Tensor) -> torch.Tensor:
        """Convert T2 int64/int32 depth bit patterns to float32 metres directly on device."""
        if depth_raw.is_floating_point():
            return depth_raw.to(torch.float32)
        return depth_raw.to(torch.int32).view(torch.float32)

    @torch.no_grad()
    def _eval_shadow_pcf(
        self,
        Xw: torch.Tensor,
        nw: torch.Tensor,
        light_to_dir: torch.Tensor,
        shadow_map: torch.Tensor,
        light_vp: torch.Tensor,
        *,
        shadow_bias: float = 0.008,
        shadow_strength: float = 1.0,
    ) -> torch.Tensor:
        """Vectorized 3x3 PCF shadow visibility with slope-scaled bias matching ``SapienBatchPbrShade``."""
        f32 = torch.float32
        sm = shadow_map.to(device=self.dev, dtype=f32)
        S = int(sm.shape[0])
        if sm.ndim != 2 or S < 3 or int(sm.shape[1]) != S:
            return torch.ones((Xw.shape[0],), device=self.dev, dtype=f32)
        lvp = light_vp.to(device=self.dev, dtype=f32).reshape(4, 4)
        # clip = light_vp @ [Xw, 1]^T  =>  Xw @ lvp[:, :3].T + lvp[:, 3]
        clip = Xw.matmul(lvp[:, :3].t()) + lvp[:, 3].unsqueeze(0)
        w_clip = clip[:, 3]
        ones = torch.ones_like(w_clip)
        inv_w = 1.0 / torch.where(w_clip > 1e-4, w_clip, ones)
        sx_f = clip[:, 0] * inv_w
        sy_f = clip[:, 1] * inv_w
        z_frag = clip[:, 2]
        ix = torch.floor(sx_f).long()
        iy = torch.floor(sy_f).long()
        in_bounds = (w_clip > 1e-4) & (ix >= 1) & (ix < S - 1) & (iy >= 1) & (iy < S - 1)

        ix_c = ix.clamp(1, S - 2)
        iy_c = iy.clamp(1, S - 2)
        sm_flat = sm.reshape(-1)
        nol_s = (nw * light_to_dir.unsqueeze(0)).sum(1).clamp(0.0, 1.0)
        eff_bias = float(shadow_bias) * (1.0 + 2.5 * (1.0 - nol_s))
        z_cmp = z_frag - eff_bias
        lit_sum = torch.zeros_like(z_frag)
        for dy in (-1, 0, 1):
            row_off = (iy_c + dy) * S
            for dx in (-1, 0, 1):
                z_sm = sm_flat.index_select(0, row_off + (ix_c + dx))
                lit_sum = lit_sum + (z_cmp <= z_sm).to(f32)
        pcf = lit_sum * (1.0 / 9.0)
        vis = torch.where(in_bounds, pcf, ones)
        return 1.0 - float(shadow_strength) * (1.0 - vis)

    @torch.no_grad()
    def _shade_batch_ascendc(
        self,
        zbuf_batch: torch.Tensor,
        tid_batch: torch.Tensor,
        hit_batch: torch.Tensor | None,
        Mi: torch.Tensor,
        Twc_batch: torch.Tensor,
        K_batch: tuple[tuple[float, float, float, float], ...],
        H: int,
        W: int,
        *,
        shadow_map: torch.Tensor | None = None,
        light_vp: torch.Tensor | None = None,
        shadow_light_idx: int | None = None,
        shadow_bias: float = 0.008,
        shadow_strength: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run fused ``SapienBatchPbrShade`` Ascend C++ kernel with persistent ACL bindings."""
        num_views = int(Twc_batch.shape[0])
        hw = H * W
        k_ent = int(Mi.shape[0])

        if zbuf_batch.dtype == torch.int64:
            depth_i64 = zbuf_batch.to(device=self.dev).reshape(num_views, hw)
        elif zbuf_batch.dtype == torch.int32:
            depth_i64 = zbuf_batch.to(device=self.dev, dtype=torch.int64).reshape(num_views, hw)
        else:
            depth_i64 = (
                zbuf_batch.to(device=self.dev, dtype=torch.float32)
                .reshape(num_views, hw)
                .contiguous()
                .view(torch.int32)
                .to(torch.int64)
            )

        tid = tid_batch.to(device=self.dev).reshape(num_views, hw)
        hit = (tid >= 0) & (tid < self.num_tris)
        if hit_batch is not None:
            hit = hit & hit_batch.to(device=self.dev).reshape(num_views, hw).bool()
        tri_i32 = torch.where(hit, tid.to(torch.int32), INT32_MAX)

        poses16 = Mi.to(device=self.dev, dtype=torch.float32).reshape(k_ent, 16)
        wfc16 = Twc_batch.to(device=self.dev, dtype=torch.float32).reshape(num_views, 16)

        shadow_idx = self.primary_shadow_light_idx if shadow_light_idx is None else int(shadow_light_idx)
        use_sh = (
            shadow_map is not None
            and light_vp is not None
            and shadow_map.ndim == 2
            and int(shadow_map.shape[0]) >= 3
            and int(shadow_map.shape[0]) == int(shadow_map.shape[1])
            and 0 <= shadow_idx < self.num_lights
            and self.lights[shadow_idx][0] == "dir"
        )
        if use_sh:
            s_eff = int(shadow_map.shape[0])
            s_light_eff = shadow_idx
            sm_t = shadow_map.to(device=self.dev, dtype=torch.float32)
            lvp_t = light_vp.to(device=self.dev, dtype=torch.float32).reshape(16)
        else:
            s_eff = 0
            s_light_eff = -1
            sm_t = None
            lvp_t = None

        bias_bits = struct.unpack("<I", struct.pack("<f", float(shadow_bias)))[0]
        strength_bits = struct.unpack("<I", struct.pack("<f", float(shadow_strength)))[0]

        stream = torch.npu.current_stream(self.dev)
        stream_ptr = int(stream.npu_stream)
        ws = self._acl_workspaces.get(stream_ptr)
        if ws is None:
            ws = _PbrStreamWorkspace(self.dev, stream)
            self._acl_workspaces[stream_ptr] = ws

        key = (num_views, H, W, k_ent, s_eff, s_light_eff, bias_bits, strength_bits, stream_ptr)
        runner = self._acl_runners.get(key)
        if runner is not None:
            self._acl_runners.move_to_end(key)
        else:
            while len(self._acl_runners) >= 4:
                old_key = next(iter(self._acl_runners))
                old_runner = self._acl_runners[old_key]
                old_runner.close()
                del self._acl_runners[old_key]
                old_stream = old_key[-1]
                if not any(runner_key[-1] == old_stream for runner_key in self._acl_runners):
                    old_workspace = self._acl_workspaces.pop(old_stream)
                    old_workspace.buffer = None
            self._acl_workspaces[stream_ptr] = ws
            runner = _PbrAclRunner(
                self,
                self._acl_lib,
                self._acl_nnopbase,
                ws,
                views=num_views,
                H=H,
                W=W,
                k_ent=k_ent,
                s_eff=s_eff,
                s_light_eff=s_light_eff,
                bias_bits=bias_bits,
                strength_bits=strength_bits,
                k_batch=K_batch,
            )
            self._acl_runners[key] = runner

        rgb, depth = runner.run(tri_i32, depth_i64, poses16, wfc16, K_batch, sm_t, lvp_t)
        if status_check_enabled():
            if self.feature_flags & MUJOCO_MODULATE:
                stream.synchronize()
                sh_err = int(runner._out_shade_st[:, :, 0].sum().item())
                sm_err = int(runner._out_sample_st[:, :, 0].sum().item())
            else:
                status = torch.stack((runner._out_shade_st[:, :, 0].sum(), runner._out_sample_st[:, :, 0].sum()))
                sh_err, sm_err = status.tolist()
            if sh_err:
                raise RuntimeError(f"SapienBatchPbrShade reported shade_err={sh_err}")
            if sm_err:
                raise RuntimeError(f"SapienBatchPbrShade reported sample_err={sm_err}")
        self.ascendc_batches += 1
        return rgb, depth

    def _mujoco_vertices(self, world, normal, eye, base, emission, spec, shininess, weights):
        """GL smooth shading clamps at each vertex, before interpolation and texture modulation."""
        view = F.normalize(eye[:, None] - world, dim=-1)
        rgb = (emission + base * self.ambient4[:3])[:, None].expand_as(world)
        for i, (kind, _, _) in enumerate(self.lights):
            row = self.lights_tensor[i]
            diffuse, light = row[:3], row[4:7]
            if kind == "dir":
                ld, att = light, 1.0
            else:
                delta = light - world
                dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                ld = delta / dist
                att = _mujoco_falloff(row, ld.reshape(-1, 3), dist.reshape(-1, 1)).view(-1, 3, 1)
            ndl = (normal * ld).sum(-1).clamp_min(0)
            ndh = (normal * F.normalize(ld + view, dim=-1)).sum(-1).clamp(0, 1)
            highlight = torch.where(ndl > 0, ndh.pow(128 * shininess[:, None]), 0.) * spec[:, None]
            rgb = rgb + att * (base[:, None] * (row[16:19] + ndl[..., None] * diffuse)
                               + highlight[..., None] * row[20:23])
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        return (rgb.clamp(0, 1) * weights[..., None]).sum(1)

    @torch.no_grad()
    def shade_batch_tensors(
        self,
        zbuf_batch: torch.Tensor,
        tid_batch: torch.Tensor,
        hit_batch: torch.Tensor | None,
        Mi: torch.Tensor,
        Twc_batch: torch.Tensor,
        K_batch: tuple[tuple[float, float, float, float], ...],
        H: int,
        W: int,
        *,
        shadow_map: torch.Tensor | None = None,
        light_vp: torch.Tensor | None = None,
        shadow_light_idx: int | None = None,
        shadow_bias: float = 0.008,
        shadow_strength: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-device batched PBR shading across ``V`` equal-resolution cameras."""
        f32 = torch.float32
        if self.feature_flags & MUJOCO_GOURAUD and shadow_map is not None:
            raise ValueError("MuJoCo Gouraud does not support shadow maps")
        if H <= 0 or W <= 0:
            raise ValueError(f"Expected positive image dimensions, got H={H}, W={W}")
        if Twc_batch.ndim != 3 or tuple(Twc_batch.shape[1:]) != (4, 4):
            raise ValueError(f"Expected Twc_batch shape (V, 4, 4), got {tuple(Twc_batch.shape)}")
        if Mi.ndim != 3 or tuple(Mi.shape[1:]) != (4, 4):
            raise ValueError(f"Expected Mi shape (K, 4, 4), got {tuple(Mi.shape)}")
        num_views = int(Twc_batch.shape[0])
        if num_views <= 0:
            raise ValueError("Expected at least one camera view")
        if len(K_batch) != num_views:
            raise ValueError(f"Expected {num_views} intrinsics entries, got {len(K_batch)}")
        for vi, k_entry in enumerate(K_batch):
            if float(k_entry[0]) == 0.0 or float(k_entry[1]) == 0.0:
                raise ValueError(f"Camera {vi} has zero focal length: {k_entry}")
        hw = H * W
        n_pix = num_views * hw

        if self.num_tris == 0:
            return (
                torch.zeros((num_views, H, W, 3), device=self.dev, dtype=torch.uint8),
                torch.zeros((num_views, H, W), device=self.dev, dtype=f32),
            )

        if self._tables_ready is not None:
            torch.npu.current_stream(self.dev).wait_event(self._tables_ready)
        with self._acl_lock:
            if self.using_ascendc and int(Mi.shape[0]) > 0:
                backend = os.environ.get("STEWARD_NPU_PBR_BACKEND", "").strip().lower()
                try:
                    return self._shade_batch_ascendc(
                        zbuf_batch,
                        tid_batch,
                        hit_batch,
                        Mi,
                        Twc_batch,
                        K_batch,
                        H,
                        W,
                        shadow_map=shadow_map,
                        light_vp=light_vp,
                        shadow_light_idx=shadow_light_idx,
                        shadow_bias=shadow_bias,
                        shadow_strength=shadow_strength,
                    )
                except _AclCleanupError:
                    raise
                except RuntimeError as exc:
                    if backend in ("ascendc", "acl"):
                        raise
                    self._acl_runtime_failed = True
                    self.close()
                    warnings.warn(f"SapienBatchPbrShade switched to PyTorch after: {exc}", RuntimeWarning, stacklevel=2)

        zbuf = self.depth_bits_to_float(zbuf_batch).reshape(n_pix).to(f32)
        tid = tid_batch.reshape(n_pix).long()
        hit = (tid >= 0) & (tid < self.num_tris)
        if hit_batch is not None:
            hit = hit & hit_batch.reshape(n_pix).bool()

        R_obj = Mi[:, :3, :3]  # (K, 3, 3)
        t_obj = Mi[:, :3, 3]   # (K, 3)
        Rwc = Twc_batch[:, :3, :3]  # (V, 3, 3)
        cam_p = Twc_batch[:, :3, 3]  # (V, 3)

        # Pre-compose entity-to-camera transforms for all (V, K_ent) pairs
        num_ent = int(Mi.shape[0])
        R_ec_T = torch.matmul(R_obj.transpose(1, 2).unsqueeze(0), Rwc.unsqueeze(1)).reshape(num_views * num_ent, 3, 3)
        t_ec = torch.bmm(t_obj.unsqueeze(0) - cam_p.unsqueeze(1), Rwc).reshape(num_views * num_ent, 3)
        # Pack (R_ec_T (9), t_ec (3)) into ONE (V*K, 12) table for 1 index_select
        ec_pack = torch.cat((R_ec_T.reshape(-1, 9), t_ec), dim=1).contiguous()

        tc = torch.where(hit, tid, torch.zeros_like(tid))

        # ONE 32-byte-aligned gather for (F0, F1, F2, tobj, tb, tr, tm, tn)
        tmeta = self.tri_meta.index_select(0, tc)
        f0 = tmeta[:, 0].long()
        f1 = tmeta[:, 1].long()
        f2 = tmeta[:, 2].long()
        o = tmeta[:, 3].long()
        eo = self._view_entity_offsets(num_views, hw, num_ent) + o

        # Visible-only vertex gathers via 16-byte-aligned V4.index_select
        v0 = self.V4.index_select(0, f0)[:, :3]
        v1 = self.V4.index_select(0, f1)[:, :3]
        v2 = self.V4.index_select(0, f2)[:, :3]
        V_tri = torch.stack((v0, v1, v2), dim=1)  # (N, 3, 3)

        ec = ec_pack.index_select(0, eo)
        R_ec_pix = ec[:, :9].view(n_pix, 3, 3)
        t_ec_pix = ec[:, 9:12]
        V_cam = _tri3_mat3(V_tri, R_ec_pix) + t_ec_pix.unsqueeze(1)

        pa = V_cam[:, 0]
        e0 = V_cam[:, 1] - pa
        e1 = V_cam[:, 2] - pa
        d00 = (e0 * e0).sum(1)
        d01 = (e0 * e1).sum(1)
        d11 = (e1 * e1).sum(1)
        den = d00 * d11 - d01 * d01
        fine_mesh = self.feature_flags & MUJOCO_GOURAUD or os.getenv("SAPIEN3_NPU_MATERIALS") == "1"
        good = den.abs() > (1e-30 if fine_mesh else 1e-12)
        ones = torch.ones_like(den)
        inv_dens = 1.0 / torch.where(good, den, ones)

        # Dual vectors u1, u2: w1(P) = (P - pa).u1, w2(P) = (P - pa).u2
        u1 = (d11[:, None] * e0 - d01[:, None] * e1) * inv_dens[:, None]
        u2 = (d00[:, None] * e1 - d01[:, None] * e0) * inv_dens[:, None]

        rx, ry, inv_fx, inv_fy = self._batch_rays(K_batch, H, W)
        zz = torch.where(hit, zbuf, ones)
        Pc = torch.stack((rx * zz, ry * zz, zz), dim=1)
        e2 = Pc - pa
        w1 = (e2 * u1).sum(1)
        w2 = (e2 * u2).sum(1)

        third = torch.full_like(den, 1.0 / 3.0)
        c1 = torch.where(good, w1.clamp(0.0, 1.0), third)
        c2 = torch.where(good, w2.clamp(0.0, 1.0), third)
        if self.feature_flags & MUJOCO_GOURAUD:
            # Clamping a negative first weight alone shifts even a constant UV.
            scale = (c1 + c2).clamp_min(1.0)
            c1, c2 = c1 / scale, c2 / scale
        c0 = torch.where(good, (1.0 - c1 - c2).clamp(0.0, 1.0), third)

        # ONE 32-byte-aligned gather for ALL 24 float material/UV/normal attributes!
        mf = self.mat_f.index_select(0, tc)
        base = mf[:, 0:3]
        cuv = mf[:, 3:9].view(n_pix, 3, 2)
        cn = mf[:, 9:18].view(n_pix, 3, 3)
        rough = mf[:, 18]
        metal = mf[:, 19]
        spec = mf[:, 20]
        emis = mf[:, 21:24]

        uv = c0[:, None] * cuv[:, 0] + c1[:, None] * cuv[:, 1] + c2[:, None] * cuv[:, 2]
        alb = base

        if self.ntex > 0:
            if self.has_b:
                tb = tmeta[:, 4].long()
                has_b = (tb >= 0) & hit
                if self.sparse_texture_eval:
                    idx_b = torch.nonzero(has_b, as_tuple=False).squeeze(1)
                    if idx_b.numel() > 0:
                        e0_b = e0.index_select(0, idx_b)
                        e1_b = e1.index_select(0, idx_b)
                        pa_b = pa.index_select(0, idx_b)
                        rx_b = rx.index_select(0, idx_b)
                        ry_b = ry.index_select(0, idx_b)
                        ifx_b = inv_fx.index_select(0, idx_b)
                        ify_b = inv_fy.index_select(0, idx_b)
                        u1_b = u1.index_select(0, idx_b)
                        u2_b = u2.index_select(0, idx_b)
                        cuv_b = cuv.index_select(0, idx_b)
                        ones_b = torch.ones_like(rx_b)
                        gm_b = good.index_select(0, idx_b).to(f32)

                        nrm_b = _vec3_cross(e0_b, e1_b)
                        npa_b = (nrm_b * pa_b).sum(1)
                        dn_p = nrm_b[:, 0] * rx_b + nrm_b[:, 1] * ry_b + nrm_b[:, 2]
                        dn_x = dn_p + nrm_b[:, 0] * ifx_b
                        dn_y = dn_p + nrm_b[:, 1] * ify_b
                        z_p = npa_b / torch.where(dn_p.abs() > 1e-12, dn_p, ones_b)
                        z_x = npa_b / torch.where(dn_x.abs() > 1e-12, dn_x, ones_b)
                        z_y = npa_b / torch.where(dn_y.abs() > 1e-12, dn_y, ones_b)
                        dz_x = z_x - z_p
                        dz_y = z_y - z_p
                        dpx0 = dz_x * rx_b + z_x * ifx_b
                        dpx1 = dz_x * ry_b
                        dpy0 = dz_y * rx_b
                        dpy1 = dz_y * ry_b + z_y * ify_b

                        dw1x = (dpx0 * u1_b[:, 0] + dpx1 * u1_b[:, 1] + dz_x * u1_b[:, 2]) * gm_b
                        dw2x = (dpx0 * u2_b[:, 0] + dpx1 * u2_b[:, 1] + dz_x * u2_b[:, 2]) * gm_b
                        dw1y = (dpy0 * u1_b[:, 0] + dpy1 * u1_b[:, 1] + dz_y * u1_b[:, 2]) * gm_b
                        dw2y = (dpy0 * u2_b[:, 0] + dpy1 * u2_b[:, 1] + dz_y * u2_b[:, 2]) * gm_b
                        duv1_b = cuv_b[:, 1] - cuv_b[:, 0]
                        duv2_b = cuv_b[:, 2] - cuv_b[:, 0]
                        dux_b = dw1x[:, None] * duv1_b + dw2x[:, None] * duv2_b
                        duy_b = dw1y[:, None] * duv1_b + dw2y[:, None] * duv2_b

                        tt_b = tb.index_select(0, idx_b)
                        uv_b = uv.index_select(0, idx_b)
                        maxl_b = self.maxl_lut.index_select(0, tt_b)
                        sampled_b = self._sample(tt_b, uv_b, dux_b, duy_b, maxl_b)
                        alb = alb.clone()
                        alb.index_copy_(0, idx_b, sampled_b)
                else:
                    nrm = _vec3_cross(e0, e1)
                    npa = (nrm * pa).sum(1)
                    dn_p = nrm[:, 0] * rx + nrm[:, 1] * ry + nrm[:, 2]
                    dn_x = dn_p + nrm[:, 0] * inv_fx
                    dn_y = dn_p + nrm[:, 1] * inv_fy
                    z_p = npa / torch.where(dn_p.abs() > 1e-12, dn_p, ones)
                    z_x = npa / torch.where(dn_x.abs() > 1e-12, dn_x, ones)
                    z_y = npa / torch.where(dn_y.abs() > 1e-12, dn_y, ones)
                    dz_x = z_x - z_p
                    dz_y = z_y - z_p
                    dpx0 = dz_x * rx + z_x * inv_fx
                    dpx1 = dz_x * ry
                    dpy0 = dz_y * rx
                    dpy1 = dz_y * ry + z_y * inv_fy
                    gm = (good & hit).to(f32)
                    dw1x = (dpx0 * u1[:, 0] + dpx1 * u1[:, 1] + dz_x * u1[:, 2]) * gm
                    dw2x = (dpx0 * u2[:, 0] + dpx1 * u2[:, 1] + dz_x * u2[:, 2]) * gm
                    dw1y = (dpy0 * u1[:, 0] + dpy1 * u1[:, 1] + dz_y * u1[:, 2]) * gm
                    dw2y = (dpy0 * u2[:, 0] + dpy1 * u2[:, 1] + dz_y * u2[:, 2]) * gm
                    duv1 = cuv[:, 1] - cuv[:, 0]
                    duv2 = cuv[:, 2] - cuv[:, 0]
                    dux = dw1x[:, None] * duv1 + dw2x[:, None] * duv2
                    duy = dw1y[:, None] * duv1 + dw2y[:, None] * duv2
                    tt_b = tb.clamp(min=0)
                    maxl = self.maxl_lut.index_select(0, tt_b)
                    alb = torch.where(has_b[:, None], self._sample(tt_b, uv, dux, duy, maxl), base)

            if self.has_r:
                trr = tmeta[:, 5].long()
                has_r = (trr >= 0) & hit
                if self.sparse_texture_eval:
                    idx_r = torch.nonzero(has_r, as_tuple=False).squeeze(1)
                    if idx_r.numel() > 0:
                        sampled_r = self._bilin_flat(
                            self.mip_meta0, trr.index_select(0, idx_r), uv.index_select(0, idx_r)
                        )[:, 0]
                        rough = rough.clone()
                        rough.index_copy_(0, idx_r, sampled_r)
                else:
                    rough = torch.where(has_r, self._bilin_flat(self.mip_meta0, trr.clamp(min=0), uv)[:, 0], rough)

            if self.has_m:
                tmm = tmeta[:, 6].long()
                has_m = (tmm >= 0) & hit
                if self.sparse_texture_eval:
                    idx_m = torch.nonzero(has_m, as_tuple=False).squeeze(1)
                    if idx_m.numel() > 0:
                        sampled_m = self._bilin_flat(
                            self.mip_meta0, tmm.index_select(0, idx_m), uv.index_select(0, idx_m)
                        )[:, 0]
                        metal = metal.clone()
                        metal.index_copy_(0, idx_m, sampled_m)
                else:
                    metal = torch.where(has_m, self._bilin_flat(self.mip_meta0, tmm.clamp(min=0), uv)[:, 0], metal)

            if self.has_e and self.te is not None:
                tee = self.te.index_select(0, tc).long()
                has_e = (tee >= 0) & hit
                if self.sparse_texture_eval:
                    idx_e = torch.nonzero(has_e, as_tuple=False).squeeze(1)
                    if idx_e.numel() > 0:
                        sampled_e = self._bilin_flat(
                            self.mip_meta0, tee.index_select(0, idx_e), uv.index_select(0, idx_e)
                        )
                        emis = emis.clone()
                        emis.index_copy_(0, idx_e, sampled_e)
                else:
                    emis = torch.where(has_e[:, None], self._bilin_flat(self.mip_meta0, tee.clamp(min=0), uv), emis)

        Rw = R_obj.index_select(0, o)  # (N, 3, 3)
        if self.feature_flags & MUJOCO_GOURAUD:
            world = torch.bmm(V_tri, Rw.transpose(1, 2)) + t_obj.index_select(0, o)[:, None]
            normals = F.normalize(torch.bmm(cn, Rw.transpose(1, 2)), dim=-1)
            eye = cam_p[:, None].expand(-1, hw, -1).reshape(-1, 3)
            col = self._mujoco_vertices(world, normals, eye, base, emis, spec, rough, torch.stack((c0, c1, c2), 1))
            if self.has_b:
                col = col * torch.where(has_b[:, None], alb, 1.)
            lit = (col * 255 * hit[:, None]).add(.5).clamp(0, 255).to(torch.uint8)
            return lit.view(num_views, H, W, 3), torch.where(hit, zbuf, 0.).view(num_views, H, W)
        nl = c0[:, None] * cn[:, 0] + c1[:, None] * cn[:, 1] + c2[:, None] * cn[:, 2]
        nw = F.normalize(_mat3_vec3(Rw, nl), dim=1)

        if self.has_n:
            tnn = tmeta[:, 7].long()
            has_n = (tnn >= 0) & hit
            if self.frame_count:
                rows = torch.div(tnn.clamp_min(0), self.ntex, rounding_mode="floor")
                tnn = torch.where(has_n, tnn % self.ntex, tnn)
            if self.sparse_texture_eval and not self.frame_count:
                idx_n = torch.nonzero(has_n, as_tuple=False).squeeze(1)
                if idx_n.numel() > 0:
                    ns = self._bilin_flat(self.mip_meta0, tnn.index_select(0, idx_n), uv.index_select(0, idx_n))
                    vtri_n = V_tri.index_select(0, idx_n)
                    cuv_n = cuv.index_select(0, idx_n)
                    Rw_n = Rw.index_select(0, idx_n)
                    nw_n = nw.index_select(0, idx_n)
                    e1_l = vtri_n[:, 1] - vtri_n[:, 0]
                    e2_l = vtri_n[:, 2] - vtri_n[:, 0]
                    duv1_n = cuv_n[:, 1] - cuv_n[:, 0]
                    duv2_n = cuv_n[:, 2] - cuv_n[:, 0]
                    det_n = duv1_n[:, 0] * duv2_n[:, 1] - duv2_n[:, 0] * duv1_n[:, 1]
                    ok_n = det_n.abs() > 1e-12
                    ones_n = torch.ones_like(det_n)
                    inv_det = torch.where(ok_n, 1.0 / torch.where(ok_n, det_n, ones_n), torch.zeros_like(det_n))
                    tg_l = (e1_l * duv2_n[:, 1:2] - e2_l * duv1_n[:, 1:2]) * inv_det[:, None]
                    bg_l = (e2_l * duv1_n[:, 0:1] - e1_l * duv2_n[:, 0:1]) * inv_det[:, None]
                    tw = F.normalize(_mat3_vec3(Rw_n, tg_l), dim=1)
                    bw = F.normalize(_mat3_vec3(Rw_n, bg_l), dim=1)
                    tv = ns * 2.0 - 1.0
                    nn = F.normalize(tw * tv[:, 0:1] + bw * tv[:, 1:2] + nw_n * tv[:, 2:3], dim=1)
                    good_n = (tw.abs().sum(1) > 0) & (bw.abs().sum(1) > 0)
                    nw = nw.clone()
                    nw.index_copy_(0, idx_n, torch.where(good_n[:, None], nn, nw_n))
            else:
                ns = self._bilin_flat(self.mip_meta0, tnn.clamp(min=0), uv)
                e1_l = V_tri[:, 1] - V_tri[:, 0]
                e2_l = V_tri[:, 2] - V_tri[:, 0]
                duv1_n = cuv[:, 1] - cuv[:, 0]
                duv2_n = cuv[:, 2] - cuv[:, 0]
                det_n = duv1_n[:, 0] * duv2_n[:, 1] - duv2_n[:, 0] * duv1_n[:, 1]
                ok_n = det_n.abs() > 1e-12
                inv_det = torch.where(ok_n, 1.0 / torch.where(ok_n, det_n, ones), torch.zeros_like(det_n))
                tg_l = (e1_l * duv2_n[:, 1:2] - e2_l * duv1_n[:, 1:2]) * inv_det[:, None]
                bg_l = (e2_l * duv1_n[:, 0:1] - e1_l * duv2_n[:, 0:1]) * inv_det[:, None]
                tw = F.normalize(_mat3_vec3(Rw, tg_l), dim=1)
                bw = F.normalize(_mat3_vec3(Rw, bg_l), dim=1)
                if self.frame_count:
                    frames = self.V4[-6 * self.frame_count:].view(-1, 3, 2, 4)
                    axes = frames.index_select(0, self.frame_count - rows.clamp_min(1))[..., :3]
                    weights = torch.stack((c0, c1, c2), dim=1)
                    tb = (axes * weights[:, :, None, None]).sum(1)
                    tw = torch.where(rows[:, None] > 0, _mat3_vec3(Rw, tb[:, 0]), tw)
                    bw = torch.where(rows[:, None] > 0, _mat3_vec3(Rw, tb[:, 1]), bw)
                tv = ns * 2.0 - 1.0
                nn = F.normalize(tw * tv[:, 0:1] + bw * tv[:, 1:2] + nw * tv[:, 2:3], dim=1)
                good_n = has_n & (tw.abs().sum(1) > 0) & (bw.abs().sum(1) > 0)
                nw = torch.where(good_n[:, None], nn, nw)

        # World position & view direction batched per view (Vector-core 3x3 matmul)
        Pc_v = Pc.view(num_views, hw, 3)
        Rwc_T = Rwc.transpose(1, 2)
        Xw_v = (
            Pc_v[:, :, 0:1] * Rwc_T[:, 0:1, :]
            + Pc_v[:, :, 1:2] * Rwc_T[:, 1:2, :]
            + Pc_v[:, :, 2:3] * Rwc_T[:, 2:3, :]
            + cam_p.unsqueeze(1)
        )
        Vd = F.normalize((cam_p.unsqueeze(1) - Xw_v).reshape(n_pix, 3), dim=1)
        Xw = Xw_v.reshape(n_pix, 3)
        nw = torch.where(((nw * Vd).sum(1) < 0)[:, None], -nw, nw)

        # MuJoCo clamps the lit material before GL_MODULATE, including the specular term.
        texel = None
        if self.feature_flags & MUJOCO_MODULATE:
            if self.has_b:
                texel = torch.where(has_b[:, None], alb, torch.ones_like(alb))
            alb = base
        dA = alb * (1.0 - metal)[:, None]
        F0 = (0.08 * spec * (1.0 - metal))[:, None] + alb * metal[:, None]
        NoV = (nw * Vd).sum(1).clamp(1e-6, 1.0)
        a_ = rough * rough
        a2 = a_ * a_
        k = (a_ + 2.0 * rough + 1.0) / 8.0
        inv_pi = 1.0 / math.pi
        four_pi = 4.0 * math.pi
        v_term = NoV * (1.0 - k) + k

        shadow_idx = self.primary_shadow_light_idx if shadow_light_idx is None else int(shadow_light_idx)
        shadow_vis: torch.Tensor | None = None
        if shadow_map is not None and light_vp is not None and 0 <= shadow_idx < len(self.lights):
            _s_kind, _s_E, s_lp = self.lights[shadow_idx]
            if _s_kind == "dir":
                shadow_vis = self._eval_shadow_pcf(
                    Xw, nw, s_lp, shadow_map, light_vp, shadow_bias=shadow_bias, shadow_strength=shadow_strength
                )[:, None]

        dif = torch.zeros_like(alb)
        spc = torch.zeros_like(alb)
        for li, (kind, E, lp) in enumerate(self.lights):
            if kind == "dir":
                ld = lp.unsqueeze(0).expand_as(Xw)
                att: float | torch.Tensor = 1.0
            else:
                lvec = lp.unsqueeze(0) - Xw
                dd = lvec.norm(dim=1, keepdim=True).clamp(min=1e-4)
                ld = lvec / dd
                if kind == "mujoco":
                    row = self.lights_tensor[li]
                    att = _mujoco_falloff(row, ld, dd)
                    dif = dif + alb * row[16:19] * att
                else:
                    att = 1.0 / (dd * dd)
            if shadow_vis is not None and li == shadow_idx:
                att = att * shadow_vis
            Hh = F.normalize(ld + Vd, dim=1)
            NoL = (nw * ld).sum(1).clamp(0.0, 1.0)
            NoH = (nw * Hh).sum(1).clamp(1e-6, 1.0)
            VoH = (Vd * Hh).sum(1).clamp(1e-6, 1.0)
            Fr = F0 + (1.0 - F0) * torch.pow(2.0, (-5.55473 * VoH - 6.98316) * VoH)[:, None]
            n0 = NoH * NoH * (a2 - 1.0) + 1.0
            nom = (four_pi * n0 * n0 * v_term * (NoL * (1.0 - k) + k)).clamp(1e-6, four_pi)
            e_row = E.unsqueeze(0)
            dif = dif + dA * e_row * (NoL * inv_pi)[:, None] * att
            spc = spc + Fr * (a2 / nom * NoL)[:, None] * e_row * att

        col = emis + dif + spc + self.ambient.unsqueeze(0) * alb
        col = col.clamp(0.0, 1.0)
        if self.feature_flags & MUJOCO_MODULATE:
            if texel is not None:
                col = col * texel
        else:
            col = col ** (1.0 / 2.2)
        bias = 0.0 if os.getenv("SAPIEN3_NPU_RASTER") == "1" else 0.5
        lit = (col * 255.0 * hit[:, None]).add(bias).clamp(0.0, 255.0).to(torch.uint8)
        depth = torch.where(hit, zbuf, torch.zeros_like(zbuf))
        return lit.view(num_views, H, W, 3), depth.view(num_views, H, W)

    @torch.no_grad()
    def shade_batch(
        self,
        zbuf_batch: torch.Tensor,
        tid_batch: torch.Tensor,
        poses_np: np.ndarray,
        Twc_batch_np: np.ndarray,
        K_batch: tuple[tuple[float, float, float, float], ...],
        H: int,
        W: int,
        hit_batch: torch.Tensor | None = None,
        *,
        camera_views=(),
        raw_poses=None,
        shadow_map: torch.Tensor | None = None,
        light_vp: np.ndarray | torch.Tensor | None = None,
        shadow_light_idx: int | None = None,
        shadow_bias: float = 0.008,
        shadow_strength: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shade ``V`` equal-resolution views from NumPy poses/extrinsics and device visibility."""
        if self.overlaps and camera_views:
            from .sapien_planes import shading_faces

            tid_batch = shading_faces(self.overlaps, poses_np, Twc_batch_np, camera_views, tid_batch, raw_poses)
        Mi = _to_device(np.asarray(poses_np, dtype=np.float32), self.dev, torch.float32)
        Twc = _to_device(np.asarray(Twc_batch_np, dtype=np.float32), self.dev, torch.float32)
        lvp_t = None
        if light_vp is not None:
            lvp_t = (
                light_vp.to(device=self.dev, dtype=torch.float32)
                if isinstance(light_vp, torch.Tensor)
                else _to_device(np.asarray(light_vp, dtype=np.float32), self.dev, torch.float32)
            )
        return self.shade_batch_tensors(
            zbuf_batch,
            tid_batch,
            hit_batch,
            Mi,
            Twc,
            K_batch,
            H,
            W,
            shadow_map=shadow_map,
            light_vp=lvp_t,
            shadow_light_idx=shadow_light_idx,
            shadow_bias=shadow_bias,
            shadow_strength=shadow_strength,
        )

    @torch.no_grad()
    def shade(
        self,
        zbuf: torch.Tensor,
        tid: torch.Tensor,
        hit: torch.Tensor,
        poses_np: np.ndarray,
        Twc_np: np.ndarray,
        K: tuple[float, float, float, float],
        H: int,
        W: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backward-compatible single-view interface matching ``_Sapien3LitShader.shade``."""
        lit, depth = self.shade_batch(
            zbuf.reshape(1, -1),
            tid.reshape(1, -1),
            poses_np,
            np.asarray(Twc_np, dtype=np.float32)[None],
            (tuple(float(v) for v in K),),
            H,
            W,
            hit_batch=hit.reshape(1, -1),
        )
        return lit[0], depth[0]
