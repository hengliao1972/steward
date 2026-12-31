"""Render T2 camera batches with the ACLNN device chain."""

from dataclasses import dataclass
import os
import threading

import numpy as np
import torch
import torch_npu  # Register the Ascend device with PyTorch.

from .loaders.calvin import Episode as CalvinEpisode
from .loaders.mujoco_materials import prepare_scene
from .loaders.robotwin import Episode as RoboTwinEpisode
from .loaders.sapien import Episode as SapienEpisode
from .scene import Frame
from .ascrip_kernels.layout import BATCH_MAX_VIEWS
from .custom_op.aclnn import _StreamWorkspace
from .custom_op.batch import DeviceBatchFrame, ProjectionOverflow


@dataclass(frozen=True, slots=True)
class _BatchInputs:
    cameras: tuple[str, ...]
    width: int
    height: int
    poses: torch.Tensor
    world_from_camera: torch.Tensor
    intrinsics: torch.Tensor
    rays: torch.Tensor
    cull_exempt_views: int
    camera_offsets: torch.Tensor | None
    far_planes: torch.Tensor | None
    entity_rgb: torch.Tensor | None
    vertex_key: tuple | None = None


@dataclass(frozen=True, slots=True)
class DeviceImage:
    camera: str
    rgb: torch.Tensor
    triangle_raw: torch.Tensor
    depth_raw_bits: torch.Tensor

    def to_host(self) -> dict[str, np.ndarray]:
        bits = self.depth_raw_bits.cpu().numpy()
        return {
            "rgb": self.rgb.cpu().numpy(),
            "triangle_raw": self.triangle_raw.cpu().numpy(),
            "depth_raw_bits": bits,
            "depth_native": bits.astype(np.int32).view(np.float32),
        }


class Renderer:
    def __init__(self, episode, vendor, *, geometry_only: bool = False, gl8: bool = False):
        self.gl8 = gl8
        self.projection_retries = 0
        self._lock = threading.RLock()
        self._hbm_budget = getattr(episode, "hbm_budget_bytes", None)
        if self._hbm_budget is None:
            self._hbm_budget = int(os.environ.get("STEWARD_NPU_HBM_BUDGET_MB", "7680")) * 1024**2
        if self._hbm_budget <= 0:
            raise ValueError("STEWARD_NPU_HBM_BUDGET_MB must be positive")
        self.cann_path = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
        if not self.cann_path:
            raise ValueError("Source the CANN environment before rendering")
        torch.set_num_threads(1)
        torch.npu.set_device(0)
        total_hbm = torch.npu.get_device_properties(0).total_memory
        torch.npu.set_per_process_memory_fraction(min(1.0, self._hbm_budget / total_hbm), 0)
        self.device = torch.device("npu:0")
        self.vendor = vendor
        self._geometry_only = bool(geometry_only)
        if isinstance(episode, SapienEpisode):
            from .loaders.sapien_materials import prepare_scene as prepare_sapien_scene

            self.scene, self.near = prepare_sapien_scene(episode, self.device, geometry_only=geometry_only)
            light_dtype = np.float32
        elif isinstance(episode, RoboTwinEpisode):
            from .loaders.robotwin_materials import prepare_scene as prepare_robotwin_scene

            self.scene, self.near = prepare_robotwin_scene(episode, self.device)
            light_dtype = np.float32
        elif isinstance(episode, CalvinEpisode):
            from .loaders.calvin_materials import prepare_scene as prepare_calvin_scene

            self.scene, self.near = prepare_calvin_scene(episode, self.device)
            light_dtype = np.float32
        else:
            self.scene, self.near = prepare_scene(episode, self.device, geometry_only=geometry_only)
            light_dtype = np.float64
        light = np.array([-0.3, -0.6, -0.74], dtype=light_dtype)
        light /= np.linalg.norm(light)
        if isinstance(episode, RoboTwinEpisode):
            lighting = [*light, self.scene["inv_gamma"], self.scene["lod_bias"], 0, 0, 0]
        else:
            lighting = [*light, 0, *light, 0]
        self.light = torch.tensor(lighting, device=self.device, dtype=torch.float32)
        self.slot_capacity = 1 << 17
        self.entry_capacity = 1 << 17
        self.packet_capacity = 1 << 15
        self._calibrations = {}
        self._far_planes = {}
        self._stream = torch.npu.current_stream(self.device)
        self._workspace = _StreamWorkspace(self.device, self._stream)
        self.reuse_vertices = False
        self._transform_inputs = (None, None, None)
        self.vertex_hits = 0
        self._batch_key = None
        self._batch = None
        self._shadow_batch_key = None
        self._shadow_batch = None
        self._sample_batch = self._sample_batch_key = None

    def close(self):
        with self._lock:
            self._close_batch(shadow=False)
            self._close_batch(shadow=True)
            self._close_batch(shadow=False, samples=True)
            self._transform_inputs = (None, None, None)
            self._workspace.buffers.clear()

    def _close_batch(self, *, shadow, samples=False):
        batch = self._sample_batch if samples else self._shadow_batch if shadow else self._batch
        if batch is None:
            return
        self.synchronize()
        batch.close()
        if samples:
            self._sample_batch = self._sample_batch_key = None
        elif shadow:
            self._shadow_batch = self._shadow_batch_key = None
        else:
            self._batch = self._batch_key = None

    def _require_stream(self):
        if torch.npu.current_stream(self.device) != self._stream:
            raise RuntimeError("Renderer inputs and batches must use the stream that created the renderer")

    def _check_hbm_budget(self, views, *, skip_color):
        capacities = self.slot_capacity, self.entry_capacity, self.packet_capacity
        estimated = DeviceBatchFrame.estimate_bytes(
            self.scene, len(views.cameras), views.width, views.height, capacities,
            skip_color=skip_color, camera_offsets=views.camera_offsets is not None,
            small_groups=bool(self.projection_retries),
        )
        inputs = (
            views.poses, views.world_from_camera, views.intrinsics, views.rays,
            views.camera_offsets, views.far_planes, views.entity_rgb,
        )
        estimated += sum(t.numel() * t.element_size() for t in inputs if t is not None)
        # Allocated bytes include scene tensors, workspaces, the other batch slot and live outputs.
        required = torch.npu.memory_allocated(self.device) + estimated
        if required > self._hbm_budget:
            raise MemoryError(
                f"NPU render needs an estimated {required / 1024**2:.1f} MiB, "
                f"above STEWARD_NPU_HBM_BUDGET_MB={self._hbm_budget // 1024**2}"
            )

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def synchronize():
        torch.npu.synchronize()

    def _calibrate(self, width, height, parameters):
        key = width, height, parameters
        if key not in self._calibrations:
            cameras = torch.tensor([(*values, width, height) for values in parameters],
                                   dtype=torch.float32, device=self.device)
            x = torch.arange(width + 1, dtype=torch.float32, device=self.device) + 0.5
            y = torch.arange(height + 1, dtype=torch.float32, device=self.device) + 0.5
            # Keep the camera ray arithmetic in the device's FP32 division mode.
            rx = (x - cameras[:, 2:3]) / cameras[:, 0:1]
            ry = (y - cameras[:, 3:4]) / cameras[:, 1:2]
            self._calibrations[key] = cameras, torch.cat((rx, ry), dim=1)
        return self._calibrations[key]

    def prepare_views(self, frame: Frame) -> _BatchInputs:
        """Prepare read-only calibration and transforms on the owning NPU stream."""
        with self._lock:
            self._require_stream()
            return self._prepare_views(frame)

    def _prepare_views(self, frame: Frame) -> _BatchInputs:
        views = frame.views
        if not 1 <= len(views) <= BATCH_MAX_VIEWS:
            raise ValueError("Choose one to three cameras per batch")
        width, height = views[0].width, views[0].height
        if not (0 < width < 32768 and 0 < height < 32768) or any(
            (view.width, view.height) != (width, height) for view in views
        ):
            raise ValueError("Batch requires equal camera sizes with sides below 32768")
        parameters = tuple((*view.intrinsics, self.near if view.near is None else view.near, view.cull)
                           for view in views)
        cameras, rays = self._calibrate(width, height, parameters)
        matrices = np.stack([view.world_from_camera for view in views])
        key = None
        if self.reuse_vertices and self._geometry_only and "rgb_downsample" not in self.scene:
            # Jitter changes calibration, while adjacent samples often share both transforms.
            key = (np.asarray(frame.poses, np.float32).tobytes(), matrices.astype(np.float32).tobytes())
        previous, poses, world_from_camera = self._transform_inputs
        if key is None or previous is None or previous[0] != key[0]:
            poses = torch.tensor(frame.poses, device=self.device, dtype=torch.float32).reshape(-1, 16)
        if key is None or previous is None or previous[1] != key[1]:
            world_from_camera = torch.tensor(matrices, device=self.device, dtype=torch.float32).reshape(-1, 16)
        self._transform_inputs = (key, poses, world_from_camera) if key is not None else (None, None, None)
        cull_exempt_views = sum(1 << i for i, view in enumerate(views) if view.cull_exempt)
        camera_offsets = None
        if "rgb_downsample" in self.scene:
            # RTfast rounds t @ R to FP32 before subtracting it from the camera-space dot product.
            translation = matrices[:, :3, 3]
            rotation = matrices[:, :3, :3]
            offsets = np.zeros((len(views), 1, 8), dtype=np.float32)
            offsets[:, 0, :3] = np.einsum("vi,vij->vj", translation, rotation)
            camera_offsets = torch.tensor(offsets, device=self.device)
        far_planes = entity_rgb = None
        if frame.entity_rgb is not None:
            key = tuple(view.far for view in views)
            if any(far is None for far in key):
                raise ValueError("CALVIN requires a far plane for each camera")
            if key not in self._far_planes:
                self._far_planes[key] = torch.tensor([(far, *([0.0] * 7)) for far in key],
                                                      device=self.device, dtype=torch.float32)
            far_planes = self._far_planes[key]
            entity_rgb = torch.tensor(frame.entity_rgb, device=self.device, dtype=torch.float32)
        return _BatchInputs(
            tuple(view.name for view in views), width, height, poses, world_from_camera, cameras, rays,
            cull_exempt_views, camera_offsets, far_planes, entity_rgb, key,
        )

    def _resize_raster(self, slots, entries, packets):
        if slots <= self.slot_capacity and entries <= self.entry_capacity and packets <= self.packet_capacity:
            return False
        self.slot_capacity = max(self.slot_capacity, 1 << (max(slots, 1) - 1).bit_length())
        self.entry_capacity = max(self.entry_capacity, 1 << (max(entries, 1) - 1).bit_length())
        self.packet_capacity = max(self.packet_capacity, 1 << (max(packets, 1) - 1).bit_length())
        return True

    def render(self, views: _BatchInputs, *, skip_color: bool = False) -> tuple[DeviceImage, ...]:
        """Return independent device images from the renderer's owning NPU stream."""
        with self._lock:
            if self._geometry_only and not skip_color:
                raise ValueError("Renderer initialized with geometry_only=True requires skip_color=True")
            return self._render(views, skip_color=skip_color, shadow=False)

    def render_samples(self, views: _BatchInputs) -> tuple[DeviceImage, ...]:
        """Rasterize color samples in auxiliary buffers without evicting the depth camera."""
        with self._lock:
            return self._render(views, skip_color=True, shadow=False, samples=True)

    def render_shadow(self, views: _BatchInputs) -> DeviceImage:
        """Render one depth-only shadow map on the renderer's owning NPU stream."""
        with self._lock:
            if len(views.cameras) != 1:
                raise ValueError("Shadow depth pass requires exactly one directional light camera")
            return self._render(views, skip_color=True, shadow=True)[0]

    def render_shadow_bits(self, views: _BatchInputs) -> torch.Tensor:
        """Materialize only the light's FP32 depth bits, without copying IDs and 64-bit depths."""
        with self._lock:
            if len(views.cameras) != 1 or not self._geometry_only:
                raise ValueError("Room shadow depth requires one geometry-only light view")
            return self._render(views, skip_color=True, shadow=True, depth_bits_only=True)

    def _render(self, views, *, skip_color, shadow, samples=False, depth_bits_only=False):
        self._require_stream()
        while True:
            pool_key = (
                len(views.cameras), len(views.poses), views.width, views.height,
                self.slot_capacity, self.entry_capacity, self.packet_capacity,
                views.cull_exempt_views, views.camera_offsets is not None,
                views.far_planes is not None, bool(skip_color), self.projection_retries,
            )
            if samples:
                batch, batch_key = self._sample_batch, self._sample_batch_key
            elif shadow:
                batch, batch_key = self._shadow_batch, self._shadow_batch_key
            else:
                batch, batch_key = self._batch, self._batch_key
            if batch is not None and batch_key == pool_key:
                batch.update_inputs(
                    views.poses, views.world_from_camera, views.intrinsics, views.rays,
                    camera_offsets=views.camera_offsets, far_planes=views.far_planes, entity_rgb=views.entity_rgb,
                )
            else:
                self._close_batch(shadow=shadow, samples=samples)
                batch = None
                self._check_hbm_budget(views, skip_color=skip_color)
                batch = DeviceBatchFrame(
                    self.scene, views.poses, views.world_from_camera, views.intrinsics, views.rays, self.light,
                    width=views.width, height=views.height, slot_capacity=self.slot_capacity,
                    entry_capacity=self.entry_capacity, packet_capacity=self.packet_capacity,
                    cann_path=self.cann_path, vendor=self.vendor, workspace=self._workspace,
                    cull_exempt_views=views.cull_exempt_views, camera_offsets=views.camera_offsets,
                    far_planes=views.far_planes, entity_rgb=views.entity_rgb, skip_color=skip_color,
                    gl8=self.gl8, small_groups=bool(self.projection_retries),
                )
                if samples:
                    self._sample_batch, self._sample_batch_key = batch, pool_key
                elif shadow:
                    self._shadow_batch, self._shadow_batch_key = batch, pool_key
                else:
                    self._batch, self._batch_key = batch, pool_key
            try:
                if views.vertex_key is None:
                    states = batch.launch()
                else:
                    states = batch.launch(vertex_key=views.vertex_key)
                    self.vertex_hits += int(batch.reused_vertices)
            except ProjectionOverflow:
                if not self.gl8 or self.projection_retries:
                    raise
                batch = None
                self._close_batch(shadow=shadow, samples=samples)
                self.projection_retries += 1
                continue
            if self._resize_raster(max(s.slots for s in states), max(s.entries for s in states),
                                   max(s.packets for s in states)):
                batch = None
                self._close_batch(shadow=shadow, samples=samples)
                continue
            for camera, state in zip(views.cameras, states, strict=True):
                state.check(camera)
            break
        h, w = views.height, views.width
        pixels = h * w
        rgb_h, rgb_w = h // batch.rgb_downsample, w // batch.rgb_downsample
        if depth_bits_only:
            return batch.depth[0, :pixels].reshape(h, w).int()
        if samples:
            # Snapshot both planes before the next pair overwrites the auxiliary batch.
            ids = batch.triangle[:, :pixels].reshape(-1, h, w).clone()
            depth = batch.depth[:, :pixels].reshape(-1, h, w).clone()
            return tuple(DeviceImage(camera, batch.rgb[i].clone(), ids[i], depth[i])
                         for i, camera in enumerate(views.cameras))
        return tuple(
            DeviceImage(
                camera,
                batch.rgb[i].clone() if skip_color else batch.rgb[i, :batch.rgb_elements].reshape(rgb_h, rgb_w, 3).clone(),
                batch.triangle[i, :pixels].reshape(h, w).clone(),
                batch.depth[i, :pixels].reshape(h, w).clone(),
            )
            for i, camera in enumerate(views.cameras)
        )
