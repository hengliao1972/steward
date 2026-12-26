"""Bind a single-scene batch with one device buffer plane per view."""

from typing import NamedTuple

import torch

from ..ascrip_kernels.layout import (
    BATCH_MAX_VIEWS, CULL_GROUP, ENTRY_BLOCK, PROJECT_GROUP_CAPACITY,
    PROJECT_GROUP_CHUNKS, ROW_INDEX_CAPACITY, SHADE_BLOCK, SHADE_FIELDS, SHADE_META, SHADE_RAYS, TILE_COLUMNS,
)
from .aclnn import _AclBindings


# Low three bits of exempt_views remain per-view culling exemptions.
GL8 = 1 << 8
SMALL_GROUPS = 1 << 9
# 3 chunks × 64 faces × 2 near-plane triangles × 5 viewport triangles <= 2048.
SAFE_CHUNKS = 3


class ProjectionOverflow(RuntimeError):
    """No partial frame may be returned when a projection group fills up."""


def projection_groups(chunk_capacity, small):
    chunks = SAFE_CHUNKS if small else PROJECT_GROUP_CHUNKS
    return (chunk_capacity + chunks - 1) // chunks


class FrameStatus(NamedTuple):
    """Fields from the first six words of the device summary."""

    slots: int
    entries: int
    packets: int
    visible_chunks: int
    shade_error: int
    texture_error: int

    def check(self, camera):
        if self.shade_error:
            raise RuntimeError(f"{camera}: Active zero/nonfinite ray-plane denominator or invalid shade index")
        if self.texture_error:
            raise RuntimeError(f"{camera}: Active texture index out of range")


class DeviceBatchFrame(_AclBindings):
    """Submit each stage once and read all view statuses after sampling."""

    @staticmethod
    def estimate_bytes(scene, views, width, height, capacities, *, skip_color, camera_offsets, small_groups=False):
        """Estimate persistent raster tensors and one set of compact output copies."""
        slots, entries, packets = capacities
        pixels = width * height
        pixel_pitch = (pixels + 7) // 8 * 8
        tiles_x, tiles_y = (width + 7) // 8, (height + 7) // 8
        row_pitch = (tiles_y + 7) // 8 * 8
        count_pitch = (tiles_x + TILE_COLUMNS - 1) // TILE_COLUMNS * TILE_COLUMNS
        tile_ranges = (tiles_x * tiles_y + 3) // 4 * 8
        vertex_pitch = (scene["V"].numel() + 7) // 8 * 8
        chunks = len(scene["cent"])
        cull_groups = (chunks + CULL_GROUP - 1) // CULL_GROUP
        chunk_capacity = (chunks + 7) // 8 * 8
        project_groups = projection_groups(chunk_capacity, small_groups)
        per_view = 12 * (pixel_pitch + pixels) + 4 * vertex_pitch
        per_view += 4 * (
            cull_groups * (CULL_GROUP + 8) + chunk_capacity
            + project_groups * (17 * PROJECT_GROUP_CAPACITY + 16)
            + 17 * slots + slots // ENTRY_BLOCK * 16 + 6 * entries
            + entries // ENTRY_BLOCK * (row_pitch + ROW_INDEX_CAPACITY)
            + tiles_y * count_pitch + tile_ranges + 14 * packets * 8
            + 5 * 8  # Geometry extents and frame summary.
        )
        if skip_color:
            per_view += 2 * 32 + 8 * 4
        else:
            downsample = scene.get("rgb_downsample", 1)
            rgb_pixels = pixels // downsample**2
            rgb_elements = 3 * rgb_pixels
            blocks = (rgb_pixels + SHADE_BLOCK - 1) // SHADE_BLOCK
            per_view += (rgb_elements + 31) // 32 * 32 + rgb_elements + 2 * blocks * 8 * 4
            if downsample == 1 and "triangle_entities" in scene:
                per_view += 12 * pixel_pitch
            elif downsample == 1 and "sapien_version" not in scene:
                per_view += blocks * SHADE_BLOCK * (4 * (SHADE_FIELDS + SHADE_RAYS) + 8 * SHADE_META)
        return views * per_view + (4 * vertex_pitch if camera_offsets else 0)

    def __init__(self, scene, poses, world_from_camera, cameras, rays, light, *,
                 width, height, slot_capacity, entry_capacity, packet_capacity, cann_path, vendor, workspace=None,
                 cull_exempt_views=None, camera_offsets=None, far_planes=None, entity_rgb=None,
                 skip_color=False, gl8=False, small_groups=False):
        self.gl8 = gl8
        self.small_groups = small_groups
        if small_groups and not gl8:
            raise ValueError("Small projection groups require GL8")
        if gl8 and max(width, height) > 16384:
            raise ValueError("GL8 viewport sides must be at most 16384")
        self.views = len(cameras)
        self.width, self.height = width, height
        self.pixels = width * height
        self.pixel_pitch = (self.pixels + 7) // 8 * 8
        self.rgb_downsample = scene.get("rgb_downsample", 1)
        if width % self.rgb_downsample or height % self.rgb_downsample:
            raise ValueError("Raster dimensions must be divisible by the RGB downsampling factor")
        self.rgb_elements = 3 * self.pixels // self.rgb_downsample**2
        self.rgb_pitch = (self.rgb_elements + 31) // 32 * 32
        self.ray_count = width + height + 2
        device = poses.device
        if not (1 <= self.views <= BATCH_MAX_VIEWS and 0 < width < 32768 and 0 < height < 32768):
            raise ValueError("Batch requires one to three equal-sized views with sides below 32768")
        layouts = ((poses, (len(poses), 16)), (world_from_camera, (self.views, 16)),
                   (cameras, (self.views, 8)), (rays, (self.views, self.ray_count)), (light, (8,)))
        if camera_offsets is not None:
            layouts += ((camera_offsets, (self.views, 1, 8)),)
        if "triangle_entities" in scene:
            if far_planes is None or entity_rgb is None:
                raise ValueError("CALVIN batches require far planes and entity colors")
            layouts += ((far_planes, (self.views, 8)), (entity_rgb, (len(poses), 3)))
        if cull_exempt_views is None:
            cull_exempt_views = (1 << self.views) - 1
        if device.type != "npu" or any(
            t.shape != shape or t.dtype != torch.float32 or t.device != device or not t.is_contiguous()
            for t, shape in layouts
        ):
            raise ValueError("Batch requires contiguous FP32 camera and pose inputs on one NPU")
        if (slot_capacity <= 0 or slot_capacity % ENTRY_BLOCK or entry_capacity <= 0
                or entry_capacity % ENTRY_BLOCK or not 0 < packet_capacity < 2**31 // 10):
            raise ValueError("Invalid aligned batch raster capacities")

        # The entire batch is submitted in order on self.stream.
        super().__init__(device, cann_path, vendor, workspace=workspace)
        # Keep private device input buffers so the batch can be reused across frames via update_inputs().
        self._in_poses = poses.clone()
        self._in_wfc = world_from_camera.clone()
        self._in_cameras = cameras.clone()
        self._in_rays = rays.clone()
        self._in_camera_offsets = camera_offsets.clone() if camera_offsets is not None else None
        self._in_far_planes = far_planes.clone() if far_planes is not None else None
        self._in_entity_rgb = entity_rgb.clone() if entity_rgb is not None else None

        self.depth = self._allocate(torch.int64, self.pixel_pitch)
        self.triangle = self._allocate(torch.int32, self.pixel_pitch)
        self.rgb = (
            torch.zeros((self.views, 32), dtype=torch.uint8, device=self.device)
            if skip_color else self._allocate(torch.uint8, self.rgb_pitch)
        )
        self.summary = self._allocate(torch.int32, 1, 8)
        self.skip_color = bool(skip_color)
        try:
            raster, shade_vertices, extents = self._geometry(
                scene, self._in_poses, self._in_wfc.view(self.views, 1, 16), self._in_cameras.view(self.views, 1, 8),
                slot_capacity, entry_capacity, packet_capacity, cull_exempt_views, self._in_camera_offsets,
            )
            if self.skip_color:
                zero_status = torch.zeros((self.views, 1, 8), dtype=torch.int32, device=self.device)
                status = self._bind("RobocasaBatchCollectFrameStatus", (*extents, zero_status, zero_status),
                                    (1, self.views), (self.summary,))
                self._ops = raster + (status,)
            else:
                self._ops = raster + self._color(
                    scene, shade_vertices, self._in_wfc, self._in_cameras, self._in_rays, light, extents,
                    self._in_far_planes, self._in_entity_rgb,
                )
        except BaseException:
            self.close()
            raise

    def update_inputs(self, poses, world_from_camera, cameras, rays, *,
                      camera_offsets=None, far_planes=None, entity_rgb=None):
        """Update dynamic per-frame inputs in-place while preserving bound ACL descriptors."""
        self._in_poses.copy_(poses)
        self._in_wfc.copy_(world_from_camera)
        self._in_cameras.copy_(cameras)
        self._in_rays.copy_(rays)
        if self._in_camera_offsets is not None and camera_offsets is not None:
            self._in_camera_offsets.copy_(camera_offsets)
        if self._in_far_planes is not None and far_planes is not None:
            self._in_far_planes.copy_(far_planes)
        if self._in_entity_rgb is not None and entity_rgb is not None:
            self._in_entity_rgb.copy_(entity_rgb)

    def _allocate(self, dtype, *shape):
        return torch.empty((self.views, *shape), dtype=dtype, device=self.device)

    def _geometry(self, g, poses, world_from_camera, cameras, slot_capacity, entry_capacity, packet_capacity,
                  cull_exempt_views, camera_offsets):
        views = self.views
        vertex_count = len(g["V"])
        self.vertex_pitch = (g["V"].numel() + 7) // 8 * 8
        vertices = self._allocate(torch.float32, self.vertex_pitch)

        chunk_count = len(g["cent"])
        cull_groups = (chunk_count + CULL_GROUP - 1) // CULL_GROUP
        chunk_capacity = (chunk_count + 7) // 8 * 8
        cull_scratch = self._allocate(torch.int32, cull_groups, CULL_GROUP)
        cull_counts = self._allocate(torch.int32, cull_groups, 8)
        chunks = self._allocate(torch.int32, chunk_capacity)
        chunk_extent = self._allocate(torch.int32, 1, 8)

        project_groups = projection_groups(chunk_capacity, self.small_groups)
        scratch_capacity = project_groups * PROJECT_GROUP_CAPACITY
        scratch_f = self._allocate(torch.float32, 11, scratch_capacity)
        scratch_i = self._allocate(torch.int32, 6, scratch_capacity)
        project_counts = self._allocate(torch.int32, project_groups, 8)
        if self.gl8:
            self._projection_status = project_counts[:, :, 1]
        project_ranges = self._allocate(torch.int32, project_groups, 8)
        slot_extent = self._allocate(torch.int32, 1, 8)
        slot_geometry = self._allocate(torch.float32, 11, slot_capacity)
        slot_info = self._allocate(torch.int32, 6, slot_capacity)

        entry_groups = slot_capacity // ENTRY_BLOCK
        entry_counts = self._allocate(torch.int32, entry_groups, 8)
        entry_ranges = self._allocate(torch.int32, entry_groups, 8)
        entry_extent = self._allocate(torch.int32, 1, 8)
        entries = self._allocate(torch.int32, 6, entry_capacity)

        packet_extent = self._allocate(torch.int32, 1, 8)

        transform_inputs = g["V"].reshape(-1), g["vobj"], poses, world_from_camera
        transform_attrs = vertex_count, g["V"].numel(), len(poses), self.vertex_pitch, views
        if camera_offsets is None:
            shade_vertices = vertices
            transform = self._bind("RobocasaBatchTransformVertices", transform_inputs, transform_attrs, (vertices,))
        else:
            shade_vertices = torch.empty(self.vertex_pitch, dtype=torch.float32, device=self.device)
            transform = self._bind("RoboTwinBatchTransformVertices", (*transform_inputs, camera_offsets),
                                   transform_attrs, (vertices, shade_vertices))
        projection_attrs = (
            chunk_capacity, len(g["Fg"]), vertex_count, len(g["ex"]), scratch_capacity, project_groups,
            0, len(g["Fg"]), 0, 0, self.vertex_pitch, views,
        )
        # RoboTwin vendors add the per-view exemption attribute to the shared projection ABI.
        if hasattr(self._library, "aclnnRoboTwinBatchTransformVerticesGetWorkspaceSize"):
            if cull_exempt_views < 0 or cull_exempt_views >= 1 << BATCH_MAX_VIEWS:
                raise ValueError("Invalid camera exemption mask")
            projection_attrs += (cull_exempt_views | (GL8 if self.gl8 else 0)
                                 | (SMALL_GROUPS if self.small_groups else 0),)
        elif self.gl8 or cull_exempt_views != (1 << views) - 1:
            raise ValueError("Per-camera culling exemptions require a vendor with RoboTwin support")
        ops = (
            transform,
            self._bind("RobocasaBatchCullChunks", (g["cent"], g["cc"], g["cr"], poses, world_from_camera, cameras),
                       (chunk_count, len(poses), cull_groups, views), (cull_scratch, cull_counts)),
            self._bind("RobocasaBatchCompactVisibleChunks", (cull_scratch, cull_counts),
                       (cull_groups, chunk_capacity, views), (chunks, chunk_extent)),
            self._bind("RobocasaBatchClipProjectGroups", (chunks, chunk_extent, g["Fg"], vertices, g["ex"], cameras),
                       projection_attrs, (scratch_f, scratch_i, project_counts)),
            self._bind("RobocasaBatchScanSlotBands", (project_counts,),
                       (project_groups, slot_capacity, views), (project_ranges, slot_extent)),
            self._bind("RobocasaBatchCompactProjectedSlots", (scratch_f, scratch_i, project_ranges),
                       (scratch_capacity, project_groups, slot_capacity, views), (slot_geometry, slot_info)),
            self._bind("RobocasaBatchCountSlotBands", (slot_info, slot_extent),
                       (slot_capacity, entry_groups, views), (entry_counts,)),
            self._bind("RobocasaBatchScanSlotBands", (entry_counts,),
                       (entry_groups, entry_capacity, views), (entry_ranges, entry_extent)),
            self._bind("RobocasaBatchEmitRowSpans", (slot_geometry, slot_info, entry_ranges, slot_extent),
                       (slot_capacity, entry_groups, entry_capacity, max(self.width, self.height), views), (entries,)),
        )
        ops += self._raster_packets(entries, slot_geometry, slot_info, entry_extent, packet_extent,
                                    entry_capacity, slot_capacity, packet_capacity, camera_offsets is not None)
        return ops, shade_vertices, (slot_extent, entry_extent, packet_extent, chunk_extent)

    def _raster_packets(self, entries, slot_geometry, slot_info, entry_extent, packet_extent,
                        entry_capacity, slot_capacity, packet_capacity, reciprocal_first):
        views = self.views
        tiles_x, tiles_y = (self.width + 7) // 8, (self.height + 7) // 8
        tile_count = tiles_x * tiles_y
        index_blocks = entry_capacity // ENTRY_BLOCK
        row_pitch = (tiles_y + 7) // 8 * 8
        directory = self._allocate(torch.int32, index_blocks, row_pitch)
        entry_lanes = self._allocate(torch.int32, index_blocks, ROW_INDEX_CAPACITY)
        count_pitch = (tiles_x + TILE_COLUMNS - 1) // TILE_COLUMNS * TILE_COLUMNS
        counts = self._allocate(torch.int32, tiles_y, count_pitch)
        range_elements = (tile_count + 3) // 4 * 8
        ranges = self._allocate(torch.int32, 1, range_elements)
        geometry_rows, span_rows = 10 * packet_capacity, 4 * packet_capacity
        geometry = self._allocate(torch.float32, geometry_rows, 8)
        span_meta = self._allocate(torch.int32, span_rows, 8)

        raster = "RoboTwinBatchRasterTilesLinear" if reciprocal_first else "RobocasaBatchRasterTilesLinear"
        return (
            self._bind("RobocasaBatchIndexTileRows", (entries, entry_extent),
                       (entry_capacity, index_blocks, tiles_y, row_pitch, views), (directory, entry_lanes)),
            self._bind("RobocasaBatchCountTileSpans", (entries, entry_extent, directory, entry_lanes),
                       (entry_capacity, index_blocks, tiles_x, tiles_y, row_pitch, count_pitch, views), (counts,)),
            self._bind("RobocasaBatchScanTilePackets", (counts,),
                       (tiles_x, tiles_y, count_pitch, range_elements, packet_capacity, views),
                       (ranges, packet_extent)),
            self._bind("RobocasaBatchPackTileSpans",
                       (entries, slot_geometry, slot_info, ranges, entry_extent, directory, entry_lanes),
                       (entry_capacity, slot_capacity, index_blocks, row_pitch, tiles_x, tile_count, geometry_rows,
                        span_rows, range_elements, views), (geometry, span_meta)),
            self._bind(raster, (ranges, geometry, span_meta),
                       (tile_count, tiles_x, geometry_rows, span_rows, self.height, self.width,
                        range_elements, self.pixel_pitch, views), (self.depth, self.triangle)),
        )

    def _color(self, g, vertices, world_from_camera, cameras, rays, light, extents, far_planes, entity_rgb):
        rgb_pixels = self.rgb_elements // 3
        blocks = (rgb_pixels + SHADE_BLOCK - 1) // SHADE_BLOCK
        shade_status = self._allocate(torch.int32, blocks, 8)
        sample_status = self._allocate(torch.int32, blocks, 8)
        if self.rgb_downsample > 1:
            color = self._robotwin_color(
                g, vertices, world_from_camera, cameras, rays, light, blocks, shade_status, sample_status,
            )
        elif "triangle_entities" in g:
            color = self._calvin_color(
                g, vertices, cameras, rays, light, far_planes, entity_rgb, blocks, shade_status, sample_status,
            )
        elif "sapien_version" in g:
            color = self._sapien_color(g, vertices, cameras, rays, light, blocks, shade_status, sample_status)
        else:
            color = self._mode1_color(g, vertices, rays, light, blocks, shade_status, sample_status)
        status = self._bind("RobocasaBatchCollectFrameStatus", (*extents, shade_status, sample_status),
                            (blocks, self.views), (self.summary,))
        return (*color, status)

    def _calvin_color(self, g, vertices, cameras, rays, light, far_planes, entity_rgb,
                      blocks, shade_status, sample_status):
        mip = tuple(g[k].reshape(-1) for k in ("lw", "lh", "loff", "nlev"))
        visible_triangles = self._allocate(torch.int32, self.pixel_pitch)
        visible_depth = self._allocate(torch.int64, self.pixel_pitch)
        shade = self._bind(
            "CalvinBatchShade",
            (self.triangle, self.depth, vertices, g["Fg"], g["triangle_entities"], g["uv"], g["tex_ids"],
             entity_rgb, cameras, far_planes, rays, light, *mip, g["buf"].reshape(-1)),
            (self.pixels, self.width, self.pixel_pitch, len(g["V"]), self.vertex_pitch, len(g["Fg"]),
             len(entity_rgb), self.ray_count, blocks, g["lw"].numel(), len(g["lw"]), g["lw"].shape[1],
             g["buf"].numel(), self.rgb_pitch, self.views),
            (self.rgb, visible_triangles, visible_depth, shade_status, sample_status),
        )
        self.triangle, self.depth = visible_triangles, visible_depth
        return (shade,)

    def _robotwin_color(self, g, vertices, world_from_camera, cameras, rays, light,
                       blocks, shade_status, sample_status):
        mip = tuple(g[k].reshape(-1) for k in ("lw", "lh", "loff", "nlev"))
        op = self._bind(
            "RoboTwinBatchShade",
            (self.triangle, self.depth, vertices, g["Fg"], g["attributes"], g["tex_ids"],
             world_from_camera, cameras, rays, light, *mip, g["buf"].reshape(-1)),
            (self.rgb_elements // 3, self.width, self.pixel_pitch, len(g["V"]), self.vertex_pitch, len(g["Fg"]),
             self.ray_count, blocks, g["lw"].numel(), len(g["lw"]), g["lw"].shape[1], g["buf"].numel(),
             self.rgb_pitch, int(g["flip_v"]), self.views),
            (self.rgb, shade_status, sample_status),
        )
        return (op,)

    def _sapien_color(self, g, vertices, cameras, rays, light, blocks, shade_status, sample_status):
        mip = tuple(g[k].reshape(-1) for k in ("lw", "lh", "loff", "nlev"))
        op = self._bind(
            "SapienBatchShade",
            (self.triangle, self.depth, vertices, g["Fg"], g["attributes"], g["tex_ids"], cameras,
             rays, light, *mip, g["buf"].reshape(-1)),
            (self.pixels, self.width, self.pixel_pitch, len(g["V"]), self.vertex_pitch, len(g["Fg"]),
             self.ray_count, blocks, g["lw"].numel(), len(g["lw"]), g["lw"].shape[1], g["buf"].numel(),
             self.rgb_pitch, g["sapien_version"], self.views),
            (self.rgb, shade_status, sample_status),
        )
        return (op,)

    def _mode1_color(self, g, vertices, rays, light, blocks, shade_status, sample_status):
        views = self.views
        pitch = blocks * SHADE_BLOCK
        sf = self._allocate(torch.float32, SHADE_FIELDS + SHADE_RAYS, pitch)
        si = self._allocate(torch.int64, SHADE_META, pitch)
        scene_attributes = tuple(g[k] for k in ("Fg", "rgba", "mode", "tex", "uv", "dir", "slots"))
        mip = tuple(g[k].reshape(-1) for k in ("lw", "lh", "loff", "nlev"))
        shade = self._bind(
            "RobocasaBatchPrepareShading", (self.triangle, vertices, *scene_attributes, rays, light),
            (self.pixels, len(g["V"]), len(g["Fg"]), len(g["rgba"]), len(g["slots"]), self.ray_count,
             pitch, blocks, self.width, len(g["Fg"]), 0, 0, 0, self.pixel_pitch, self.vertex_pitch, views),
            (sf, si, shade_status),
        )
        lod_args = (g["lw"].numel(), len(g["lw"]), g["lw"].shape[1])
        sample_args = (g["buf"].numel(), self.rgb_elements, self.rgb_pitch, views)
        atlas = g["buf"].reshape(-1)
        texture = self._bind(
            "RobocasaBatchLodSample", (sf, si, *mip, atlas),
            (self.pixels, pitch, blocks, *lod_args, *sample_args), (self.rgb, sample_status),
        )
        return shade, texture

    def launch(self):
        if not self._descriptors:
            raise RuntimeError("The batch binding is closed")
        for op in self._ops:
            op.launch()
        if self.gl8:
            # Reduce the spare group status word before the existing CPU synchronization.
            self.summary[:, 0, 6].copy_(self._projection_status.float().amin(dim=1))
        rows = self.summary.cpu().tolist()
        if self.gl8:
            for row in rows:
                status = row[0][6]
                if status == -1:
                    raise ProjectionOverflow("GL8 projection exceeded 2048 slots in a group")
                if status != 1:
                    raise RuntimeError("GL8 projection unconfirmed. Rebuild the AscendC vendor with GL8 support.")
        return tuple(FrameStatus(*row[0][:6]) for row in rows)
