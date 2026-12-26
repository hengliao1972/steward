"""Ascend T2 RGB-D view for live X5 transforms. Pin the card before importing torch."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from physx_light import Lighting, read_room
from physx_view import table_mesh
from npu_surface import StudioShader


def mirror_camera(camera, table, height):
    """Reflect a camera across the top and reverse its x axis to retain handedness."""
    n = table[:3, 2]
    plane = table[:3, 3] + height * n
    reflection = np.eye(3) - 2 * np.outer(n, n)
    result = np.eye(4)
    result[:3, 3] = plane + reflection @ (camera[:3, 3] - plane)
    result[:3, :3] = reflection @ camera[:3, :3]
    result[:3, 0] *= -1
    return result


def make_renderer(meshes):
    """Pass a single immutable USD geometry pack through T2's geometry-only SAPIEN loader."""
    npu_src = str(Path(__file__).resolve().parents[3] / "npu" / "src")
    if npu_src not in sys.path:
        sys.path.insert(0, npu_src)
    from steward_npu.renderer_tex import paths
    vendor = paths.vendor_dir()
    if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
        raise RuntimeError("Build AscendSim T2 or set STEWARD_NPU_TEX_VENDOR to its compiled vendor directory")
    if str(paths.t2_source_dir()) not in sys.path:
        sys.path.insert(0, str(paths.t2_source_dir()))
    from proxy2real_render.ascrip_kernels.layout import SAPIEN3
    from proxy2real_render.loaders.sapien import Episode
    from proxy2real_render.pipeline import Renderer

    class Geometry(Episode):
        def __init__(self, path):
            self.geometry = path
            self.sapien_version = SAPIEN3
            self.poses = np.broadcast_to(np.eye(4), (1, len(meshes), 4, 4))
            vertices, faces, owners = [], [], []
            offset = 0
            for i, mesh in enumerate(meshes.values()):
                vertices.append(np.asarray(mesh.vertices, dtype=np.float32))
                faces.append(mesh.faces + offset)
                owners.append(np.full(len(mesh.vertices), i, np.int32))
                offset += len(mesh.vertices)
            np.savez(path, V=np.concatenate(vertices), F=np.concatenate(faces), vobj=np.concatenate(owners),
                     obj_inst=np.arange(len(meshes)), near=.005)

    with TemporaryDirectory(prefix="robodojo-t2-") as folder:
        return Renderer(Geometry(Path(folder) / "geometry.npz"), vendor, geometry_only=True)


class NpuView:
    """Own T2 resources on one Ascend stream. Inputs use world-from-optical transforms."""

    def __init__(self, meshes, assets, layout, device):
        self.device = torch.device(device)
        if self.device != torch.device("npu:0"):
            raise ValueError("T2 requires logical npu:0. Pin the physical card with ASCEND_RT_VISIBLE_DEVICES")
        self.meshes = dict(meshes)
        self.table_id = len(meshes)
        self.meshes["table"] = table_mesh(layout["Table"], assets)
        self.meshes.update(read_room(assets, layout, material_inputs=True))
        self.table_height = layout["Table"]["scale"][2] / 2
        self.light = Lighting(assets, layout)
        self.light.sun[0] *= -1
        self.frames_rendered = self.shadow_passes = self.reflection_passes = 0
        self.previous = None
        self.renderer = make_renderer(self.meshes)
        try:
            self.shader = StudioShader(self.meshes, assets, layout, self.light, self.device)
        except BaseException:
            self.renderer.close()
            raise

    def _project(self, camera, poses, lens, h, w, *, shadow=False, mirror=False):
        from proxy2real_render.scene import CameraView, Frame
        view = CameraView("x5", lens, camera, h, w)
        if shadow or mirror:
            # Keep only the robot, blocks and stand in the shadow and reflected views.
            poses = poses.copy()
            poses[self.table_id:, :3, 3] = camera[:3, 3] - 100 * camera[:3, 2]
        batch = self.renderer.prepare_views(Frame(self.frames_rendered, poses, (view,)))
        if shadow:
            image = self.renderer.render_shadow(batch)
            self.shadow_passes += 1
        else:
            image, = self.renderer.render(batch, skip_color=True)
        ids = image.triangle_raw
        depth = image.depth_raw_bits.to(torch.int32).view(torch.float32)
        if depth.device != self.device or ids.device != self.device:
            raise RuntimeError("T2 returned off-device geometry")
        return torch.where(ids == 2147483647, 0., depth), ids, batch

    def _shadows(self, poses):
        size = 768
        contact = poses[self.table_id].copy()
        contact[:3, 3] += contact[:3, 2] * (self.table_height - 4.)
        underside, _, _ = self._project(contact, poses, (1536., 1536., 384., 384.), size, size, shadow=True)
        sun = self.light.sun
        right = np.cross(sun, [0., 1., 0.])
        right /= np.linalg.norm(right)
        light = np.eye(4)
        light[:3, :3] = np.column_stack((right, np.cross(-sun, right), -sun))
        light[:3, 3] = np.array([0., -.05, .765]) + sun * 5
        depth, _, batch = self._project(light, poses, (2400., 2400., 384., 384.), size, size, shadow=True)
        self.shader.set_shadows(underside, depth, batch.world_from_camera.reshape(4, 4))

    @torch.no_grad()
    def render(self, frames, camera, spec):
        """Return RGB bytes and optical-axis depth in millimeters. Misses have depth zero."""
        if self.renderer is None:
            raise RuntimeError("NPU view has been closed")
        poses = np.stack([np.eye(4) if key.startswith("room_") else frames[key.split("#")[0]]
                          for key in self.meshes])
        if not np.array_equal(self.previous, poses):
            self._shadows(poses)
            self.previous = poses
        k = spec["K"]
        lens = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        h, w = spec["height"], spec["width"]
        reflected = mirror_camera(camera, poses[self.table_id], self.table_height)
        mirrored_lens = (lens[0], lens[1], w - lens[2], lens[3])
        bounce, _, _ = self._project(reflected, poses, mirrored_lens, h, w, mirror=True)
        self.reflection_passes += 1
        mirrored = self.shader.mirror(bounce.flip(1))
        depth, ids, batch = self._project(camera, poses, lens, h, w)
        rgb = self.shader.shade(depth, ids, batch, mirrored)
        mm = torch.where((depth > 0) & (depth < 65.535), (depth * 1000).round(), 0.).to(torch.int32)
        if rgb.device != self.device or mm.device != self.device:
            raise RuntimeError("Expected RGB-D output on the selected NPU")
        result = rgb.cpu().numpy(), mm.cpu().numpy().astype(np.uint16)
        self.frames_rendered += 1
        return result

    def evidence(self):
        """Count successful readbacks and device passes, excluding T2 capacity retries."""
        return dict(device=str(self.device), raster="ascendc-t2", shading="torch_npu-studio",
                    triangles=sum(len(m.faces) for m in self.meshes.values()),
                    frames=self.frames_rendered, shadow_passes=self.shadow_passes,
                    reflection_passes=self.reflection_passes)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = self.shader = None
