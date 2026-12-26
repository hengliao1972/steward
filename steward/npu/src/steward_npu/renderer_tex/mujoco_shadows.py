"""MuJoCo shadow cameras, depth tests and additive Gouraud light passes."""

import math

import numpy as np
import torch


def shadow_camera(light, settings, size):
    """Match the front-face culling and distant directional camera used by tex_lit."""
    extent = settings["stat"]["extent"]
    z = np.asarray(light["dir_local"], dtype=np.float64)
    z = z / np.linalg.norm(z)
    eye = np.asarray(light["pos_local"], dtype=np.float64)
    if light["directional"]:
        distance = 50 * extent
        eye = eye - distance * z
        focal = (size / 2 - 1) * distance / (settings["map"]["shadowclip"] * extent)
        near = .001
    else:
        fov = min(2 * light["cutoff_deg"] * settings["map"]["shadowscale"], 160)
        focal = (size / 2 - 1) / math.tan(math.radians(fov / 2))
        near = settings["map"]["znear"] * extent
    up = [0., 1., 0.] if abs(z[2]) > .99 else [0., 0., 1.]
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = np.stack((x, np.cross(z, x), z), axis=1)
    transform[:3, 3] = eye
    return transform, focal, near


def visible(depth, camera, intrinsics, light_camera, focal, shadow, extent):
    """Project pixel centers into the light camera and compare against the nearest back face."""
    h, w = depth.shape
    size = shadow.shape[0]
    fx, fy, cx, cy = intrinsics
    transform = np.linalg.inv(light_camera) @ camera
    rot = torch.as_tensor(transform[:3].copy(), device=depth.device, dtype=torch.float32)
    x = (torch.arange(w, device=depth.device, dtype=torch.float32) + (.5 - cx)) / fx
    y = (torch.arange(h, device=depth.device, dtype=torch.float32) + (.5 - cy)) / fy

    def axis(row):
        return (row[0] * x + row[1] * y[:, None] + row[2]) * depth + row[3]

    z = axis(rot[2])
    scale = focal / z.clamp_min(1e-8)
    u = torch.floor(axis(rot[0]) * scale + size / 2)
    v = torch.floor(axis(rot[1]) * scale + size / 2)
    inside = (u >= 1) & (v >= 1) & (u < size - 1) & (v < size - 1) & (z > 0)
    indices = torch.where(inside, v * size + u, 0.).long()
    nearest = shadow.flatten().index_select(0, indices.flatten()).reshape(h, w)
    return ~inside | (nearest <= 0) | (z <= nearest * (1 + 1e-7) + extent * 1e-7)


class ShadowPasses:
    """One depth map per casting light, reused only for identical body transforms."""

    def __init__(self, shader, settings):
        self.shader = shader
        self.size = min(int(settings["quality"]["shadowsize"]), 4096)
        self.extent = settings["stat"]["extent"]
        self.casters = []
        self.poses = None
        self.maps = []
        active = (light for light in settings["lights"] if light["active"])
        for i, light in enumerate(active, int(settings["headlight"]["active"])):
            if not light["castshadow"] or not self.size:
                continue
            if self.size < 4:
                raise ValueError("MuJoCo shadow resolution must be at least 4")
            ambient = light["ambient"] if light["directional"] else [0., 0., 0.]
            self.casters.append((i, torch.tensor(ambient, device=shader.dev, dtype=torch.float32),
                                 *shadow_camera(light, settings, self.size)))

    def update(self, renderer, poses):
        if not self.casters or np.array_equal(self.poses, poses):
            return
        from proxy2real_render.scene import CameraView, Frame

        self.poses = None
        self.maps.clear()
        for _, _, transform, f, near in self.casters:
            n = self.size
            camera = CameraView("shadow", (f, f, n / 2, n / 2), transform, n, n, cull=-1., near=near)
            image = renderer.render_shadow(renderer.prepare_views(Frame(0, poses, (camera,))))
            depth = image.depth_raw_bits.int().view(torch.float32)
            # The renderer can overwrite its shadow buffer for the next light.
            self.maps.append(depth.clone() if len(self.casters) > 1 else depth)
        self.poses = poses.copy()

    def apply(self, image, camera, intrinsics, draw, passes):
        if not self.casters:
            return draw()
        # The fused operator binds these buffers by address. Preserve the light type,
        # direction and attenuation while masking its three RGB contributions.
        shader = self.shader
        rows, ambient = shader.lights_tensor, shader.ambient4
        emission = shader.mat_f[:, 21:24]
        original, base, emitted = rows.clone(), ambient.clone(), emission.clone()
        depth = image.depth_raw_bits.int().view(torch.float32)
        depth = torch.where(image.triangle_raw < shader.num_tris, depth, 0.)
        try:
            for i, color, *_ in self.casters:
                rows[i, :3].zero_()
                rows[i, 16:19].zero_()
                rows[i, 20:23].zero_()
                ambient[:3].sub_(color)
            rgb = draw().float()
            emission.zero_()
            for (i, color, transform, f, _), shadow in zip(self.casters, self.maps, strict=True):
                rows[:, :3].zero_()
                rows[:, 16:19].zero_()
                rows[:, 20:23].zero_()
                rows[i].copy_(original[i])
                ambient[:3].copy_(color)
                lit = visible(depth, camera, intrinsics, transform, f, shadow, self.extent)
                passes.append("shadow_light")
                rgb.add_(torch.where(lit[..., None], draw().float(), 0.))
            return rgb.clamp_max(255).to(torch.uint8)
        finally:
            rows.copy_(original)
            ambient.copy_(base)
            emission.copy_(emitted)
