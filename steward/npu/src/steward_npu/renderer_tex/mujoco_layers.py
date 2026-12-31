"""Additional color passes for the single-layer MuJoCo renderer."""

import numpy as np
import torch


class MujocoLayers:
    """Keep the frontmost depth and geom ID through transparency and reflection passes."""

    def __init__(self, shader, geometry, textures):
        self.shader = shader
        self.reflector = self.alpha = None
        with np.load(textures) as tex:
            alpha = tex["tri_rgba"][:, 3]
            if (alpha < 1).any():
                self.alpha = torch.as_tensor(alpha, device=shader.dev)
            if "reflector" in tex:
                params = tex["reflector"]
                with np.load(geometry) as geo:
                    mask = geo["tri_geom"] == int(params[0])
                top = mask & ((tex["tri_n"][:, 0] @ params[6:]) > .99999)
                self.reflector = (params, torch.as_tensor(mask, device=shader.dev),
                                  torch.as_tensor(top, device=shader.dev))

    def compose(self, rgb, triangle, poses, camera, draw, *, opacity_override=None, room_msaa4=False,
                mask_background=False, mask_layers=False):
        """Draw additional views only for surfaces visible in the foreground pass."""
        if self.alpha is None and self.reflector is None:
            return rgb
        shader = self.shader
        hit = (triangle >= 0) & (triangle < shader.num_tris)
        index = torch.where(hit, triangle, 0).long()
        if self.alpha is not None:
            alpha = self.alpha if opacity_override is None else opacity_override
            opacity = torch.where(hit, alpha[index], 1.)
            if bool((opacity < 1).any()):
                if mask_background or mask_layers:
                    needed = opacity < 1
                    if mask_background:
                        # A shared center background must cover the union of all samples.
                        needed = needed.any(dim=0, keepdim=True)
                    background = draw(camera, self.alpha < 1, False, needed)
                else:
                    background = draw(camera, self.alpha < 1, False)
                if room_msaa4:
                    background, outside = background
                    # Approximate diffuse light transmitted through clear panes facing the void.
                    clear = outside & (self.alpha[index] < .15)
                    fill = (127.5 * opacity)[..., None]
                    background = torch.where(clear[..., None], fill, background.float())
                rgb = torch.lerp(background.float(), rgb.float(), opacity[..., None]).round().to(torch.uint8)
        if self.reflector is None:
            return rgb

        params, surface, top = self.reflector
        transform = poses[int(params[1])]
        point = transform[:3, :3] @ params[3:6] + transform[:3, 3]
        normal = transform[:3, :3] @ params[6:]
        if (camera[:3, 3] - point) @ normal <= 0:
            return rgb
        visible = hit & top[index]
        if not bool(visible.any()):
            return rgb

        # Transform the clipping plane into each entity's frame. Discard whole
        # triangles behind the plane, keeping straddling triangles as in T3.
        local_n = normal @ poses[:, :3, :3]
        offset = (poses[:, :3, 3] - point) @ normal
        planes = torch.as_tensor(np.column_stack((local_n, offset)), dtype=torch.float32, device=shader.dev)
        coeff = planes.index_select(0, shader.vobj)
        distance = (shader.V * coeff[:, :3]).sum(1) + coeff[:, 3]
        drop = surface | (distance[shader.F] < -1e-6).all(dim=1)
        if self.alpha is not None:
            drop = drop | (self.alpha < .995)
        mirror = np.eye(4)
        mirror[:3, :3] -= 2 * np.outer(normal, normal)
        mirror[:3, 3] = 2 * (normal @ point) * normal

        # Keep specular unscaled, and the original world-space headlight.
        material = shader.mat_f
        base = material[:, :3].clone()
        emission = material[:, 21:24].clone()
        try:
            material[:, :3].mul_(float(params[2]))
            material[:, 21:24].mul_(float(params[2]))
            eye = mirror @ camera
            reflected = draw(eye, drop, True, visible) if mask_layers else draw(eye, drop, True)
        finally:
            material[:, :3].copy_(base)
            material[:, 21:24].copy_(emission)
        added = (rgb.float() + reflected.float()).clamp_max(255).to(torch.uint8)
        return torch.where(visible[..., None], added, rgb)
