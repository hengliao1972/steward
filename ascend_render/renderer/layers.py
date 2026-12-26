"""Nearest translucent surface and one reflected camera plane for the T2 backend."""

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F

from .assets import mat
from .fusion import T2
from .strip import dev


def plane(m, d, geoms):
    """Prefer a horizontal polished worktop, then the largest reflective box."""
    candidates = []
    for g in geoms:
        mid = m.geom_matid[g]
        if mid < 0 or m.mat_reflectance[mid] <= 0 or m.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
            continue
        if m.body_treeid[m.geom_bodyid[g]] >= 0:
            continue
        normal = d.geom_xmat[g].reshape(3, 3)[:, 2]
        worktop = "counter_top" in m.material(mid).name and normal[2] > 0.99
        candidates.append((worktop, np.prod(m.geom_size[g, :2]), g))
    if not candidates:
        return None
    g = max(candidates)[-1]
    n = d.geom_xmat[g].reshape(3, 3)[:, 2] * [-1, 1, 1]
    p = d.geom_xpos[g] * [-100, 100, 100] + 100 * m.geom_size[g, 2] * n
    return p, n


class Layers:
    """Use the same body transforms and optics as the main camera. No recursive reflections."""

    def __init__(self, m, d, parts, lookup, cams, size, segmentation, *, studio=False):
        ids = sorted({part[0] for part in parts})
        opaque = []
        self.glass = self.mirror = None
        panes, colors = [], []
        for part in parts:
            g = lookup[id(part)]
            rgba = mat(m, g)
            if rgba[3] < 0.995:
                panes.append(part)
                label = m.geom_bodyid[g] if segmentation == "body" else g
                # A clear pane reflects a fraction of the environment; white RGBA is not emission.
                mid = m.geom_matid[g]
                clear = mid >= 0 and any(
                    x in m.material(mid).name.lower() for x in ("clear", "glass", "window")
                )
                colors.append([*rgba[:3], rgba[3], label, 0.16 if clear else 0.65, 0, 0])
            else:
                opaque.append(part)
        if not opaque:
            raise ValueError("T2 needs at least one opaque geometry")
        if panes:
            self.glass = T2(panes, size, cams, m, ids=ids, flat=colors)
        reflector = plane(m, d, [lookup[id(part)] for part in opaque])
        reflectivity = {}
        self.polished = False
        self.bounce = None
        if reflector is not None:
            p, n = reflector
            # Exclude the receiver and static geometry behind it before rasterizing.
            targets, colors, boxes = [], [], []
            for part in opaque:
                g = lookup[id(part)]
                b, v, _, _, _ = part
                mid = m.geom_matid[g]
                if m.body_treeid[b] < 0:
                    axis = d.xmat[b].reshape(3, 3).T @ (n * [-1, 1, 1])
                    delta = v @ (axis * [-1, 1, 1]) + (d.xpos[b] * [-100, 100, 100] - p) @ n
                    if mid >= 0 and m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX and abs(delta.max()) < 0.01:
                        if studio and 0 < m.mat_roughness[mid] < 0.2:
                            self.polished = True
                        reflectivity[id(part)] = float(m.mat_reflectance[mid])
                    if delta.max() <= 0.01:
                        continue
                elif studio and m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX and np.allclose(m.geom_pos[g], 0):
                    if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mj.mjtJoint.mjJNT_FREE:
                        boxes.append(g)
                targets.append(part)
                colors.append([*mat(m, g)[:3], 1.0])
            if targets and any(reflectivity.values()):
                scale = 32 if self.polished else 64
                # Approximate diffuse color bleeding from centered free boxes.
                if self.polished and boxes:
                    self.bounce = dev(np.int32([ids.index(m.geom_bodyid[g]) for g in boxes]))
                    self.radius2 = dev(np.float32((100 * m.geom_size[boxes].mean(1)) ** 2)).view(
                        1, -1, 1, 1, 1
                    )
                    self.absorb = dev(np.float32([1 - mat(m, g)[:3] for g in boxes])).view(1, -1, 3, 1, 1)
                self.mirror = T2(targets, max(32, size // scale * 16), cams, m, ids=ids, flat=colors)
                self.normal = dev(np.float32(n)).view(1, 3, 1, 1)
                self.offset = float(p @ n)
                matrix = np.eye(4)
                matrix[:3, :3] -= 2 * np.outer(n, n)
                matrix[:3, 3] = 2 * self.offset * n
                self.matrix = dev(np.float32(matrix))
                self.flip = dev(np.float32([-1, 1, 1, 1]))
        self.main = T2(opaque, size, cams, m, ids=ids, reflectivity=reflectivity)
        self.passes = [r for r in (self.main, self.glass, self.mirror) if r is not None]

    def reflect(self, rgb, depth, p, eye, ray, reflectivity):
        if self.mirror is not None:
            count = len(eye)
            # Mirror camera to world, then compensate the reversed winding and image X.
            pose = p[-count:].view(-1, 4, 4)
            mirrored = (self.matrix @ pose) * self.flip
            tint, z = self.mirror.flat_draw(p, mirrored.reshape(-1, 16))
            plane_dist = (eye * self.normal).sum(1, True) - self.offset
            cosine = -(ray * self.normal).sum(1, True)
            on_top = (plane_dist - cosine * depth[:, None] * 100).abs() < 0.025
            # Reject samples between the reflected eye and the plane before filtering.
            low = F.interpolate(cosine, size=z.shape[-2:], mode="bilinear", align_corners=False)
            z = z.flip(-1)
            visible = (z * low > plane_dist) & (z < 1.0e6)
            reflected = tint.flip(-1) * visible
            if not self.polished:
                reflected = F.avg_pool2d(reflected, 5, 1, 2, count_include_pad=False)
            reflected = F.interpolate(reflected, size=depth.shape[-2:], mode="bilinear", align_corners=False)
            valid = on_top & (plane_dist > 0) & (cosine > 0)
            weight = valid.float() * reflectivity[:, None]
            rgb = (
                rgb + (reflected[:, :3] * (0.92 if self.polished else 0.62) - rgb * reflected[:, 3:]) * weight
            )
            if self.bounce is not None:
                # Sample the plane at quarter resolution; keep the final receiver mask pixel accurate.
                rays = F.interpolate(ray, scale_factor=0.25, mode="bilinear", align_corners=False)
                t = plane_dist / (-(rays * self.normal).sum(1, True)).clamp_min(0.01)
                points = eye + rays * t
                centers = p.index_select(0, self.bounce)[:, 3:12:4].view(1, -1, 3, 1, 1)
                dist2 = (points[:, None] - centers).square().sum(2, True)
                falloff = self.radius2 / (self.radius2 + 0.3 * dist2)
                tint = (falloff.square() * self.absorb).sum(1).clamp_max(1)
                tint = F.interpolate(tint, size=depth.shape[-2:], mode="bilinear", align_corners=False)
                rgb = rgb * (1 - 0.6 * tint * valid * (reflectivity[:, None] > 0))
        return rgb

    def overlay(self, rgb, depth, label, p):
        if self.glass is not None:
            panes, z = self.glass.flat_draw(p)
            front = (z[:, 0] < depth * 100) & (z[:, 0] < 1.0e6)
            alpha = panes[:, 3:4] * front[:, None]
            rgb = rgb + (panes[:, :3].square() * panes[:, 5:6] - rgb) * alpha
            depth = torch.where(front, z[:, 0] * 0.01, depth)
            if label:
                label = [torch.where(front, panes[:, 4], label[0])]
        return rgb, depth, label
