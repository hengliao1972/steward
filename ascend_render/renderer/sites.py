"""MuJoCo site markers, drawn after color history and before sample resolve."""

import sys
from math import hypot

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import ROOT
from .strip import Renderer, Scene, dev

sys.path.insert(0, str(ROOT.parent / "steward/npu/src"))
from steward_npu.renderer_tex.scene_export import _load_exporter


class Sites:
    def __init__(self, cams, size, body_ids, fusion):
        self.exporter = _load_exporter()[0]
        self.groups = mj.MjvOption().sitegroup.copy()
        self.body_ids = body_ids
        self.cams, self.size, self.fusion = cams, size, fusion
        self.render = None if fusion else Renderer(size)
        self.key = None
        self.scene = None

    def _mesh(self, m, i, slot):
        v, f = self.exporter.site_mesh(m, i)
        # T2 uses flat face normals. Only strip needs duplicated corners.
        a, b, c = v[f].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a) * [-1, 1, 1]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        if self.fusion:
            return (i, v * [-100, 100, 100], None, None, f), np.float32(
                np.column_stack((normals, np.full(len(f), slot + 1)))
            )
        vertices = v[f.ravel()] * [-100, 100, 100]
        attrs = np.zeros((len(vertices), 4))
        attrs[:, 3] = slot + 1
        return i, vertices, np.repeat(normals, 3, axis=0), attrs, np.arange(f.size).reshape(-1, 3)

    def inputs(self, m, d):
        rgba = m.site_rgba.copy()
        for i in np.flatnonzero(m.site_matid >= 0):
            rgba[i] = self.exporter.site_color(m, i)
        ids = np.flatnonzero(self.groups[m.site_group] & (rgba[:, 3].astype(float) >= 0.01))
        key = ids.tobytes(), m.site_size[ids].tobytes(), m.site_type[ids].tobytes()
        self.changed = key != self.key
        if self.changed:
            parts = [self._mesh(m, i, j) for j, i in enumerate(ids)]
            if self.fusion and self.scene:
                self.scene.close()
            if self.fusion and parts:
                from .fusion import T2

                geo, flat = zip(*parts)
                self.scene = T2(geo, self.size, self.cams, m, flat=flat)
                self.offset = dev(np.arange(len(self.cams), dtype=np.int32) * len(ids))[:, None, None]
            else:
                self.scene = Scene(parts) if parts else None
            self.key = key
        # Fixed-size graph input even when previously hidden markers become visible.
        n = len(ids)
        table = np.zeros((m.nsite, 4), np.float32)
        table[:n, :3] = np.floor(rgba[ids, :3].clip(0, 1) * 255 + 0.5)
        table[:n, 3] = m.site_bodyid[ids] if self.body_ids else -2 - ids
        if self.fusion:
            poses = np.zeros((m.nsite + len(self.cams), 16), np.float32)
            if n:
                poses[: n + len(self.cams)] = self.scene.matrices(d, sites=True)
        else:
            poses = np.zeros((m.nsite, 7), np.float32)
            if n:
                poses[:n, :3] = d.site_xpos[ids] * [-100, 100, 100]
                q = Rotation.from_matrix(d.site_xmat[ids].reshape(-1, 3, 3)).as_quat()
                poses[:n, 3:] = q * [1, -1, -1, 1]
        return poses, table

    def overlay(self, rgb, depth, label, cam, poses, table):
        if not self.scene:
            return rgb, depth, label
        n = len(self.scene.ids)
        light = (-0.3 * cam[:, 3:6] + 0.6 * cam[:, 6:9] - 0.74 * cam[:, 9:12]) / hypot(0.3, 0.6, 0.74)
        if self.fusion:
            attr, distance = self.scene.flat_draw(poses[: n + len(self.cams)])
            x, y, z, slot = attr.unbind(1)
            distance = distance[:, 0]
            orient = poses[:n].view(n, 4, 4)[:, :3, :3]
            local = (orient[None] * light[:, None, :, None]).sum(2)
            # Coalesce color, label and the light in each site's local frame in a single lookup.
            table = torch.cat((table[None, :n].expand(len(cam), -1, -1), local, local[:, :, :1]), -1).reshape(
                -1, 8
            )
            index = (slot - 1).clamp_min(0).int() + self.offset
            data = table.index_select(0, index.flatten()).view(*depth.shape, 8).permute(0, 3, 1, 2)
            a, b, c = data[:, 4:7].unbind(1)
        else:
            hits = self.render.draw(self.scene, poses[None, :n], cam)
            x, y, z, distance = hits.unbind(-1)
            slot = (x * 0.25).round()
            x = x - slot * 4
            a, b, c = light[:, :, None, None].unbind(1)
            index = (slot - 1).clamp(0, n - 1).int()
            data = table.index_select(0, index.flatten()).view(*depth.shape, 4).permute(0, 3, 1, 2)
        front = (slot > 0) & (distance < depth * 100)
        factor = 0.3 + 0.7 * (x * a + y * b + z * c).abs()
        color = ((data[:, :3] * factor[:, None] + 0.5).floor() / 255).square()
        if label:
            label = [torch.where(front, data[:, 3], label[0])]
        return torch.where(front[:, None], color, rgb), torch.where(front, distance * 0.01, depth), label
