"""Deferred X5 studio materials on the same Ascend stream as the T2 depth pass."""
import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fineline import ground_lighting, rear_aperture
from npu_normals import LinkNormals
from physx_light import normalized
from physx_surface import TableFinish


def _attributes(mesh):
    """Bake a local position-to-UV affine map per triangle, preserving face-varying seams."""
    a, b, c = np.asarray(mesh.vertices, np.float64)[mesh.faces].transpose(1, 0, 2)
    x, y = b - a, c - a
    n = np.cross(x, y)
    attr = np.zeros((len(a), 11), np.float32)
    attr[:, :3] = normalized(n)
    if mesh.texture is not None:
        s, t, u = np.asarray(mesh.uv).transpose(1, 0, 2)
        inv = 1. / np.maximum((n * n).sum(axis=1), 1.e-30)
        planes = ((t - s)[:, :, None] * np.cross(y, n)[:, None, :]
                  + (u - s)[:, :, None] * np.cross(n, x)[:, None, :]) * inv[:, None, None]
        attr[:, 3:9] = planes.reshape(-1, 6)
        attr[:, 9:] = s - (planes * a[:, None, :]).sum(axis=2)
    return attr


def _gather(rows, ids):
    return rows.index_select(0, ids.reshape(-1)).reshape(*ids.shape, -1)


def _sample(pixels, x, y, w, h, start=0):
    """Bilinear lookup in a packed atlas, with wrapping local to each material."""
    u, v = x.floor(), y.floor()
    dx, dy = (x - u).unsqueeze(-1), (y - v).unsqueeze(-1)
    u = u - (u / w).floor() * w
    v = v - (v / h).floor() * h
    u1 = torch.where(u + 1 < w, u + 1, 0.)
    v1 = torch.where(v + 1 < h, v + 1, 0.)

    def read(i, j):
        return _gather(pixels, (start + j * w + i).int())

    top = read(u, v) * (1 - dx) + read(u1, v) * dx
    bottom = read(u, v1) * (1 - dx) + read(u1, v1) * dx
    return top * (1 - dy) + bottom * dy


def _sky(image, direction):
    x, y, z = direction.unbind(-1)
    u = torch.atan2(x, y) * (128 / math.pi) + 128
    v = 63.5 - torch.asin(z.clamp(-1, 1)) * (127 / math.pi)
    return _sample(image, u, v, 256, 128)


def _local(xyz, pose):
    """World points to object space, with one rigid matrix per pixel or per image."""
    delta = xyz - pose[..., :3, 3]
    return (delta.unsqueeze(-1) * pose[..., :3, :3]).sum(-2)


def _rotate(vectors, pose):
    return (vectors.unsqueeze(-2) * pose[..., :3, :3]).sum(-1)


class StudioShader:
    """Device texture atlas and material constants from the same USD/MDL inputs as StudioView."""

    def __init__(self, meshes, assets, layout, light, device):
        def upload(values):
            return torch.as_tensor(np.ascontiguousarray(values, np.float32), device=device)

        atlas, attrs, owners, records = [], [], [], []
        slots = {}
        offset = 0
        ground = meshes.get("room_ground")
        floor_finish = "Fineline" if ground else "ParquetFloor"
        for i, (name, mesh) in enumerate(meshes.items()):
            attrs.append(_attributes(mesh))
            owners.append(np.full(len(mesh.faces), i, dtype=np.int32))
            if name == "table":
                self.table_id = i
            if not ground and mesh.finish == "ParquetFloor":
                # The white underlay is coplanar with the parquet. Project the
                # largest plank face's UV basis across both winners of a depth tie.
                a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
                face = np.linalg.norm(np.cross(b - a, c - a), axis=1).argmax()
                self.floor_uv = upload(attrs[-1][face, 3:])
                self.floor_z = float(a[face, 2])
            texture = None if mesh is ground else mesh.texture
            key = id(texture) if texture is not None else mesh.color
            if key not in slots:
                if texture is None:
                    texture = np.rint(np.array(mesh.color) * 255).reshape(1, 1, 3)
                elif not name.startswith("room_"):
                    edge = 768 if name == "table" else 512
                    texture = cv2.resize(texture, (edge, edge), interpolation=cv2.INTER_AREA)
                h, w = texture.shape[:2]
                slots[key] = (offset, w, h)
                atlas.append(texture.reshape(-1, 3))
                offset += w * h
            records.append((*slots[key], mesh.roughness, mesh.metallic, name.startswith("block_"),
                            mesh.finish == "WoodWall", mesh.finish == floor_finish))
        if not ground and not hasattr(self, "floor_uv"):
            raise ValueError("Expected Simple_Room_nolight with a ParquetFloor material")
        if offset >= 2**24:
            raise ValueError("X5 texture atlas exceeds exact FP32 addressing")
        self.link_normals = LinkNormals(meshes, assets, device)
        self.fabric = None
        if "target" in meshes:
            if next(iter(meshes)) != "target":
                raise ValueError("The deforming garment must be first in the T2 geometry pack")
            roughness = meshes["target"].roughness_map
            self.fabric = upload(roughness.reshape(-1, 1)) / 255
            self.fabric_height, self.fabric_width = roughness.shape
        else:
            blocks = [meshes[f"block_{i}"] for i in range(3)]
            self.block_ids = torch.as_tensor([list(meshes).index(f"block_{i}") for i in range(3)],
                                             dtype=torch.int32, device=device)
            self.radii = upload([np.ptp(m.vertices, axis=0).max() * .5 for m in blocks])
            self.paint = upload([np.mean((m.texture / 255.) ** 2.2, (0, 1)) for m in blocks])
        self.materials = upload(records)
        self.colors = upload(np.concatenate(atlas))
        self.attrs = upload(np.concatenate(attrs))
        self.owners = torch.as_tensor(np.concatenate(owners), device=device)

        table = layout["Table"]
        finish = TableFinish(assets / "Material" / table["default"], table["scale"])
        self.maps = upload(np.concatenate((finish.normal, finish.orm), axis=2).reshape(-1, 6)) / 255
        self.scale = upload([1., -1.] / finish.scale)
        self.micro = upload([.39, .39, 1.])
        self.tint = upload(finish.tint * [1., .71, .69])
        self.polish = upload([1., .95, .87])
        sky = light.sky[:, ::-1].copy()
        self.sky = upload(sky.reshape(-1, 3))
        sharp = cv2.GaussianBlur(sky, (0, 0), 1.1)
        broad = cv2.GaussianBlur(sky, (0, 0), 13.)
        self.environment = upload(np.concatenate((sharp, broad), axis=2).reshape(-1, 6))
        self.overhead = upload(sky[:12].mean(axis=(0, 1)) * [1., 1., .79])
        self.sun = upload(light.sun)
        bias = [0., .5, .12] if ground else [.10, .52, .14]
        self.floor_key = upload(normalized(.5 * light.sun + np.array(bias)))
        if ground:
            self.window = rear_aperture(meshes)
            surface = ground.texture
            self.floor_uv = None
        else:
            maps = assets / "Room" / layout["Room"]["default"] / "SubUSDs/textures"
            floor = [TableFinish.read(maps / f"Parquet_{name}.png") for name in ("Color", "Normal", "Rough", "AO")]
            surface = np.concatenate((floor[0], floor[1], floor[2][..., :1], floor[3][..., :1]), axis=2)
        self.floor_maps = upload(surface.reshape(-1, 8)) / 255
        self.filters = {}
        for sigma, stride in ((1.92, 1), (6.144, 2), (20.736, 8), (3.2, 1), (11., 4), (22., 8), (.74, 1)):
            radius = 1 if sigma == .74 else round(3 * sigma / stride)
            self.filters[sigma] = (upload(cv2.getGaussianKernel(2 * radius + 1, sigma / stride)), stride)
        self.luma = upload([.299, .587, .114])

    def update_garment(self, mesh):
        """Rebuild UV and smooth normal interpolation planes after deformation."""
        self.attrs[:len(mesh.faces)].copy_(torch.as_tensor(_attributes(mesh), device=self.attrs.device))
        self.link_normals.update_fabric(mesh)

    def _blur(self, image, sigma):
        # Broad soft shadows need far fewer samples at a coarser scale.
        kernel, stride = self.filters[sigma]
        data = image.reshape(-1, 1, *image.shape[-2:])
        if stride != 1:
            data = F.avg_pool2d(data, stride)
        radius = len(kernel) // 2
        data = F.pad(data, (radius,) * 4, mode="reflect")
        data = F.conv2d(data, kernel.reshape(1, 1, 1, -1))
        data = F.conv2d(data, kernel.reshape(1, 1, -1, 1))
        if stride != 1:
            data = F.interpolate(data, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return data.reshape(image.shape)

    def set_shadows(self, underside, depth, light):
        """Cache contact occlusion and directional light depth once per distinct set of poses."""
        strength = 0.
        for height, sigma, opacity in ((.009, 1.92, 1.6), (.055, 6.144, 1.), (.23, 20.736, .82)):
            footprint = ((underside > 0) & (underside < 4. + height)).float()
            strength += opacity * self._blur(footprint, sigma)
        self.contact = (-strength).exp().reshape(-1, 1)
        self.depth, self.light = depth, light

    def _shadow(self, xyz, ids):
        points = _local(xyz, self.light)
        x, y = (points[..., :2] * 2400 / points[..., 2:].clamp_min(.01) + 383.5).round().unbind(-1)
        index = (768 * y.clamp(0, 767) + x.clamp(0, 767)).int()
        z = _gather(self.depth.reshape(-1, 1), index)[..., 0]
        gap = points[..., 2] - z
        valid = ((x >= 0) & (x < 768) & (y >= 0) & (y < 768)
                 & (z > 0) & (ids <= self.table_id) & (gap > .002))
        shadow = 0.
        for limit, sigma, opacity in ((.08, 3.2, .84), (.29, 11., .62), (float("inf"), 22., .29)):
            shadow += self._blur((valid & (gap < limit)).float(), sigma) * opacity
            valid = valid & (gap >= limit)
        return shadow.clamp_max(1.)[..., None]

    def mirror(self, depth):
        """Blur reflected coverage and the depth of the occluding surfaces."""
        mask = (depth > 0).float()
        return self._blur(mask, 3.2), self._blur(mask, 22.), self._blur(depth, 22.)

    def _table_visibility(self, mirrored, depth):
        # A longer reflected path yields a broader, fainter silhouette.
        sharp, broad, distance = mirrored
        hit_depth = distance / broad.clamp_min(1.e-5)
        gap = (hit_depth - depth).clamp_min(0.)
        blend = (gap / hit_depth.clamp_min(.001) * 8).clamp_max(1.)
        mask = sharp * (1 - blend) + broad * blend
        return (1 - .91 * mask * (.004 / (.004 + gap.square())))[..., None]

    def _metal(self, poses, xyz, reflection, spec):
        """Approximate nearby blocks as glossy reflectors with their mean linear albedo."""
        bounce = .004 * self.tint * (-reflection[..., 2:]).clamp_min(0.)
        if self.fabric is not None:
            return spec * .295 + bounce
        centers = poses.index_select(0, self.block_ids)[:, :3, 3]
        delta = centers - xyz[..., None, :]
        distance2 = (delta * delta).sum(-1)
        along = (delta * reflection[..., None, :]).sum(-1)
        radius2 = self.radii.square()
        spread = (.25 * along).square()
        cover = ((radius2 - (distance2 - along.square())) / (spread + 1.e-6) + .5).clamp(0, 1)
        cover = cover * (radius2 / (radius2 + spread)) * (along > 0).float()
        near = (.08**2 / (.08**2 + distance2)).amax(-1, keepdim=True)
        ambient = (spec * .295 + bounce) * (1 - .94 * near)
        return ambient + (cover[..., None] * self.paint).sum(-2) * .018

    def shade(self, depth, triangles, batch, mirrored):
        """Reconstruct positions on the winning triangles and shade in linear RGB."""
        h, w = depth.shape
        camera = batch.world_from_camera.reshape(4, 4)
        poses = batch.poses.reshape(-1, 4, 4)
        rx = batch.rays[0, :w].expand(h, w)
        ry = batch.rays[0, w + 1:w + 1 + h, None].expand(h, w)
        rays = _rotate(torch.stack((rx, ry, torch.ones_like(rx)), -1), camera)
        xyz = rays * depth[..., None] + camera[:3, 3]

        miss = triangles == 2147483647
        ids = torch.where(miss, 0, triangles)
        owner = self.owners.index_select(0, ids.reshape(-1)).reshape(h, w)
        local = _gather(batch.poses, owner).reshape(h, w, 4, 4)
        attr = _gather(self.attrs, ids)
        points = _local(xyz, local)
        normals = _rotate(self.link_normals.sample(ids, points, attr[..., :3]), local)
        uv = (points.unsqueeze(-2) * attr[..., 3:9].reshape(h, w, 2, 3)).sum(-1) + attr[..., 9:]
        slot, tw, th, rough, metal, block, wood, floor = _gather(self.materials, owner).unbind(-1)
        rgb = _sample(self.colors, uv[..., 0] * tw - .5, (1 - uv[..., 1]) * th - .5, tw, th, slot)
        base = (rgb.round() / 255).pow(2.2)
        table = poses[self.table_id]
        top = ((owner == self.table_id) & ((normals * table[:3, 2]).sum(-1) > .99))[..., None]
        x, y = ((points[..., :2] * self.scale + .5) * 1024 - .5).unbind(-1)
        maps = _sample(self.maps, x, y, 1024, 1024)
        micro = F.normalize((maps[..., :3] * 2 - 1) * self.micro, dim=-1)
        normals = torch.where(top, _rotate(micro, table), normals)
        base = torch.where(top, base * self.tint, base)
        rough = torch.where(top, maps[..., 4:5], rough[..., None])
        if self.fabric is not None:
            fw, fh = self.fabric_width, self.fabric_height
            texture = _sample(self.fabric, uv[..., 0] * fw - .5, (1 - uv[..., 1]) * fh - .5, fw, fh)
            rough = torch.where((owner == 0)[..., None], texture, rough)
        metal = torch.where(top, maps[..., 5:6], metal[..., None])

        view = -F.normalize(rays, dim=-1)
        nv = (normals * view).sum(-1, keepdim=True)
        normals = torch.where(nv < 0, -normals, normals)
        nv = nv.abs().clamp_max(1.)
        reflection = 2 * nv * normals - view
        # Approximate the finite studio light's parallax over the work surface.
        probe = F.normalize(reflection + .15 * (xyz - table[:3, 3]) + .16 * self.sun, dim=-1)
        fine, broad = _sky(self.environment, torch.where(top, probe, reflection)).chunk(2, dim=-1)
        blend = ((rough - .18) / .17).clamp(0., 1.)
        env = fine * (1 - blend) + broad * blend
        shadow = self._shadow(xyz, owner)
        facing = (normals * self.sun).sum(-1, keepdim=True).clamp_min(0.)
        diffuse = .40 + .82 * facing * (1 - .58 * shadow)
        diffuse = torch.where(top, diffuse * 2.72, diffuse)
        block, wood, floor = (x[..., None] > 0 for x in (block, wood, floor))
        room = (owner > self.table_id)[..., None]
        diffuse = torch.where(block, .66 + .62 * facing * (1 - .4 * shadow), diffuse)
        side = normals[..., :1].abs()
        diffuse = torch.where(room, .45 + .4 * side * facing, diffuse)
        panel = .18 + .055 * reflection[..., :1] + side * (.20 + 1.2 * facing)
        diffuse = torch.where(wood, panel, diffuse)
        if self.floor_uv is not None:
            floor = floor | (room & (xyz[..., 2:] < self.floor_z + .012))
            uv = (xyz[..., None, :] * self.floor_uv[:6].reshape(2, 3)).sum(-1) + self.floor_uv[6:]
        grain = _sample(self.floor_maps, uv[..., 0] * 1024 - .5, (1 - uv[..., 1]) * 1024 - .5, 1024, 1024)
        base = torch.where(floor, grain[..., :3].pow(2.2), base)
        f0 = .04 * (1 - metal) + base * metal
        fresnel = f0 + (torch.maximum(1 - rough, f0) - f0) * (1 - nv).pow(5)
        spec = fresnel * env * (1 - .47 * shadow) * .30
        pole = .06 * self.overhead * reflection[..., 2:].clamp_min(0).pow(6) * (1 - .5 * shadow)
        table_spec = (spec * self.polish + pole) * self._table_visibility(mirrored, depth)
        spec = torch.where(top, table_spec, spec)
        spec = torch.where(room, spec * .45, spec)
        spec = torch.where(block, spec * .42, spec)
        normal = F.normalize(grain[..., 3:6] * 2 - 1, dim=-1)
        reflected = 2 * (normal * view).sum(-1, keepdim=True) * normal - view
        if self.floor_uv is None:
            ambient, highlight = ground_lighting(xyz, reflected, normal, view, grain, self.window, self.floor_key)
        else:
            ambient = (.11 + .08 * xyz[..., :1]).clamp(.03, .14) * .70 * grain[..., 7:8]
            cosine = (reflected * self.floor_key).sum(-1, keepdim=True).clamp(0, 1)
            exponent = 2 / grain[..., 6:7].clamp(.15, .8).square() - 2
            falloff = (1 - cosine) * exponent
            highlight = (.34 * torch.exp(-falloff.square()) + .025 * cosine.pow(3.)) * grain[..., 7:8]
        diffuse = torch.where(floor, ambient, diffuse)
        spec = torch.where(floor, highlight, spec)
        spec = torch.where(metal > .7, self._metal(poses, xyz, reflection, spec), spec)
        diffuse = torch.where(metal > .7, diffuse * .18, diffuse)
        linear = base * (1 - metal) * diffuse + spec
        bright = (linear - .46).clamp_min(0.)
        linear = linear + bright / (1 + bright / .54) - bright
        if self.fabric is not None:
            # Two-sided diffuse and fibre highlights calibrated on flat fabric.
            cloth_light = .85 + .69 * facing * (1 - .57 * shadow)
            fibre = .205 * (1 - .62 * shadow) + .05 * (1 - nv).square()
            cloth = base * cloth_light + fibre + spec
            excess = (cloth - .74).clamp_min(0.)
            cloth = cloth - excess + excess / (1 + excess / .26)
            linear = torch.where((owner == 0)[..., None], cloth, linear)
        x, y = ((points[..., :2] + 1) * 384 - .5).unbind(-1)
        occlusion = _sample(self.contact, x, y, 768, 768)
        linear = torch.where(top, linear * occlusion, linear)
        linear = torch.where(miss[..., None], _sky(self.sky, -view), linear)
        image = (255 * linear.clamp(0, 1).pow(1 / 2.2)).round()
        # Suppress isolated subpixel glints on the faceted black X5 housings.
        padded = F.pad(image.permute(2, 0, 1)[None], (1,) * 4, mode="replicate")[0].permute(1, 2, 0)
        across = torch.maximum(padded[1:-1, :-2], padded[1:-1, 2:])
        along = torch.maximum(padded[:-2, 1:-1], padded[2:, 1:-1])
        image = torch.minimum(image, torch.maximum(across, along) + 12)
        gray = (image * self.luma).sum(-1).round()[None, None]
        contrast = F.max_pool2d(gray, 3, 1, 1) + F.max_pool2d(-gray, 3, 1, 1)
        weight = ((contrast[0, 0] - 22) / 100).clamp(.58, .85)[..., None]
        soft = self._blur(image.permute(2, 0, 1), .74).permute(1, 2, 0).round()
        return (image * (1 - weight) + soft * weight).round().byte()
