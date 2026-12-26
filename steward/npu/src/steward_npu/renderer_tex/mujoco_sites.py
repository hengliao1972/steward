"""MuJoCo sites that write depth and segmentation without contributing RGB."""

import numpy as np


def _cylinder(radius, half_length, slices, stacks):
    """Triangulate the sides and caps with the requested MuJoCo quality."""
    angle = np.arange(slices) * (2 * np.pi / slices)
    ring = radius * np.column_stack((np.cos(angle), np.sin(angle)))
    z = np.linspace(half_length, -half_length, stacks + 1)
    vertices = np.column_stack((np.tile(ring, (stacks + 1, 1)), np.repeat(z, slices)))
    first = np.arange(slices * stacks).reshape(stacks, slices)
    following = np.roll(first, -1, axis=1)
    sides = np.stack((first, first + slices, following + slices,
                      first, following + slices, following), axis=2).reshape(-1, 3)
    top = np.column_stack((np.full(slices, len(vertices)), first[0], following[0]))
    bottom = np.column_stack((np.full(slices, len(vertices) + 1), following[-1] + slices, first[-1] + slices))
    return (np.vstack((vertices, [0, 0, half_length], [0, 0, -half_length])),
            np.vstack((sides, top, bottom)))


def depth_site_pack(model, option, exporter, near, *, gl8=False):
    """Export negative-alpha sites in local coordinates, without touching RGB geometry."""
    import mujoco

    ids, vertices, faces, owners, codes = [], [], [], [], []
    offset = 0
    quality = model.vis.quality
    for i in range(model.nsite):
        if not option.sitegroup[model.site_group[i]] or exporter.site_color(model, i)[3] >= 0:
            continue
        kind, size = model.site_type[i], model.site_size[i]
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            stacks = quality.numstacks
            if not gl8:
                # Legacy projection needs shorter triangles for slender markers.
                stacks = max(stacks, min(256, int(np.ceil(size[1] / (16 * size[0])))))
            v, f = _cylinder(size[0], size[1], quality.numslices, stacks)
        elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            radii = size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else [size[0]] * 3
            v, f = exporter.MD._sphere(*radii, quality.numslices, quality.numstacks)
        else:
            v, f = exporter.site_mesh(model, i)
        vertices.append(v)
        faces.append(f + offset)
        owners.append(np.full(len(v), len(ids), np.int32))
        codes.append(np.full(len(f), -1 - i, np.int32))
        ids.append(i)
        offset += len(v)
    if not ids:
        return (), None
    return tuple(ids), dict(V=np.concatenate(vertices), F=np.concatenate(faces).astype(np.int32),
                            vobj=np.concatenate(owners), tri_geom=np.concatenate(codes),
                            ent_cls=np.zeros(len(ids), np.int32), near=near)


def site_transforms(data, ids):
    """Read current site poses, including motion of the end effector."""
    index = np.asarray(ids)
    poses = np.tile(np.eye(4), (len(ids), 1, 1))
    poses[:, :3, :3] = data.site_xmat[index].reshape(-1, 3, 3)
    poses[:, :3, 3] = data.site_xpos[index]
    return poses


def merge_sites(depth, ids, site_depth, site_ids, far):
    """Depth-test markers against the scene and update both output buffers together."""
    import torch

    hit = (site_ids[..., 1] != -1) & (site_depth < far)
    nearer = hit & ((ids[..., 1] == -1) | (site_depth < depth))
    return torch.where(nearer, site_depth, depth), torch.where(nearer[..., None], site_ids, ids)


class DepthSitePass:
    """A small geometry-only NPU batch independent of color, shadows and reflections."""

    def __init__(self, path, vendor, budget, *, gl8=False):
        from types import SimpleNamespace

        import torch
        from proxy2real_render.pipeline import Renderer

        from .codes import segmentation_tables

        with np.load(path) as pack:
            self.count = len(pack["ent_cls"])
            self.codes = torch.tensor(segmentation_tables(pack["tri_geom"]), device="npu:0")
        episode = SimpleNamespace(benchmark="steward", hbm_budget_bytes=budget, geometry=path,
                                  poses=np.zeros((1, self.count, 7)))
        self.raster = Renderer(episode, vendor, geometry_only=True, gl8=gl8)

    def apply(self, view, poses, depth, ids, far):
        """Rasterize at the same pixel centers as the main view."""
        import torch
        from proxy2real_render.scene import Frame

        poses = np.asarray(poses, dtype=np.float64)
        if poses.shape != (self.count, 4, 4):
            raise ValueError("Depth site pose count does not match the exported geometry")
        inputs = self.raster.prepare_views(Frame(0, poses, (view,)))
        image = self.raster.render(inputs, skip_color=True)[0]
        site_ids = self.codes[image.triangle_raw.long().clamp(max=len(self.codes) - 1)]
        site_depth = image.depth_raw_bits.int().view(torch.float32)
        return merge_sites(depth, ids, site_depth, site_ids, far)

    def close(self):
        self.raster.close()
