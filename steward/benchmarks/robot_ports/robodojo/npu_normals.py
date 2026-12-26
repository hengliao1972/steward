"""Object-space shading normals for rigid X5 links and a deforming garment."""
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch.nn import functional as F


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-30)


def _smooth(vertices, faces, normals):
    """Connect triangle corners only across manifold edges below the crease angle."""
    # The X5 STL export duplicates vertices. Weld only for adjacency, never for rasterization.
    _, weld = np.unique(vertices, axis=0, return_inverse=True)
    start = weld.reshape(-1)[faces]
    end = np.roll(start, -1, axis=1)
    key = np.minimum(start, end).astype(np.int64) * len(vertices) + np.maximum(start, end)
    order = np.argsort(key.ravel())
    pairs = np.flatnonzero(np.diff(key.ravel()[order]) == 0)
    # Reject boundaries, repeated sheets and non-manifold fans.
    pairs = pairs[(np.diff(pairs, prepend=-2) > 1) & (np.diff(pairs, append=len(order)) > 1)]
    left, right = order[pairs], order[pairs + 1]
    aligned = (normals[left // 3] * normals[right // 3]).sum(axis=1) > np.cos(np.deg2rad(25))
    keep = aligned & (start.ravel()[left] == end.ravel()[right])
    left, right = left[keep], right[keep]
    following = np.roll(np.arange(faces.size).reshape(-1, 3), -1, axis=1).ravel()
    i = np.r_[left, following[left]]
    j = np.r_[following[right], right]
    graph = coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(faces.size, faces.size))
    _, groups = connected_components(graph, directed=False)
    points = vertices[faces]
    a, b = np.roll(points, 1, axis=1) - points, np.roll(points, -1, axis=1) - points
    weights = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), (a*b).sum(axis=2))
    sums = np.stack([np.bincount(groups, (weights*x[:, None]).ravel()) for x in normals.T], axis=1)
    return _unit(sums)[groups].reshape(-1, 3, 3)


def _corners(root, name, vertices, faces, normals):
    from pxr import UsdGeom

    body = root.GetChild(name)
    prim = body.GetChild("visuals").GetChild(name).GetChild("node_STL_BINARY_").GetChild("mesh")
    source = UsdGeom.Mesh(prim)
    values = source.GetNormalsAttr().Get()
    mode = source.GetNormalsInterpolation()
    if values is not None and mode in ("faceVarying", "vertex", "varying"):
        corners = np.asarray(values, dtype=np.float64)
        corners = corners.reshape(-1, 3, 3) if mode == "faceVarying" else corners[faces]
        if corners.shape != (len(faces), 3, 3):
            raise ValueError(f"Unexpected X5 normals for {name}")
        # Flat facet exports carry no interpolation data even with faceVarying storage.
        if np.max(np.abs(corners - corners[:, :1])) > 1.e-5:
            cache = UsdGeom.XformCache()
            local = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
            return _unit(corners @ np.linalg.inv(local[:3, :3]).T)
    return _smooth(vertices, faces, normals)


def _coefficients(mesh, corners):
    vertices = np.asarray(mesh.vertices, np.float64)
    a, b, c = vertices[mesh.faces].transpose(1, 0, 2)
    x, y = b-a, c-a
    n = np.cross(x, y)
    u, v, w = corners(vertices, n).transpose(1, 0, 2)
    inv = 1. / np.maximum((n*n).sum(axis=1, keepdims=True), 1.e-30)
    return np.concatenate((a, np.cross(y, n)*inv, np.cross(n, x)*inv, u, v-u, w-u), axis=1)


def _fabric_corners(weld, normals):
    """Share seam normals across the original stitches, without welding a new fold."""
    sums = np.stack([np.bincount(weld.ravel(), np.repeat(k, 3)) for k in normals.T], axis=1)
    smooth = _unit(sums)[weld]
    flat = _unit(normals)[:, None, :]
    # Keep local shading where averaging would blend opposite sides of a fold.
    return np.where((smooth * flat).sum(axis=2, keepdims=True) > .25, smooth, flat)


# The front and bevels of the prismatic finger pads need sharp face normals.
_ARM = {"base_link", *(f"link{i}" for i in range(1, 7))}


class LinkNormals:
    """Share rigid link data between arms and reserve separate rows for moving fabric."""

    def __init__(self, meshes, assets, device):
        from physx_stack import stage_for

        stage = stage_for(assets / "Robots/x5/ARX.usd")
        lookup, rows, offsets = [], [np.zeros((1, 18), np.float32)], {}
        offset = 1
        for key, mesh in meshes.items():
            name = key[2:]
            if key == "target":
                _, weld = np.unique(mesh.vertices, axis=0, return_inverse=True)
                self.stitches = weld.reshape(-1)[mesh.faces]
                self.fabric = slice(offset, offset + len(mesh.faces))
                lookup.append(np.arange(len(mesh.faces), dtype=np.int32) + offset)
                rows.append(self._fabric_rows(mesh))
                offset += len(mesh.faces)
            elif key.startswith(("L_", "R_")) and name in _ARM:
                if name not in offsets:
                    offsets[name] = offset
                    def corners(vertices, normals):
                        return _corners(stage.GetDefaultPrim(), name, vertices, mesh.faces, _unit(normals))

                    rows.append(_coefficients(mesh, corners).astype(np.float32))
                    offset += len(mesh.faces)
                lookup.append(np.arange(len(mesh.faces), dtype=np.int32) + offsets[name])
            else:
                lookup.append(np.zeros(len(mesh.faces), np.int32))
        self.offsets = torch.as_tensor(np.concatenate(lookup), device=device)
        self.rows = torch.as_tensor(np.concatenate(rows), device=device)

    def _fabric_rows(self, mesh):
        return _coefficients(mesh, lambda _, n: _fabric_corners(self.stitches, n)).astype(np.float32)

    def update_fabric(self, mesh):
        self.rows[self.fabric].copy_(torch.as_tensor(self._fabric_rows(mesh), device=self.rows.device))

    def sample(self, ids, points, flat):
        """Interpolate at the winning surface. Preserve flat normals outside the lookup."""
        index = self.offsets.index_select(0, ids.reshape(-1))
        data = self.rows.index_select(0, index).reshape(*ids.shape, 6, 3)
        a, x, y, u, dx, dy = data.unbind(-2)
        delta = points - a
        beta = (delta*x).sum(-1, keepdim=True).clamp(0., 1.)
        gamma = (delta*y).sum(-1, keepdim=True).clamp(0., 1.)
        normal = F.normalize(u + (beta*dx + gamma*dy) / (beta+gamma).clamp_min(1.), dim=-1)
        return torch.where(index.reshape(*ids.shape, 1) > 0, normal, flat)
