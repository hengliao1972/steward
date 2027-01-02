"""Conservative removal of a dominant rigid mesh outside every SAPIEN camera."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OmittedMesh:
    """The dropped contiguous triangle range and its local-space bounding box."""

    owner: int
    begin: int
    end: int
    corners: np.ndarray

    def outside(self, poses, views):
        """A single uncertain camera requires the full mesh for the batch."""
        pose = poses[self.owner]
        world = self.corners @ pose[:3, :3].T + pose[:3, 3]
        for view in views:
            matrix = view.world_from_camera
            x, y, z = ((world - matrix[:3, 3]) @ matrix[:3, :3]).T
            fx, fy, cx, cy = view.intrinsics
            # Enlarge the frustum by two pixels and a metric margin for device rounding.
            if not (z.max() < -1e-4 or (fx * x + (cx + 2) * z).max() < -0.1
                    or ((view.width + 2 - cx) * z - fx * x).max() < -0.1
                    or (fy * y + (cy + 2) * z).max() < -0.1
                    or ((view.height + 2 - cy) * z - fy * y).max() < -0.1):
                return False
        return True

    def restore(self, ids):
        """Convert compact visibility back to original triangle IDs, retaining the miss sentinel."""
        import torch

        valid = (ids >= self.begin) & (ids < np.iinfo(np.int32).max)
        return torch.where(valid, ids + (self.end - self.begin), ids)


def reduce_mesh(vertices, faces, owners, counts):
    """Drop only a verified contiguous rigid part. Preserve order for depth ties."""
    if not counts or sum(counts) != len(faces) or min(counts) <= 0:
        return None
    owner = int(np.argmax(counts))
    size = counts[owner]
    if size < max(250000, len(faces) // 4) or size == len(faces):
        return None
    begin = sum(counts[:owner])
    end = begin + size
    selected = np.flatnonzero(owners == owner)
    if not len(selected):
        return None
    lo, hi = int(selected[0]), int(selected[-1]) + 1
    if len(selected) != hi - lo or faces[begin:end].min() < lo or faces[begin:end].max() >= hi:
        return None
    remaining = np.concatenate((faces[:begin], faces[end:]))
    if ((remaining >= lo) & (remaining < hi)).any():
        return None
    remaining[remaining >= hi] -= hi - lo
    points = vertices[lo:hi]
    lower, upper = points.min(axis=0), points.max(axis=0)
    corners = np.array(np.meshgrid(*zip(lower, upper))).reshape(3, -1).T.astype(np.float64)
    return (OmittedMesh(owner, begin, end, corners), np.concatenate((vertices[:lo], vertices[hi:])),
            remaining, np.concatenate((owners[:lo], owners[hi:])))
