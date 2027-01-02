"""Frame and camera inputs shared by the rendering pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CameraView:
    name: str
    intrinsics: tuple[float, float, float, float]
    world_from_camera: np.ndarray
    height: int
    width: int
    cull: float = 0.0
    near: float | None = None
    cull_exempt: bool = True
    far: float | None = None
    q_ros: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Frame:
    step: int
    poses: np.ndarray
    views: tuple[CameraView, ...]
    entity_rgb: np.ndarray | None = None


def frame_filename(step: int, camera: str) -> str:
    return f"frame{step}_{camera.replace('/', '__')}.npz"


def pose7_to_mat(poses: np.ndarray, *, normalize: bool) -> np.ndarray:
    """Convert body-frame xyz + wxyz poses using the exporter arithmetic."""
    p = np.asarray(poses, np.float64)
    q = p[..., 3:]
    if normalize:
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    matrices = np.zeros(p.shape[:-1] + (4, 4))
    matrices[..., 3, 3] = 1
    matrices[..., 0, 0] = 1 - 2 * (y * y + z * z)
    matrices[..., 0, 1] = 2 * (x * y - w * z)
    matrices[..., 0, 2] = 2 * (x * z + w * y)
    matrices[..., 1, 0] = 2 * (x * y + w * z)
    matrices[..., 1, 1] = 1 - 2 * (x * x + z * z)
    matrices[..., 1, 2] = 2 * (y * z - w * x)
    matrices[..., 2, 0] = 2 * (x * z - w * y)
    matrices[..., 2, 1] = 2 * (y * z + w * x)
    matrices[..., 2, 2] = 1 - 2 * (x * x + y * y)
    matrices[..., :3, 3] = p[..., :3]
    return matrices
