"""Adapt planner poses to the control mode reported by the robot."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from steward.math3d import matrix_from_quat, quat_from_matrix


def measured_tcp(header: dict) -> np.ndarray:
    """Read the port's measured tool pose without applying a grasp offset."""
    tcp = header.get("tcpInBase")
    if not isinstance(tcp, dict):
        raise ValueError("TCP delta requires measured tcpInBase")
    p = np.asarray(tcp.get("p"), dtype=float)
    q = np.asarray(tcp.get("q"), dtype=float)
    if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-4):
        raise ValueError("Invalid measured TCP position or quaternion")
    pose = np.eye(4)
    pose[:3, :3] = matrix_from_quat(q / np.linalg.norm(q))
    pose[:3, 3] = p
    return pose


def tcp_action(target, mode: str, header: dict | None = None) -> dict:
    """Encode a base-frame goal as a move_tcp or a base-axis delta."""
    T = np.asarray(target, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6, rtol=0)):
        raise ValueError("Expected a finite homogeneous TCP target")
    R = T[:3, :3]
    # Planner waypoints round each matrix element to five decimal places.
    if np.linalg.det(R) <= 0 or not np.allclose(R.T @ R, np.eye(3), atol=5e-5, rtol=0):
        raise ValueError("Invalid TCP target rotation")
    R = Rotation.from_matrix(R).as_matrix()
    if mode == "absolute":
        return dict(action="move_tcp", frame="base", position=T[:3, 3].tolist(),
                    orientation=list(quat_from_matrix(R)))
    if mode != "delta":
        raise ValueError("Unsupported TCP control mode")
    current = measured_tcp(header or {})
    return dict(action="move_tcp_delta", frame="base",
                translation=(T[:3, 3] - current[:3, 3]).tolist(),
                rotation=Rotation.from_matrix(R @ current[:3, :3].T).as_rotvec().tolist())
