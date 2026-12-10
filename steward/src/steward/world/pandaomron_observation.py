"""The PandaOmron policy proprioception derived from Steward MuJoCo state."""

import numpy as np

from steward.math3d import quat_from_matrix


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    w, *xyz = quat_from_matrix(matrix)
    xyz = np.asarray(xyz)
    if w < 0:
        w, xyz = -w, -xyz
    length = np.linalg.norm(xyz)
    if length < 1e-12:
        return np.zeros(3)
    return (2 * np.arctan2(length, w) / length) * xyz


def policy_state(data) -> list[float]:
    """Return tool-relative pose, finger encoders and base pose in policy order."""
    base = data.site("mobilebase0_center")
    tcp = data.site("gripper0_right_grip_site")
    base_matrix = base.xmat.reshape(3, 3)
    arm_mount = data.body("robot0_right_hand")
    hand_matrix = arm_mount.xmat.reshape(3, 3)
    fingers = [data.joint(f"gripper0_right_finger_joint{i}").qpos[0] for i in (1, 2)]
    return np.concatenate((
        base_matrix.T @ (tcp.xpos - base.xpos),
        _rotation_vector(base_matrix.T @ hand_matrix),
        fingers,
        base.xpos,
        _rotation_vector(base_matrix),
    )).astype(np.float32).tolist()
