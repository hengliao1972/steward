"""TCP targets on WSim's planar surrogate of a benchmark body, in its base frame."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from steward.ego.kinematics import _link_pose
from steward.ego.motion_errors import OutOfReach
from steward.math3d import matrix_from_quat, pose_compose


class PlanarTcp:
    """Resolve only poses the surrogate's actuated slides and wrist can reach."""

    def __init__(self, model, limits, link):
        self.model = model
        self.link = link
        self.names = [name for name in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch") if name in limits]
        self.bounds = tuple([limits[name][bound] for name in self.names] for bound in ("lo", "hi"))
        hand = next(x for x in model["body"]["links"] if x["id"] == link)
        self.offset = next((a["value"]["tcp-offset"] for a in hand["affordances"]
                            if isinstance(a["value"], dict) and "tcp-offset" in a["value"]), None)

    def pose(self, joints):
        hand = _link_pose(self.model, joints, self.link)
        return pose_compose(hand, self.offset) if self.offset else hand

    def solve(self, action, joints):
        current = self.pose(joints)
        if action["action"] == "move_tcp_delta":
            position = np.add(current["p"], action["translation"])
            rotation = Rotation.from_rotvec(action["rotation"]).as_matrix() @ matrix_from_quat(current["q"])
        else:
            position = np.array(action["position"])
            rotation = matrix_from_quat(action["orientation"])

        def residual(values):
            actual = self.pose({**joints, **dict(zip(self.names, values, strict=True))})
            angle = Rotation.from_matrix(rotation.T @ matrix_from_quat(actual["q"])).as_rotvec()
            return np.r_[actual["p"] - position, angle]

        seed = np.clip([joints[name] for name in self.names], *self.bounds)
        solved = least_squares(residual, seed, bounds=self.bounds)
        if np.linalg.norm(solved.fun[:3]) > 0.005 or np.linalg.norm(solved.fun[3:]) > 0.05:
            raise OutOfReach("The planar adapter cannot reach this TCP position and orientation")
        return {name: float(q) for name, q in zip(self.names, solved.x, strict=True)}
