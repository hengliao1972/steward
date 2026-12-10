"""PandaOmron task-space control on Steward's MuJoCo model."""

import mujoco
import numpy as np

PANDAOMRON_ACTION_DT = 0.05


class PandaOmronDrive:
    """Translate a 20 Hz policy frame to actuator inputs at each physics substep."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, rest_arm=None, initial_goal=None):
        self.model = model
        self.data = data
        joints = [model.joint(f"robot0_joint{i}") for i in range(1, 8)]
        self.arm_qpos = np.array([joint.qposadr[0] for joint in joints])
        self.arm_dofs = np.array([joint.dofadr[0] for joint in joints])
        self.arm_actuators = [model.actuator(f"robot0_torq_j{i}").id for i in range(1, 8)]
        self.base_actuators = [model.actuator(f"mobilebase0_actuator_mobile_{axis}").id
                               for axis in ("forward", "side", "yaw")]
        self.finger_actuators = [model.actuator(f"gripper0_right_gripper_finger_joint{i}").id for i in (1, 2)]
        self.torso_actuator = model.actuator("mobilebase0_actuator_torso_height").id
        torso = model.joint("mobilebase0_joint_torso_height")
        self.torso_position = int(torso.qposadr[0])
        self.torso_dof = int(torso.dofadr[0])
        self.base_yaw = int(model.joint("mobilebase0_joint_mobile_yaw").qposadr[0])
        self.initial_yaw = float(data.qpos[self.base_yaw])
        self.rest_arm = data.qpos[self.arm_qpos].copy() if rest_arm is None else np.asarray(rest_arm)
        self.origin = data.site("robot0_right_center")
        self.tool = data.site("gripper0_right_grip_site")
        self.mass = np.empty((model.nv, model.nv))
        self.jacobian = np.empty((6, model.nv))
        self.origin_jacobian = np.empty_like(self.jacobian)
        self.gripper = np.zeros(2)
        self.target_position = np.asarray(initial_goal["position"], dtype=float) if initial_goal is not None else None
        self.target_rotation = np.asarray(initial_goal["rotation"], dtype=float) if initial_goal is not None else None
        self.torso = None
        self.pending = None

    def queue(self, frame, *, base_only: bool = False) -> None:
        action = np.asarray(frame, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("PandaOmron expects 12 finite action values")
        self.pending = (action.copy(), base_only)

    def _setpoints(self, action: np.ndarray, base_only: bool) -> None:
        data = self.data
        origin = self.origin.xmat.reshape(3, 3)
        initializing_base = base_only and self.torso is None
        if initializing_base or action[11] < 0.5 or self.target_position is None:
            self.target_position = origin.T @ (self.tool.xpos - self.origin.xpos)
            self.target_rotation = origin.T @ self.tool.xmat.reshape(3, 3)
        self.target_position += np.clip(action[:3], -1, 1) * 0.05
        delta = np.clip(action[3:6], -1, 1) * 0.5
        angle = np.linalg.norm(delta)
        if angle > 1e-12:
            quat, mat = np.empty(4), np.empty(9)
            mujoco.mju_axisAngle2Quat(quat, delta / angle, angle)
            mujoco.mju_quat2Mat(mat, quat)
            self.target_rotation = mat.reshape(3, 3) @ self.target_rotation

        theta = data.qpos[self.base_yaw] - self.initial_yaw
        c, s = np.cos(theta), np.sin(theta)
        x, y, yaw = action[7:10]
        self.base = np.array([x * c - y * s, x * s + y * c, yaw])
        if initializing_base or not base_only:
            self.torso = data.qpos[self.torso_position] + np.clip(action[10], -1, 1) * 0.05
        if not base_only:
            direction = -1 if action[6] < 0.5 else 1
            self.gripper = np.clip(self.gripper + direction * np.array([-0.2, 0.2]), -1, 1)

    def step(self) -> None:
        model, data = self.model, self.data
        mujoco.mj_step1(model, data)
        if self.pending is not None:
            self._setpoints(*self.pending)
            self.pending = None
        if self.target_position is not None:
            self._drive()
        mujoco.mj_step2(model, data)

    def _drive(self) -> None:
        model, data = self.model, self.data
        origin = self.origin.xmat.reshape(3, 3)
        target = origin @ self.target_rotation
        arm = self.arm_dofs
        mujoco.mj_jacSite(model, data, self.jacobian[:3], self.jacobian[3:], self.tool.id)
        mujoco.mj_jacSite(model, data, self.origin_jacobian[:3], self.origin_jacobian[3:], self.origin.id)
        mujoco.mj_fullM(model, data, self.mass)
        arm_mass = self.mass[np.ix_(arm, arm)]
        jac = self.jacobian[:, arm]
        inverse_times_jac = np.linalg.solve(arm_mass, jac.T)
        inverse_inertia = jac @ inverse_times_jac
        projector = np.eye(len(arm)) - inverse_times_jac @ np.linalg.pinv(inverse_inertia) @ jac
        error = np.concatenate((
            self.origin.xpos + origin @ self.target_position - self.tool.xpos,
            0.5 * np.cross(self.tool.xmat.reshape(3, 3).T, target.T).sum(axis=0),
        ))
        velocity = (self.origin_jacobian - self.jacobian) @ data.qvel
        demand = 150 * error + (2 * np.sqrt(150)) * velocity
        wrench = np.concatenate((np.linalg.pinv(inverse_inertia[:3, :3]) @ demand[:3],
                                 np.linalg.pinv(inverse_inertia[3:, 3:]) @ demand[3:]))
        null_torque = arm_mass @ (10 * (self.rest_arm - data.qpos[self.arm_qpos])
                                  - 2 * np.sqrt(10) * data.qvel[arm])
        data.ctrl[self.arm_actuators] = jac.T @ wrench + data.qfrc_bias[arm] + projector.T @ null_torque
        data.ctrl[self.torso_actuator] = (
            self.mass[self.torso_dof, self.torso_dof] * (2000 * (self.torso - data.qpos[self.torso_position])
                                                        - 2 * np.sqrt(2000) * data.qvel[self.torso_dof])
            + data.qfrc_bias[self.torso_dof]
        )
        for indices, value in ((self.base_actuators, self.base), (self.finger_actuators, self.gripper)):
            lo, hi = model.actuator_ctrlrange[indices].T
            data.ctrl[indices] = lo + (1 + np.clip(value, -1, 1)) * (hi - lo) / 2
        np.clip(data.ctrl, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1], out=data.ctrl)
