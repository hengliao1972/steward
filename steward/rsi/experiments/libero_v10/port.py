"""Record the native LIBERO controller while exposing absolute, base-frame grip-site targets."""

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import libero_port
from planar_bridge import wrap_joints
from steward.trajectory.port import Recording


wrap_joints(libero_port.LiberoPort)


class Panda(libero_port.LiberoPort):
    """Translate the two controls without altering the benchmark clock, reset or predicates."""

    def _check_profile_cameras(self):
        """Use the arena-specific rig in both the port check and the downstream estimator."""
        original = os.environ["STEWARD_PROFILE_PATH"]
        profile = json.loads(Path(original).read_text())
        agentview = next(c for c in profile["cameras"] if c["id"] == "agentview")
        agentview["mount"] = self.mount()
        calibrated = Path(self.out) / "rig.json"
        calibrated.write_text(json.dumps(profile))
        os.environ["STEWARD_PROFILE_PATH"] = str(calibrated)
        try:
            super()._check_profile_cameras()
        finally:
            os.environ["STEWARD_PROFILE_PATH"] = original

    def identity(self):
        return {**super().identity(), "tcpControl": "absolute"}

    def proprioception(self):
        result = super().proprioception()
        transform = self.tcp_root()
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(transform[:3, :3]).ravel())
        result["tcpInBase"] = {"p": transform[:3, 3].tolist(), "q": q.tolist()}
        result["tcpAtTarget"] = self.arm_goal is None or bool(
            np.linalg.norm(self.d.site_xpos[self.site] - self.arm_goal[0]) < .005
            and np.linalg.norm(self.d.site_xmat[self.site].reshape(3, 3) - self.arm_goal[1]) < .06
        )
        hand = result["gripper"]
        hand["openingM"] = sum(abs(v) for v in hand["fingerQpos"])
        hand["holding"] = bool(self.closed and hand["openingM"] > .004)
        return result

    def command(self, cmd):
        if cmd.get("tcpHold"):
            cmd = {"tcp": self.tcp_root().tolist()}
        if isinstance(cmd.get("tcp"), dict):
            tcp = cmd["tcp"]
            if tcp["action"] != "move_tcp" or tcp["frame"] != "base":
                raise libero_port.Unsupported("Expected a base-frame TCP target")
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, np.array(tcp["orientation"], float))
            matrix = np.eye(4)
            matrix[:3, :3] = rot.reshape(3, 3)
            matrix[:3, 3] = tcp["position"]
            cmd = {"tcp": matrix.tolist()}
        if set(cmd) == {"base"} and not any(cmd["base"]):
            return {"ok": True}
        return super().command(cmd)

    def mount(self):
        """Calibrate the stationary camera relative to the robot using only the rig transforms."""
        position, rotation = self._root()
        i = self.m.camera("agentview").id
        xyz = rotation.T @ (self.d.cam_xpos[i] - position)
        # Convert MuJoCo camera axes to Ego's forward, left and up.
        axes = rotation.T @ self.d.cam_xmat[i].reshape(3, 3)
        mat = np.column_stack([-axes[:, 2], -axes[:, 0], axes[:, 1]])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, mat.ravel())
        return {"p": xyz.tolist(), "q": quat.tolist()}


class RecordedPanda(Recording, Panda):
    port_name = "libero_port"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    params = json.loads((out / "case.json").read_text())["params"]
    robot = RecordedPanda(params["suite"], int(params["task-id"]), int(params["init"]), str(out), 600, 0)
    (out / "mount.json").write_text(json.dumps(robot.mount()) + "\n")
    if sys.argv[2] != "probe":
        libero_port.serve(robot, "127.0.0.1", int(sys.argv[2]))
