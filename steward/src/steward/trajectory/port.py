"""Wrap the selected simulator's Python entry point in its own interpreter.

Only enabled runs use this file. The adapter owns reset, control and scoring.
The recorder reads the initial observation and each post-step observation, without
advancing the simulator or exposing the evaluator to the agent.
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def tcp_pose(robot):
    """Older Panda ports expose the grip site rather than tcpInBase."""
    import mujoco

    if hasattr(robot, "tcp_root"):
        transform = robot.tcp_root()
        p, rotation = transform[:3, 3], transform[:3, :3]
    else:
        p0, base = robot._base_frame()
        p = base.T @ (robot.d.site_xpos[robot.site] - p0)
        rotation = base.T @ robot.d.site_xmat[robot.site].reshape(3, 3)
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rotation).ravel())
    return {"p": p.tolist(), "q": q.tolist()}


class Recording:
    """Mixin installed after the adapter's own planar command translation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture = Path(os.environ["STEWARD_CAPTURE_DIR"])
        for name, data in (("calibration", self.kinematics()), ("sensors", self.sensors())):
            (self.capture / (name + ".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        (self.capture / "commands.jsonl").touch()
        self.record_frame(None)

    def record_frame(self, action):
        stamp = time.monotonic_ns()
        body = self.proprioception()
        grip = dict(body["gripper"])
        if hasattr(self, "tcp_root"):
            grip["openingM"] = sum(abs(q) for q in grip["fingerQpos"])
            if grip["holding"] is None:
                grip["holding"] = bool(self.closed and grip["openingM"] > 0.004)
        with (self.capture / "rgb.bin").open("ab") as rgb, (self.capture / "depth.bin").open("ab") as depth:
            for camera, (width, height) in self.cameras.items():
                color, metres = self.image(camera)
                if color.shape != (height, width, 3) or color.dtype != np.uint8 or metres.shape != (height, width):
                    raise ValueError(f"unexpected RGB-D size for {camera}")
                rgb.write(color.tobytes())
                depth.write(np.clip(np.rint(metres * 1000), 0, 65535).astype(np.uint16).tobytes())
        append(
            self.capture / "steps.jsonl",
            {
                "step": self.steps,
                "time": float(self.d.time),
                "monotonic_ns": stamp,
                "joints": body["joints"],
                "tcp": body.get("tcpInBase") or tcp_pose(self),
                "gripper": grip,
                "success": self.success_step is not None,
                "action": action,
            },
        )

    def _action(self):
        action = super()._action()
        self.captured_action = action.tolist()
        return action

    def _score(self):
        super()._score()
        self.record_frame(self.captured_action)

    def command(self, cmd):
        step = self.steps
        try:
            response = super().command(cmd)
        except Exception:
            # The planar bridge can terminate at success during gripper settling.
            if self.steps > step:
                append(self.capture / "commands.jsonl", {"step": step, "command": cmd})
            raise
        append(self.capture / "commands.jsonl", {"step": step, "command": cmd})
        return response


def main():
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.path[0] = str(script.parent)
    sys.argv = sys.argv[1:]
    if script.name == "planar_bridge.py":
        bridge = importlib.import_module("planar_bridge")
        sys.argv.pop(1)
        mod = importlib.import_module("libero_port")
        bridge.install_wrappers(mod, mod)
    else:
        mod = importlib.import_module(script.stem)
    name = "LiberoPort" if mod.__name__ == "libero_port" else "RoboCasaPort"
    base = getattr(mod, name)
    setattr(mod, name, type(name, (Recording, base), {}))
    mod.main()


if __name__ == "__main__":
    main()
