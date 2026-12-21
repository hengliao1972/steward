"""Collect observations at the selected port's own control boundaries.

This entry point runs in the adapter interpreter. It leaves reset, commands,
physics and scoring with the benchmark. No Steward installation is required.
"""

import importlib
import io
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
    """Some ports expose a transform instead of a pose in proprioception."""
    if hasattr(robot, "tcp_root"):
        transform = robot.tcp_root()
        p, rotation = transform[:3, 3], transform[:3, :3]
    elif hasattr(robot, "_base_frame"):
        p0, base = robot._base_frame()
        p = base.T @ (robot.d.site_xpos[robot.site] - p0)
        rotation = base.T @ robot.d.site_xmat[robot.site].reshape(3, 3)
    else:
        return None
    return {"p": p.tolist(), "rotation": rotation.tolist()}


class Frames:
    """Append one RGB-D sample per camera and the corresponding measured state."""

    def __init__(self, sensors, calibration):
        self.path = Path(os.environ["STEWARD_CAPTURE_DIR"])
        for name, data in (("calibration", calibration), ("sensors", sensors)):
            (self.path / (name + ".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        (self.path / "commands.jsonl").touch()
        self.cameras = sensors["cameras"]
        self.index = -1

    def command(self, step, cmd):
        append(self.path / "commands.jsonl", {"step": step, "command": cmd})

    def record(self, stamp, body, image, action, success):
        start = time.monotonic_ns()
        for i, camera in enumerate(self.cameras):
            intrinsics = camera["intrinsics"]
            size = (intrinsics["height"], intrinsics["width"])
            color, mm = image(camera["id"])
            if color.shape != (*size, 3) or color.dtype != np.uint8 or mm.shape != size:
                raise ValueError(f"unexpected RGB-D size for {camera['id']}")
            with (self.path / f"rgb-{i}.bin").open("ab") as rgb:
                rgb.write(color.tobytes())
            with (self.path / f"depth-{i}.bin").open("ab") as depth:
                depth.write(np.clip(np.rint(mm), 0, 65535).astype(np.uint16).tobytes())
        self.index += 1
        endpose = body.get("endpose")
        if "left_tcp" in body and "right_tcp" in body:
            endpose = {"left": body["left_tcp"], "right": body["right_tcp"]}
        append(
            self.path / "steps.jsonl",
            {
                "step": self.index,
                "time": float(stamp),
                "monotonic_ns": start,
                "joints": body["joints"],
                "tcp": body.get("tcpInBase"),
                "gripper": body.get("gripper", {}),
                "grippers": body.get("grippers", {}),
                "endpose": endpose,
                "success": bool(success),
                "action": action,
            },
        )


class Recording:
    """Capture a completed simulator step before its next action or evaluator write."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = Frames(self.sensors(), self.kinematics())
        self._record_step(None)
        # These ports pass their action straight to the simulator without an _action method.
        if self.port_name == "calvin_port":
            self._observe(self.robot, "apply_action")
        elif self.port_name == "aloha_port":
            self._observe(self.env, "step")
        elif self.port_name == "molmospaces_port":
            self._observe(self.task, "_apply_action")

    def _observe(self, owner, method):
        original = getattr(owner, method)

        def apply(action, *args, **kwargs):
            self._flush_step()
            if isinstance(action, dict):
                self.captured_action = {k: np.asarray(v).reshape(-1).tolist() for k, v in action.items()}
            else:
                self.captured_action = np.hstack(action).tolist()
            return original(action, *args, **kwargs)

        setattr(owner, method, apply)

    def _image_mm(self, name):
        rgb, metres = self.image(name)
        return rgb, metres * 1000

    def _record_step(self, action):
        body = self.proprioception()
        if "tcpInBase" not in body and "left_tcp" not in body and self.port_name != "aloha_port":
            body["tcpInBase"] = tcp_pose(self)
        grip = body.get("gripper", {})
        if self.port_name in ("libero_port", "libero_plus_port", "libero_pro_port") and grip.get("fingerQpos"):
            grip["openingM"] = sum(abs(q) for q in grip["fingerQpos"])
            if grip.get("holding") is None and hasattr(self, "closed"):
                grip["holding"] = bool(self.closed and grip["openingM"] > 0.004)
        if hasattr(self, "t"):
            stamp = self.t
        elif hasattr(self, "d"):
            stamp = self.d.time
        elif hasattr(self, "ph"):
            stamp = self.ph.data.time
        else:
            stamp = body["stamp"]
        success = self.success_now if self.port_name == "simplerenv_port" else self.success_step is not None
        self.recorder.record(stamp, body, self._image_mm, action, success)

    def _flush_step(self):
        if hasattr(self, "recorder") and self.steps > self.recorder.index:
            if self.steps != self.recorder.index + 1:
                raise ValueError("missed a simulator control step")
            self._record_step(self.captured_action)

    def _action(self):
        self._flush_step()
        action = super()._action()
        self.captured_action = np.asarray(action).reshape(-1).tolist()
        return action

    def _score(self, *args, **kwargs):
        value = super()._score(*args, **kwargs)
        self._flush_step()
        return value

    def _dump(self, *args, **kwargs):
        self._flush_step()
        return super()._dump(*args, **kwargs)

    def command(self, cmd):
        step = self.recorder.index
        try:
            response = super().command(cmd)
        except Exception:
            # A gripper command can reach the episode endpoint while settling.
            if self.recorder.index > step:
                self.recorder.command(step, cmd)
            raise
        self.recorder.command(step, cmd)
        return response


class TwinRecording:
    """RoboTwin counts take_action calls separately from variable-length physics steps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = Frames(self.sensors(), self.camera_calibration())
        self._snapshot(None)

    def _snapshot(self, action):
        images = self.capture()
        self.recorder.record(self.t, self.proprioception(), images.__getitem__, action, self.env.eval_success)

    def _take(self, action):
        vector = np.asarray(action).tolist()
        done = super()._take(action)
        if done:
            self._snapshot(vector)
        return done

    def command(self, cmd):
        step = self.recorder.index
        result = super().command(cmd)
        if self.recorder.index > step:
            self.recorder.command(step, cmd)
        return result


class WorldRecording:
    """Sample actuator controls and onboard views when the World advances between pumps."""

    def start(self):
        result = super().start()
        (self.rid,) = self.scenario["robots"]
        sim = self.sim
        with sim.lock:
            cameras = sim.robot_cameras(self.rid)
            self.recorder = Frames({"cameras": cameras}, self._initial_calibration(cameras))
            self._snapshot(None)
        command = sim.command

        def record_command(rid, cmd):
            with sim.lock:
                response = command(rid, cmd)
                self.recorder.command(self.recorder.index, cmd)
                return response

        sim.command = record_command
        return result

    def _initial_calibration(self, cameras):
        # The fixed camera rig omits wrist cameras on moving links.
        poses = {}
        for camera in cameras:
            key = camera["id"]
            cam = self.sim.data.cam(self.sim.robot_camera_name(self.rid, key))
            pose = np.eye(4)
            pose[:3, :3] = cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
            pose[:3, 3] = cam.xpos
            poses[key] = pose
        ref = "head_camera" if "head_camera" in poses else next(iter(poses))
        inverse = np.linalg.inv(poses[ref])
        return {
            "reference_camera": ref,
            "camera_axes": "opencv_x_right_y_down_z_forward",
            "views": {key: {"camera_to_reference": (inverse @ pose).tolist()} for key, pose in poses.items()},
        }

    def _image_mm(self, camera):
        with np.load(io.BytesIO(self.sim.rgbd_snapshot(self.rid, camera)), allow_pickle=False) as frame:
            return frame["rgb"], frame["depth"]

    def _snapshot(self, action):
        self.last_time = self.sim.time
        self.recorder.record(self.last_time, self.sim.proprioception(self.rid), self._image_mm, action, False)

    def pump(self, timeout=0.05):
        super().pump(timeout)
        with self.sim.lock:
            if self.sim.time > self.last_time:
                self._snapshot(self.sim.data.ctrl.tolist())


def main():
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.path[0] = str(script.parent)
    sys.argv = sys.argv[1:]
    if script.name == "planar_bridge.py":
        bridge = importlib.import_module("planar_bridge")
        name = sys.argv.pop(1)
        sys.argv[0] = name + ".py"
        mod = importlib.import_module(name)
        lb = sys.modules.get("libero_port", sys.modules.get("lb_macro_port", mod))
        bridge.install_wrappers(mod, lb)
    else:
        mod = importlib.import_module(script.stem)
    if mod.__name__ == "episode":
        mod.StewardHost = type("RecordingHost", (WorldRecording, mod.StewardHost), {})
    else:
        (base,) = [
            cls
            for cls in vars(mod).values()
            if isinstance(cls, type) and cls.__module__ == mod.__name__ and cls.__name__.endswith("Port")
        ]
        mixin = TwinRecording if mod.__name__ == "robotwin_port" else Recording
        setattr(mod, base.__name__, type(base.__name__, (mixin, base), {"port_name": mod.__name__}))
    mod.main()


if __name__ == "__main__":
    main()
