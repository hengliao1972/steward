"""Run the selected adapter with optional recording and post-verdict fixture motion.

This entry point runs in the adapter interpreter. It leaves reset, commands,
physics and scoring with the benchmark. No Steward installation is required.
"""

import copy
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


VIDEO_FPS = 20


class VideoClock:
    """Sample the first physics tick at each deadline, without resetting between commands."""

    def __init__(self, origin):
        self.origin = origin
        self.index = 1

    def due(self, stamp):
        elapsed = (stamp - self.origin) * VIDEO_FPS
        if elapsed < self.index - 1e-7:
            return False
        if elapsed >= self.index + 1:
            raise ValueError("missed a video frame, sample inside the simulator physics loop")
        self.index += 1
        return True


class Frames:
    """Keep control depth and state together. RGB can also follow a physics clock."""

    def __init__(self, sensors, calibration):
        self.path = Path(os.environ["STEWARD_CAPTURE_DIR"])
        for name, data in (("calibration", calibration), ("sensors", sensors)):
            (self.path / (name + ".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        (self.path / "commands.jsonl").touch()
        self.cameras = sensors["cameras"]
        self.index = -1
        self.video = None
        self.video_count = 0

    def start_video(self):
        """Enable physics sampling immediately after the initial RGB-D observation."""
        self.video = VideoClock(self.origin)
        self._timestamp(self.origin)

    def _timestamp(self, stamp):
        append(self.path / "video.jsonl", float(stamp))
        self.last_video_time = stamp
        self.video_count += 1

    def _rgb(self, i, color, index):
        camera = self.cameras[i]
        intr = camera["intrinsics"]
        if color.shape != (intr["height"], intr["width"], 3) or color.dtype != np.uint8:
            raise ValueError(f"unexpected RGB size for {camera['id']}")
        # A control endpoint between deadlines occupies the next slot until the next
        # exposure replaces it. This retains the exact final pose even on early success.
        path = self.path / f"rgb-{i}.bin"
        with path.open("r+b" if index else "wb") as rgb:
            rgb.seek(index * color.nbytes)
            rgb.write(color.tobytes())

    def exposure(self, stamp, colors):
        """Write one synchronized RGB set from a due physics tick."""
        for i, camera in enumerate(self.cameras):
            self._rgb(i, colors[camera["id"]], self.video_count)
        self._timestamp(stamp)

    def command(self, step, cmd):
        append(self.path / "commands.jsonl", {"step": step, "command": cmd})

    def record(self, stamp, body, image, action, success, *, extra=None):
        start = time.monotonic_ns()
        if self.index == -1:
            self.origin = stamp
        slot = self.index + 1
        if self.video:
            slot = self.video_count
            if abs(stamp - self.last_video_time) <= 1e-8:
                slot -= 1
        for i, camera in enumerate(self.cameras):
            intrinsics = camera["intrinsics"]
            size = (intrinsics["height"], intrinsics["width"])
            color, mm = image(camera["id"])
            if mm.shape != size:
                raise ValueError(f"unexpected depth size for {camera['id']}")
            self._rgb(i, color, slot)
            with (self.path / f"depth-{i}.bin").open("ab") as depth:
                depth.write(np.clip(np.rint(mm), 0, 65535).astype(np.uint16).tobytes())
        if self.video and self.video.due(stamp):
            self._timestamp(stamp)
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
                **(extra or {}),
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

        if self.port_name == "simplerenv_port":
            self._record_simpler_video()
        elif hasattr(self, "subscribe_video_steps"):
            self.recorder.start_video()
            self.subscribe_video_steps(self._video_step)

    def _video_step(self, stamp, render):
        """Ports with long control intervals supply a lazy, fresh RGB mapping per physics tick."""
        if self.recorder.video.due(stamp):
            self.recorder.exposure(stamp, render())

    def _record_simpler_video(self):
        # SAPIEN 2 exposes its agent callback immediately before each physics step.
        # self.obs is the previous policy observation until env.step returns.
        self.recorder.start_video()
        agent = self.U.agent
        before = agent.before_simulation_step
        tick = 0

        def sample():
            nonlocal tick
            self._video_step(self.recorder.origin + tick / self.ep["sim_freq"], self._simpler_rgb)
            tick += 1
            return before()

        agent.before_simulation_step = sample

    def _simpler_rgb(self):
        # Apply the same RGB-D conversion and overlay as the port's policy frames.
        from simplerenv_port import _refresh_obs

        images = _refresh_obs(self.env)["image"]
        return {key: np.asarray(view["rgb"], dtype=np.uint8) for key, view in images.items()}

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

    def _record_step(self, action, *, settling_motion=None):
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
        extra = {"settling_motion": settling_motion} if settling_motion is not None else None
        self.recorder.record(stamp, body, self._image_mm, action, success, extra=extra)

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
        self.recorder.start_video()

    def _snapshot(self, action):
        images = self.capture()
        self.recorder.record(self.t, self.proprioception(), images.__getitem__, action, self.env.eval_success)

    def _take(self, action):
        vector = np.asarray(action).tolist()
        update = self.env._update_render

        def sample():
            # take_action refreshes the wrist poses after each scene.step. The camera
            # backend performs that same refresh, including any randomized lighting.
            if not self.recorder.video.due(self.t):
                return update()
            self.env._update_render = update
            try:
                images = self.cams.capture()
                self.recorder.exposure(self.t, {k: pair[0] for k, pair in images.items()})
            finally:
                self.env._update_render = sample

        self.env._update_render = sample
        try:
            done = super()._take(action)
        finally:
            self.env._update_render = update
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
            self._start_video(cameras)
        command = sim.command

        def record_command(rid, cmd):
            with sim.lock:
                response = command(rid, cmd)
                self.recorder.command(self.recorder.index, cmd)
                return response

        sim.command = record_command
        return result

    def _start_video(self, cameras):
        import mujoco
        from steward.world.sensor_cameras import CameraRenderer

        self.recorder.start_video()
        self.calibration = {c["id"]: c["intrinsics"] for c in cameras}
        self.renderer = CameraRenderer()
        self.renderer.model = copy.deepcopy(self.sim.model)
        self.renderer.data = mujoco.MjData(self.renderer.model)
        self.pending = []
        self.video_error = None
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        size = mujoco.mj_stateSize(self.sim.model, self.state_spec)

        def sample():
            # The physics thread holds sim.lock. Only the main thread may render.
            if self.video_error is not None:
                return
            try:
                if self.recorder.video.due(self.sim.time):
                    if len(self.pending) >= VIDEO_FPS * 5:
                        raise RuntimeError("video renderer fell more than five simulated seconds behind")
                    state = np.empty(size)
                    mujoco.mj_getState(self.sim.model, self.sim.data, state, self.state_spec)
                    self.pending.append((self.sim.time, state))
            except Exception as error:
                # Report the failure in pump without terminating the physics thread.
                self.video_error = error

        self.unsubscribe_video = self.sim.subscribe_steps(sample)

    def _render_pending(self):
        import mujoco

        if self.video_error is not None:
            raise RuntimeError("could not record simulator video") from self.video_error
        for stamp, state in self.pending:
            mujoco.mj_setState(self.renderer.model, self.renderer.data, state, self.state_spec)
            views = self.renderer.render_data(self.rid, tuple(self.calibration), self.calibration)["views"]
            self.recorder.exposure(stamp, {key: view["rgb"] for key, view in views.items()})
        self.pending.clear()

    def stop(self):
        try:
            if hasattr(self, "unsubscribe_video"):
                self.unsubscribe_video()
                self.renderer.close()
        finally:
            super().stop()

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
                self._render_pending()
                self._snapshot(self.sim.data.ctrl.tolist())


def main():
    settle = os.environ.get("STEWARD_ROBOCASA_SETTLE") == "1"
    if settle:
        # This script runs in the adapter interpreter, without the Steward package installed.
        from robocasa_settling import with_settling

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
        name = base.__name__
        if settle:
            base = with_settling(base, mod.EpisodeOver)
        if "STEWARD_CAPTURE_DIR" in os.environ:
            mixin = TwinRecording if mod.__name__ == "robotwin_port" else Recording
            base = type(name, (mixin, base), {"port_name": mod.__name__})
        setattr(mod, name, base)
    mod.main()


if __name__ == "__main__":
    main()
