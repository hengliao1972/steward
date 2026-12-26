"""One ManiSkill episode shared by the console's RUA controls and Steward's Ego agent."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from http.client import HTTPException
import io
import math
import threading
import traceback

from steward import benchmark
from steward.net import Binary, HttpError, call


AXES = ("lift", "reach", "heading", "wrist_yaw", "wrist_pitch", "wrist_roll")
# Target offsets in metres and degrees. Each jog advances the official controller by one tick.
INCREMENTS = {"fine": (.01, 3), "normal": (.03, 8), "large": (.06, 15)}
JOGS = {axis + sign for axis in AXES for sign in "+-"} | {"open", "close"}


def _position(url):
    """Read the planar bridge's measured axes and the Panda finger separation."""
    sample = call("GET", url + "/sensors/proprioception")
    joints = sample["joints"]
    axes = {key: sample["odometry"]["yaw"] if key == "heading" else joints[key] for key in AXES}
    left, right = sample["gripper"]["fingerQpos"]
    axes["gap"] = abs(left) + abs(right)
    if not all(math.isfinite(value) for value in axes.values()):
        raise benchmark.BenchmarkError("机械臂位置读数无效")
    return axes


def _jog(url, action, size):
    """Only the server chooses the robot endpoint, command keys, increments and wait duration."""
    if action in ("open", "close"):
        # The bridge steps until the fingers settle, including any contact with an object.
        call("POST", url + "/command", {"gripper": action}, timeout=180)
        return
    axis = action[:-1]
    distance, degrees = INCREMENTS[size]
    delta = distance if axis in ("lift", "reach") else math.radians(degrees)
    target = _position(url)[axis] + (delta if action.endswith("+") else -delta)
    command = {"base": [0, 0, target]} if axis == "heading" else {axis: target}
    call("POST", url + "/command", command)
    call("POST", url + "/clock/wait", {"seconds": .05, "timeoutS": 60}, timeout=65)


def _agent_link(url, interrupt, *, task_completed=None):
    """Keep the idle simulator still and optionally check for success after a control step."""
    import numpy as np
    from steward.ego.motion_errors import TaskCompleted
    from steward.ego.providers import masks_from_depth
    from steward.ego.runtime import RobotLink

    class AgentLink(RobotLink):
        def __init__(self):
            super().__init__(url)
            self._motion = threading.Condition()
            self._paused = False
            self._time = None
            self.episode_completed = False

        def rgbd_snapshot(self, camera=None, *, timeout=10.):
            """Read the port's original exposure for RSI's robot-side segmenter."""
            path = "/sensors/rgbd" + ("" if camera is None else f"?camera={camera}")
            return call("GET", self.url + path, timeout=timeout)

        def rgbd(self, camera=None, *, timeout=10.):
            """Give Ego anonymous depth clusters when the camera supplies only RGB and depth."""
            blob = self.rgbd_snapshot(camera, timeout=timeout)
            with np.load(io.BytesIO(blob), allow_pickle=False) as frame:
                if "mask" in frame.files:
                    return blob
                fields = dict(frame)
            depth_m = fields["depth"].astype(np.float32) / 1000.
            mask = masks_from_depth(depth_m, float(fields["fovy"]))
            result = io.BytesIO()
            np.savez(result, **fields, mask=mask)
            return result.getvalue()

        def _check_completion(self):
            if task_completed is not None and task_completed():
                self.episode_completed = True
                raise TaskCompleted()

        def _post(self, path, command, *, advances):
            with self._motion:
                if self.closed or self._paused or interrupt.is_set():
                    raise HttpError(409, "Agent 已交还机械臂")
                if self.episode_completed and (advances or path == "/command"):
                    raise HttpError(409, "本回合任务已完成")
                # A gripper command or clock wait can finish exactly on success (200)
                # or try another tick after it (409). Only the evaluator can tell why.
                try:
                    response = call("POST", self.url + path, command, timeout=180)
                except HttpError as exc:
                    if advances and exc.status == 409:
                        self._check_completion()
                    raise
                if advances:
                    self._check_completion()
                return response

        def command(self, cmd):
            return self._post("/command", cmd, advances="gripper" in cmd)

        def wait_until(self, t=None, hold=None, rank=0, pulls=True):
            # The planar bridge ignores pulls=False. Only skill waits can request a future tick.
            with self._motion:
                if not pulls and t is not None:
                    self._motion.wait_for(lambda: self.closed or (
                        not self._paused and self._time is not None and self._time >= t))
                    if self.closed:
                        raise HttpError(409, "Agent 已交还机械臂")
                    return self._time
                params = {"hold": hold, "rank": rank, "pulls": pulls, "timeoutS": 170}
                if t is not None:
                    params["until"] = t
                self._time = self._post("/clock/wait", params, advances=t is not None)["t"]
                self._motion.notify_all()
                return self._time

        def arm(self, hold, t=None, rank=0, pulls=True):
            self.wait_until(t, hold, rank, pulls)

        def pause(self, paused):
            with self._motion:
                self._paused = paused
                self._motion.notify_all()

        def release_control(self):
            with self._motion:
                self.closed = True
                self._motion.notify_all()

    return AgentLink()


class ManiSkillControl:
    """Own the simulator on one worker. No click queues behind a movement or a model turn."""

    def __init__(self, selection, entry, out, chat, frames):
        self.out = out
        self.chat = chat
        self.params = entry["params"]
        self.name = selection["benchmark"]
        self.cameras = benchmark.PREVIEW_CAMERAS[self.name]
        self._state = dict(selection, controlId=out.name, serial=0, phase="starting", status="running",
                           directory=str(out), task=self.params["env"], hasFrames=bool(frames))
        self._frames = frames
        self._condition = threading.Condition()
        self._interrupt = threading.Event()
        self._closing = False
        self._pending = self._proc = self._url = self._harness = self._link = None
        self._worker = threading.Thread(target=self._run, name="maniskill-control", daemon=True)

    def start(self):
        self._worker.start()

    def status(self):
        with self._condition:
            state = self._state.copy()
            harness = self._harness if state["phase"] == "agent" else None
        if harness:
            state["chat"] = harness.state()
        if harness or state["phase"] == "moving":
            score = benchmark._score(self.out)
            state.update(steps=score["steps"], simTime=score["sim_t"], success=score["success"])
        return state

    def frame(self, camera):
        if camera not in self.cameras:
            raise HttpError(400, "无效的 ManiSkill 相机")
        with self._condition:
            if camera not in self._frames:
                raise HttpError(409, "相机还未就绪")
            data = self._frames[camera]
            live = self._state["phase"] == "agent" and self._url
        if live:
            try:
                data = call("GET", live + "/camera/rgb?camera=" + camera, timeout=15)
            except (HttpError, OSError, HTTPException) as exc:
                raise HttpError(502, f"读取相机失败：{exc}") from None
        return Binary(data, "image/png")

    def submit(self, request):
        """Reject commands from old tabs, old poses or a controller that no longer owns the arm."""
        if not isinstance(request, dict) or not isinstance(request.get("action"), str):
            raise HttpError(400, "请选择有效的机械臂动作或对话操作")
        action = request["action"]
        keys = {"controlId", "serial", "action"}
        if action == "send":
            keys.add("message")
            if not isinstance(request.get("message"), str) or not request["message"].strip():
                raise HttpError(400, "请输入要发送给 robot-1 的消息")
        elif action in JOGS or action in ("agent", "rua"):
            keys.add("size")
            if not isinstance(request.get("size"), str) or request["size"] not in INCREMENTS:
                raise HttpError(400, "请选择有效的机械臂步幅")
        elif action not in ("stop_turn", "reset"):
            raise HttpError(400, "无效的机械臂动作或对话操作")
        if set(request) != keys or type(request["serial"]) is not int:
            raise HttpError(400, "无效的场景操作")
        with self._condition:
            state = self._state
            if (self._closing or state["status"] != "running" or request["controlId"] != state["controlId"]
                    or request["serial"] != state["serial"]):
                raise HttpError(409, "场景或机械臂状态已变化，请刷新后再操作")
            phase = state["phase"]
            if phase == "ready" and action == "agent":
                if not self.chat:
                    raise HttpError(409, "请先配置 robot-1 的 Ego 智能体")
                state.update(mode="agent", phase="chat", chat=None)
            elif phase == "ready" and action in JOGS:
                self._pending = (action, request["size"])
                state.update(phase="moving")
            elif phase == "chat" and action == "send":
                self._interrupt.clear()
                self._pending = (action, request["message"].strip())
                state.update(phase="agent")
            elif phase == "agent" and action == "stop_turn":
                self._interrupt.set()
                state.update(phase="stopping")
            elif phase == "chat" and action == "reset":
                self._pending = (action, None)
                state.update(phase="resetting")
            elif phase in ("chat", "agent", "stopping") and action == "rua":
                self._interrupt.set()
                self._pending = (action, None)
                state.update(phase="returning")
            else:
                raise HttpError(409, "当前无法操作，请等待控制权交接或动作完成")
            state.update(serial=state["serial"] + 1, message="")
            self._condition.notify()
            return state.copy()

    def stop(self):
        with self._condition:
            self._closing = True
            self._interrupt.set()
            self._condition.notify()
            if self._proc and self._proc.poll() is None and self._state["phase"] in ("starting", "moving"):
                self._proc.terminate()
        self._worker.join(timeout=35)
        if self._worker.is_alive():
            raise HttpError(504, "仿真仍在停止中，请稍后刷新")
        return self.status()

    def _run(self):
        try:
            self._serve()
        except Exception as exc:
            # A failed write may already have moved the arm. Never retry or accept another command.
            with self._condition:
                self._state.update(status="error", error=f"仿真已停止：{exc}。请检查 {self.out / 'run.log'}")
            with (self.out / "run.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
        finally:
            with self._condition:
                if self._closing:
                    self._state.update(status="stopped")
                    self._state.pop("error", None)
                self._state.update(phase="ended", hasFrames=False)
                self._frames = {}

    def _serve(self):
        root, scenes, cache = benchmark._catalog(argparse.Namespace(bench_root=None, split=True))
        spec = scenes[self.name]
        if cache:
            cache.prepare(self.name)
        if missing := benchmark._missing(root, spec):
            raise benchmark.BenchmarkError("缺少仿真依赖：" + ", ".join(missing))
        port = benchmark._free_port()
        command, env = benchmark._camera_command(self.name, root, spec, self.params, port, self.out, 256)
        env["STEWARD_MANISKILL_INTERACTIVE"] = "1"
        with self._condition:
            if self._closing:
                return
        with benchmark._adapter(command, root, env, self.out / "run.log") as proc:
            with self._condition:
                self._proc = proc
                if self._closing:
                    return
            self._url = benchmark._connect(proc, self.out, port, spec["body"], benchmark.DEFAULT_BENCH_TIMEOUT)
            benchmark._check_initial(self.name, self.params, benchmark._score(self.out))
            self._refresh()
            with ExitStack() as session:
                while True:
                    with self._condition:
                        while not self._closing and not self._pending:
                            self._condition.wait(1)
                            if not self._closing:
                                benchmark._check_alive(proc)
                        if self._closing:
                            return
                        action, value = self._pending
                        self._pending = None
                    if action in ("rua", "reset"):
                        session.close()
                        with self._condition:
                            self._harness = self._link = None
                            self._state.update(mode="rua" if action == "rua" else "agent", chat=None)
                    elif action == "send":
                        self._turn(spec["body"], value, session)
                    else:
                        try:
                            _jog(self._url, action, value)
                        except HttpError as exc:
                            # The port can finish part way through a multi-step gripper command.
                            if exc.status != 409 or not self._finished(benchmark._score(self.out)):
                                raise
                    self._refresh()

    @staticmethod
    def _finished(score):
        return score["success"] or score["steps"] >= score["horizon_steps"]

    def _refresh(self):
        score = benchmark._score(self.out)
        arm = _position(self._url)
        frames = {c: call("GET", self._url + "/camera/rgb?camera=" + c, timeout=20) for c in self.cameras}
        with self._condition:
            if self._pending:
                # An operator requested RUA while the previous turn was winding down.
                return
            self._frames = frames
            idle = "chat" if self._state["mode"] == "agent" else "ready"
            self._state.update(steps=score["steps"], horizon=score["horizon_steps"], success=score["success"],
                               simTime=score["sim_t"], arm=arm, hasFrames=True, instruction=score["lang"],
                               serial=self._state["serial"] + 1, phase="finished" if self._finished(score) else idle)

    def _open_chat(self, body, session):
        """Bind only the selected simulator, and only after the operator sends a message."""
        from steward.cli import _start_ego
        from steward.ego.identity import EgoIdentity, EgoTarget
        from steward.world.chat import HarnessChat

        link = _agent_link(self._url, self._interrupt)
        runtime, api = _start_ego(self._url, 0, self.out / "ego", 5, body=body, robot_link=link)
        session.callback(runtime.stop)
        session.callback(link.release_control)
        session.callback(api.stop)
        chat = HarnessChat(replace(self.chat, controller="robot-1", ego_api=api.url), lambda: "")
        session.callback(chat.stop)
        chat.bind_robot(EgoTarget(api.url, EgoIdentity.read(api.url)))
        with self._condition:
            self._link, self._harness = link, chat

    def _turn(self, body, text, session):
        """Run one operator message and keep the same robot, context and transcript for follow-ups."""
        message = ""
        try:
            if not self._interrupt.is_set() and self._harness is None:
                self._open_chat(body, session)
            if not self._interrupt.is_set():
                self._link.pause(False)
                self._harness.send("robot", text)
                while self._harness.turn_status("robot")[0]:
                    benchmark._check_alive(self._proc)
                    if self._interrupt.wait(.2):
                        self._harness.stop_turn("robot")
                        break
        except (HttpError, HTTPException, OSError, ValueError, benchmark.BenchmarkError) as exc:
            message = f"Agent 中断：{exc}"
            session.close()
            with self._condition:
                self._link = self._harness = None
        if self._harness:
            self._link.pause(True)
            transcript = self._harness.state()
        else:
            transcript = self._state.get("chat")
        with self._condition:
            self._state.update(chat=transcript, message="本轮已停止" if self._interrupt.is_set() else message)
