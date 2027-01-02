"""Console control of a single independent benchmark CLI run per World host."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from http.client import HTTPException
import importlib.util
import io
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from urllib.parse import urlencode
from urllib.request import urlopen
import zipfile

from PIL import Image

from steward import benchmark, windows_benchmark
from steward.benchmark_download import DownloadError, MANISKILL_PYTHON, _write
from steward.net import Binary, HttpError
from steward.world.maniskill_control import ManiSkillControl


VIEWS = {"south": 270, "southeast": 225, "southwest": 315, "top": 90}
CAMERAS = ("corner", "gripperPOV", "mask-corner", "mask-gripperPOV", *VIEWS)
METAWORLD_CAMERAS = (*CAMERAS, *("ego-" + angle for angle in VIEWS))
PREVIEW_SIZE = 512


def _check_png(data):
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        if image.size != (PREVIEW_SIZE, PREVIEW_SIZE):
            raise benchmark.BenchmarkError("预览画面尺寸不符，请检查相机配置")
        image.verify()
    return data


def _load_initial(archive, name, params):
    """Discard a partial or invalid set so views from two resets are never combined."""
    try:
        with zipfile.ZipFile(archive) as views:
            initial = json.loads(views.read("initial.json"))
            benchmark._check_initial(name, params, initial)
            frames = {c: _check_png(views.read(c + ".png")) for c in benchmark.PREVIEW_CAMERAS[name]}
            return initial, frames
    except (OSError, KeyError, ValueError, SyntaxError, zipfile.BadZipFile, benchmark.BenchmarkError):
        return None


def _save_initial(archive, url, out, name, params):
    """Publish the initial views together only if reading them left the simulator at step zero."""
    frames = {}
    for camera in benchmark.PREVIEW_CAMERAS[name]:
        with urlopen(url + "/camera/rgb?camera=" + camera, timeout=30) as response:
            frames[camera] = _check_png(response.read())
    initial = benchmark._score(out)
    benchmark._check_initial(name, params, initial)
    with _write(archive) as stream, zipfile.ZipFile(stream, "w") as views:
        views.writestr("initial.json", json.dumps(initial))
        for camera, frame in frames.items():
            views.writestr(camera + ".png", frame)
    return initial, frames


class BenchmarkConsole:
    """Keep external simulator jobs separate from the host's running World."""

    def __init__(self, root: Path, chat=None):
        self._chat = chat
        self._worker = self._pending = None
        self._sensors = None
        self._stop = threading.Event()
        self._frames = {}
        self._cache = None
        self._cameras = CAMERAS
        self._harness = self._view = None
        self._transcript = None
        self._angle = "south"
        self.root = Path(root).resolve()
        self._lock = threading.Lock()
        self._closed = False
        self._control = None
        self._preview_url = None
        self._agent_url = None
        self._process = None
        self._log = None
        self._state = {"status": "idle"}

    def catalog(self):
        """Resolve the same trusted installation and split definitions as the CLI."""
        try:
            catalog = benchmark.console_catalog()
            catalog["recordingAvailable"] = sys.platform == "linux"
            cfg = self._chat
            ready = bool(getattr(cfg, "robot_home", None) and cfg.dsh.is_file()
                         and (cfg.robot_home / "profiles/ego").is_dir())
            for name, group in catalog["groups"].items():
                if not group.get("preview"):
                    continue
                if name in MANISKILL_PYTHON and group.get("previewCameras"):
                    group["rua"] = True
                if catalog["requiresLinux"] or group.get("rua"):
                    group["nativeAgent"] = ready and not group["portOnly"]
            return catalog
        except (OSError, ValueError, benchmark.BenchmarkError, DownloadError) as exc:
            raise HttpError(503, f"无法读取 benchmark 目录：{exc}") from None

    def start(self, selection):
        """Revalidate the browser selection before starting one fixed CLI command."""
        keys = {"benchmark", "split", "index", "mode", "revision"}
        allowed = keys | {"saveTrajectory", "saveFailedTrajectory"}
        if not isinstance(selection, dict) or not keys <= selection.keys() <= allowed:
            raise HttpError(400, "请选择一个 benchmark 场景")
        name, split, index, mode = (selection[k] for k in ("benchmark", "split", "index", "mode"))
        if (not isinstance(name, str) or (name == "steward" and mode != "agent") or split not in benchmark.SPLITS
                or type(index) is not int or index < 0 or mode not in ("smoke", "agent", "preview", "rua", "serve")):
            raise HttpError(400, "无效的 benchmark、划分、场景 ID 或运行模式")
        save = selection.get("saveTrajectory", False)
        if type(save) is not bool or (save and (mode not in ("agent", "serve") or sys.platform != "linux")):
            raise HttpError(400, "请在 Linux 上运行任务或启动端口录制")
        save_failed = selection.get("saveFailedTrajectory", False)
        if type(save_failed) is not bool or (save_failed and not save):
            raise HttpError(400, "保存失败轨迹需要同时开启保存成功轨迹")
        catalog = self.catalog()
        if selection["revision"] != catalog["revision"]:
            raise HttpError(409, "数据集划分已变化，请刷新目录后重新选择")
        group = catalog["groups"].get(name)
        if not group or index >= len(group["splits"].get(split, [])):
            raise HttpError(400, "所选划分中没有这个场景 ID")
        if mode == "preview" and not group.get("preview"):
            raise HttpError(409, "当前主机不支持此场景预览，请刷新目录")
        if mode == "serve" and not (group["portOnly"] and save):
            raise HttpError(400, "仅端口型 benchmark 支持启动端口录制")
        if group["portOnly"] and mode == "agent":
            raise HttpError(400, "该 benchmark 不提供智能体运行")
        if group["missing"]:
            raise HttpError(409, "缺少依赖：" + ", ".join(group["missing"]))
        local = catalog["requiresLinux"] and group.get("preview")
        if catalog["requiresLinux"] and (not local or save):
            raise HttpError(409, "此适配器或轨迹录制需要 Linux")
        if group.get("install"):
            raise HttpError(409, "请先安装本机依赖并刷新目录：" + group["install"])
        native = local and mode == "agent"
        if native and not group["nativeAgent"]:
            raise HttpError(409, "本机运行需安装 robot-1 的 Ego 配置")
        if mode == "rua" and not group.get("rua"):
            raise HttpError(409, "此场景不支持 RUA 模式")
        interactive = not save and group.get("rua") and mode in ("rua", "agent")
        if interactive and mode == "agent" and not group.get("nativeAgent"):
            raise HttpError(409, "请先配置 robot-1 的 Ego 智能体")
        scenario = group["splits"][split][index]["name"] if name == "steward" else name
        args = [sys.executable, "-m", "steward.cli", "--root", str(self.root), "up", "--scenario",
                "bench:" + scenario, "--split", split, "--index", str(index), "--bench-mode", mode, "--api-port", "0"]
        # Inherit the requested policy, not the backend resolved for the parent World.
        requested = os.getenv("STEWARD_RENDER_REQUESTED") or os.getenv("STEWARD_BENCH_RENDERER")
        if requested:
            args.extend(["--renderer", "native" if mode == "smoke" else requested])
        if save:
            args.append("--save-trajectory")
        if save_failed:
            args.append("--save-failed-trajectory")
        with self._lock:
            self._poll()
            resume = ((interactive or (native and self._preview_url)) and self._state.get("mode") == "preview"
                      and self._state["status"] == "running"
                      and all(self._state[k] == selection[k] for k in keys - {"mode"}))
            if self._closed or self._pending or (self._state["status"] == "running" and not resume):
                raise HttpError(409, "已有 benchmark 任务运行中或控制台正在关闭")
            self._control = self._agent_url = None
            try:
                if interactive:
                    entry = group["splits"][split][index]
                    out = self._run_directory(name)
                    frames = self._frames if resume and self._state.get("initialViews") else {}
                    if resume and self._process:
                        self._terminate(self._process)
                        self._process = self._preview_url = None
                    self._frames = {}
                    control = ManiSkillControl(selection, entry, out, self._chat if group.get("nativeAgent") else None, frames)
                    control.start()
                    self._control = control
                    self._state = control.status()
                    return self._state
                if mode == "preview" and not local:
                    self._preview_initial(selection, group["splits"][split][index])
                    return self._state
                if local:
                    if resume:
                        self._start_agent()
                        return self._state
                    self._stop.clear()
                    entry = group["splits"][split][index]
                    self._state = dict(selection, status="preparing")
                    self._pending = threading.Thread(target=self._prepare, args=(selection, entry),
                                                     name="benchmark-prepare", daemon=True)
                    try:
                        self._pending.start()
                    except RuntimeError:
                        self._pending = None
                        self._state = {"status": "idle"}
                        raise
                    return self._state
                log = tempfile.TemporaryFile()
                env = dict(os.environ, STEWARD_CONSOLE_PROGRESS="1") if mode == "agent" else None
                try:
                    self._process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                     stderr=subprocess.STDOUT, start_new_session=True)
                except OSError:
                    log.close()
                    raise
            except (OSError, ValueError, RuntimeError, benchmark.BenchmarkError, DownloadError) as exc:
                raise HttpError(500, f"无法启动 benchmark：{exc}") from None
            self._frames = {}
            self._log = log
            self._scenario = "bench:" + scenario
            self._state = dict(selection, status="running")
            if mode == "agent":
                self._started = time.monotonic()
                self._activity_offset = 0
                self._state.update(activity={"kind": "loading", "since": time.time()}, elapsed=0)
            return self._state

    def control(self, request):
        """Route a manual command, mode change or chat request to the active ManiSkill episode."""
        with self._lock:
            if self._control is None:
                raise HttpError(409, "请先启动 ManiSkill 的 RUA 或 Agent 模式")
            return self._control.submit(request)

    def _run_directory(self, name):
        runs = self.root / "batches" / "benchmarks"
        runs.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=name + "-", dir=runs))

    def _preview_initial(self, selection, entry):
        """Start the selected simulator without dispatching a task or advancing its clock."""
        name = selection["benchmark"]
        root, scenes, cache = benchmark._catalog(argparse.Namespace(bench_root=None, split=True))
        spec = scenes[name]
        params = entry["params"]
        cameras = benchmark.PREVIEW_CAMERAS.get(name)
        archive = None
        if cache and name in MANISKILL_PYTHON:
            # The download root already identifies the pinned adapter and simulator resources.
            key = json.dumps([selection, params, spec, cameras, PREVIEW_SIZE], sort_keys=True).encode()
            archive = root / "previews" / name / (hashlib.sha256(key).hexdigest() + ".zip")
            if cached := _load_initial(archive, name, params):
                return self._show_initial(selection, archive, *cached)
        if name == "calvin" and cache and importlib.util.find_spec("pybullet") is None:
            raise HttpError(409, "请在当前 Python 环境安装 PyBullet 和 CALVIN 依赖后再启动预览")
        if cache:
            cache.prepare(name)
        if missing := benchmark._missing(root, spec):
            raise HttpError(409, "请检查仿真环境，缺少依赖：" + ", ".join(missing))
        port = benchmark._free_port()
        out = self._run_directory(name)
        args, env = benchmark._camera_command(name, root, spec, params, port, out, PREVIEW_SIZE)
        task = params["job" if name == "calvin" else "env"]
        with (out / "run.log").open("xb") as log:
            proc = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        keep_port = False
        try:
            timeout = benchmark.DEFAULT_BENCH_TIMEOUT if name in MANISKILL_PYTHON else 60
            url = benchmark._connect(proc, out, port, spec["body"], timeout)
            initial = benchmark._score(out)
            benchmark._check_initial(name, params, initial)
            if archive:
                views = _save_initial(archive, url, out, name, params)
                return self._show_initial(selection, archive, *views)
            instruction = initial.get("lang", "")
            keep_port = True
        except (OSError, ValueError, SyntaxError, benchmark.BenchmarkError, HTTPException) as exc:
            label = "CALVIN" if name == "calvin" else name
            raise HttpError(502, f"{label} 启动失败：{exc}。查看 {out / 'run.log'}") from None
        finally:
            if not keep_port:
                self._terminate(proc)
        self._process = proc
        self._preview_url = url
        self._frames = {}
        self._state = dict(selection, status="running", task=task, instruction=instruction,
                           directory=str(out))
        self._score_fields(initial)

    def _prepare(self, selection, entry):
        """Download and start one simulator without blocking status or stop requests."""
        try:
            self._preview(selection, entry)
        except Exception as exc:
            with self._lock:
                self._finish_preparation(selection, str(exc))

    def _finish_preparation(self, selection, error=None):
        """Record a stopped, failed or completed check while the worker still owns the panel lock."""
        state = dict(selection, status="smoke_passed")
        if self._stop.is_set():
            state["status"] = "stopped"
        elif error is not None:
            state.update(status="error", error=error)
        if directory := self._state.get("directory"):
            state["directory"] = directory
            try:
                (Path(directory) / "result.json").write_text(json.dumps(state) + "\n", encoding="utf-8")
            except OSError as exc:
                state.update(status="error", error=f"保存结果失败：{exc}")
        self._state = state
        self._pending = None

    def _progress_assets(self, count, total):
        with self._lock:
            self._state = dict(self._state, prepared=count, packages=total)

    def _preview(self, selection, entry):
        """Only publish a port after verifying its identity, cameras and evaluator."""
        name, mode = selection["benchmark"], selection["mode"]
        root, scenes, cache = benchmark._catalog(argparse.Namespace(bench_root=None, split=True))
        spec = scenes[name]
        if not cache or spec.get("native") != name:
            raise HttpError(409, "本机预览需要使用已发布的 Windows 资源包")
        if not self._cache or self._cache.root != root:
            self._cache = cache
        self._cache.prepare(name, self._stop, self._progress_assets)
        if self._stop.is_set():
            raise benchmark.BenchmarkError("启动已取消")
        if missing := benchmark._missing(root, spec):
            raise HttpError(409, "资源不完整：" + ", ".join(missing))
        params = entry["params"]
        body = benchmark.episode_body(root, spec, entry)
        port = benchmark._free_port()
        out = self._run_directory(name)
        with self._lock:
            self._state = dict(self._state, directory=str(out))
        args, env = benchmark._command(root, spec, params, body, port, out, "native")
        benchmark._select_camera_size(env, entry)
        with (out / "run.log").open("xb") as log:
            proc = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            url = benchmark._connect(proc, out, port, body, 900, self._stop)
            initial = benchmark._score(out)
            benchmark.check_libero_test(entry, initial)
            if mode == "smoke":
                windows_benchmark.smoke(url, out, name, deadline, self._stop)
                report = json.loads((out / "smoke.json").read_bytes())
                if not report["pass"]:
                    raise benchmark.BenchmarkError("场景自检未通过，请检查 smoke.json")
                self._terminate(proc)
                with self._lock:
                    self._finish_preparation(selection)
                return
            ids = None if name == "metaworld" else windows_benchmark.cameras(url, 10)
            state = dict(selection, status="running", task=params.get("task") or initial.get("task") or params.get("env"),
                         instruction=initial.get("lang") or initial.get("instruction") or "",
                         directory=str(out), body=body)
            if ids:
                state["cameras"] = ids
            with self._lock:
                if self._stop.is_set():
                    raise benchmark.BenchmarkError("启动已取消")
                self._publish(proc, url, state, initial)
                if mode == "agent":
                    self._start_agent()
                self._pending = None
        except Exception as exc:
            self._terminate(proc)
            raise HttpError(502, f"{name} 启动失败：{exc}。查看 {out / 'run.log'}") from exc

    def _publish(self, proc, url, state, initial):
        """The lock transfers ownership of the connected simulator to the panel."""
        self._frames = {}
        self._cameras = tuple(f"camera-{i}" for i in range(len(state["cameras"]))) if "cameras" in state else CAMERAS
        self._harness = self._view = None
        self._transcript = None
        self._angle = "south"
        self._state = state
        self._score_fields(initial)
        # ALOHA has no Ego profile. RoboCasa charges sensor clock ticks against its task budget.
        if self._chat and state["mode"] == "preview" and state["benchmark"] not in ("aloha", "robocasa"):
            try:
                self._sensors = self._start_sensors(url, Path(state["directory"]))
                self._view = getattr(self._sensors[0], "view", None)
                self._state["hasEgo"] = self._view is not None
                self._ego_frame(self._angle)
            except Exception:
                self._stop_sensors()
                raise
        self._process = proc
        self._preview_url = url

    def _start_sensors(self, url, out):
        from steward.cli import _start_ego

        segmenter = windows_benchmark.depth_segmenter() if self._state.get("cameras") else None
        return _start_ego(url, 0, out / "ego", 5, segmenter, body=self._state["body"])

    def _show_initial(self, selection, archive, initial, frames):
        """Keep the immutable initial views available until the operator stops previewing."""
        self._frames = frames
        self._harness = self._view = self._transcript = None
        self._state = dict(selection, status="running", task=initial["env"], instruction=initial.get("lang", ""),
                           initialViews=archive.stem)
        self._score_fields(initial)
        return self._state

    def _stop_sensors(self):
        if self._sensors is not None:
            runtime, api = self._sensors
            self._sensors = self._view = None
            try:
                api.stop()
            finally:
                runtime.stop()

    def _start_agent(self):
        """Keep the selected preview's port and give it a fresh robot session."""
        self._stop.clear()
        self._started = time.monotonic()
        phase = "phase1" if self._state["benchmark"] == "metaworld" else "RGB-D"
        self._state = dict(self._state, mode="agent", phase=phase, steps=0)
        self._worker = threading.Thread(target=self._agent, name="benchmark-robot", daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            self._worker = None
            self._stop_sensors()
            self._terminate(self._process)
            self._process = self._preview_url = None
            self._state = {"status": "idle"}
            raise

    def _agent(self):
        out = Path(self._state["directory"])
        result = {"status": "error"}
        try:
            runtime, api = self._sensors or self._start_sensors(self._preview_url, out)
            self._sensors = None
            try:
                config = replace(self._chat, controller="robot-1", ego_api=api.url)
                def observe(chat):
                    self._harness = chat
                    self._view = getattr(runtime, "view", None)
                    self._ego_frame(self._angle)

                result = benchmark._drive_agent(self._process, out, api, config, self._stop, observe)
            finally:
                try:
                    try:
                        with self._lock:
                            self._capture()
                            self._view = self._harness = None
                    finally:
                        api.stop()
                finally:
                    runtime.stop()
        except Exception as exc:
            # The background job must release its simulator even on a failed model or renderer call.
            result = {"status": "error", "error": f"{type(exc).__name__}，请查看 agent.log"}
            with (out / "agent.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
        finally:
            with self._lock:
                try:
                    self._progress()
                    for camera in self._cameras:
                        try:
                            frame = self._read_camera(camera)
                            (out / (camera + ".png")).write_bytes(frame)
                            self._frames[camera] = frame
                        except (OSError, HTTPException):
                            continue  # Optional snapshots cannot invalidate an evaluator result.
                    self._state = dict(self._state, **{k: v for k, v in result.items() if k != "eval"},
                                       snapshots=all(k in self._frames for k in self._cameras))
                    (out / "result.json").write_text(json.dumps(self._state, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
                except OSError:
                    self._state = dict(self._state, status="error", error="保存结果失败，请检查输出目录")
                finally:
                    self._terminate(self._process)
                    self._worker = self._process = self._preview_url = None

    def _progress(self):
        self._state = dict(self._state, elapsed=round(time.monotonic() - self._started, 1))
        try:
            score = benchmark._score(Path(self._state["directory"]))
        except (OSError, ValueError, benchmark.BenchmarkError):
            return  # The adapter can be rewriting eval.json. The final score is required in _drive_agent.
        self._score_fields(score)

    def _score_fields(self, score):
        self._state = dict(self._state, steps=score.get("steps"), horizon=score.get("horizon_steps"),
                           simTime=score.get("sim_t"), success=score["success"],
                           telemetry=score.get("telemetry_frames"), metrics=score.get("info", {}))

    def _ego_frame(self, angle):
        from steward.viewloop import ViewSettings

        if self._view is None:
            return
        camera = dict(lookat=[0, -.03, .12], distance=1.24, azimuth=VIEWS[angle],
                      elevation=-89.9 if angle == "top" else -32)
        if self._view.status()["settings"] is None or self._angle != angle:
            self._angle = angle
            self._view.configure(ViewSettings(camera, 2, 480, 360))
        frame = self._view.latest()
        if frame and frame.camera == camera:
            self._frames["ego-" + angle] = frame.image
            self._state = dict(self._state, esVersion=frame.meta.get("esVersion"))

    def _capture(self):
        """Snapshot this job's read-only chat and renderer before releasing its own Ego API."""
        if self._harness is not None:
            self._transcript = self._harness.state()
        self._ego_frame(self._angle)

    def _display(self):
        self._capture()
        return dict(self._state, chat=self._transcript, egoViews=[k[4:] for k in self._frames if k.startswith("ego-")])

    def _read_camera(self, camera):
        if camera.startswith("camera-"):
            camera = self._state["cameras"][int(camera[7:])]
        return self._rgb(self._preview_url, camera)

    @staticmethod
    def _rgb(url, camera):
        with urlopen(url + "/camera/rgb?" + urlencode({"camera": camera}), timeout=5) as response:
            return response.read()

    def frame(self, camera):
        """Serve only this run's observer views, never a browser-supplied address."""
        with self._lock:
            control = self._control
            views = self._state.get("agentViews")
            if not control and not views:
                return self._preview_frame(camera)
            if views:
                if camera not in views:
                    raise HttpError(400, "无效的任务相机")
                self._poll()
                url = self._agent_url
                if not url:
                    if camera not in self._frames:
                        raise HttpError(409, "没有已保存的画面")
                    return Binary(self._frames[camera], "image/png")
        # Simulator reads can block during a move. Keep status and stop responsive.
        if control:
            return control.frame(camera)
        try:
            frame = self._rgb(url, views[camera])
        except (OSError, HTTPException) as exc:
            raise HttpError(502, f"读取任务相机失败：{exc}") from None
        with self._lock:
            if self._state.get("agentViews") is not views:
                raise HttpError(409, "任务已切换")
            self._frames[camera] = frame
        return Binary(frame, "image/png")

    def _preview_frame(self, camera):
        """Read a preview while the host holds its selection lock."""
        if self._preview_url and self._worker is None:
            self._poll()
        if self._state.get("cameras"):
            allowed = (*self._cameras, *("ego-" + angle for angle in VIEWS))
        else:
            allowed = benchmark.PREVIEW_CAMERAS.get(self._state.get("benchmark"), METAWORLD_CAMERAS)
        if self._pending or camera not in allowed:
            raise HttpError(400, "无效的预览相机")
        if camera.startswith("ego-"):
            if not self._preview_url and not self._state.get("snapshots"):
                raise HttpError(409, "没有可显示的自我态")
            self._ego_frame(camera[4:])
            if camera not in self._frames:
                raise HttpError(409, "自我态画面尚未就绪")
            return Binary(self._frames[camera], "image/jpeg")
        if (self._state.get("snapshots") or self._state.get("initialViews")) and camera in self._frames:
            return Binary(self._frames[camera], "image/png")
        if not self._preview_url:
            raise HttpError(409, "没有运行中的场景预览")
        try:
            return Binary(self._read_camera(camera), "image/png")
        except (OSError, HTTPException) as exc:
            raise HttpError(502, f"读取预览相机失败：{exc}") from None

    @staticmethod
    def _terminate(proc):
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _robot_url(self, mode):
        """The adapter is often ready long before Ego finishes its initial observation."""
        for line in os.pread(self._log.fileno(), 32768, 0).splitlines():
            if line.startswith(b'{"robot":'):
                try:
                    url = json.loads(line)["robot"]
                except (ValueError, KeyError):
                    continue
                if isinstance(url, str) and re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", url):
                    return url
            if mode == "agent" and line.startswith(b"Benchmark run: "):
                try:
                    log = (Path(os.fsdecode(line[15:])) / "run.log").resolve()
                    if not log.is_relative_to(self.root / "batches" / "benchmarks"):
                        continue
                    self._state = dict(self._state, directory=str(log.parent))
                    with log.open("rb") as stream:
                        ready = re.search(rb"^robot port up on (127\.0\.0\.1:[0-9]{1,5})\s", stream.read(65536), re.M)
                    if ready:
                        return "http://" + ready[1].decode()
                except (OSError, ValueError):
                    continue  # The adapter may still be creating the log.

    def _agent_progress(self):
        """Consume complete CLI records without moving the child's shared output offset."""
        data = os.pread(self._log.fileno(), 65536, self._activity_offset)
        prefix = benchmark.ACTIVITY_PREFIX.encode()
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                if len(data) == 65536:
                    self._activity_offset += len(line)
                break
            self._activity_offset += len(line)
            if not line.startswith(prefix):
                continue
            try:
                event = json.loads(line[len(prefix):])
            except ValueError:
                continue
            if isinstance(event, dict) and isinstance(event.get("kind"), str):
                self._state = dict(self._state, activity=event)
        self._state = dict(self._state, elapsed=round(time.monotonic() - self._started, 1))
        if "directory" not in self._state:
            return
        try:
            score = benchmark._score(Path(self._state["directory"]), initial=True)
        except (OSError, ValueError, benchmark.BenchmarkError):
            return  # The evaluator can be rewriting its file.
        if "take_action_cnt" in score:
            self._state.update(steps=score["take_action_cnt"], horizon=score.get("step_lim"), stepUnit="actions")
        elif "steps" in score:
            self._state.update(steps=score["steps"], horizon=score.get("horizon_steps"))

    def _poll(self):
        if self._control:
            self._state = self._control.status()
            return
        if self._worker is not None:
            self._progress()
            return
        if self._process is None:
            return
        if self._process.poll() is None:
            mode = self._state.get("mode")
            if mode in ("serve", "agent") and self._log and not self._agent_url and "robot" not in self._state:
                url = self._robot_url(mode)
                if url and mode == "serve":
                    self._state["robot"] = url
                elif url:
                    self._agent_url = url
            if mode == "agent" and self._log:
                self._agent_progress()
            return
        if self._preview_url:
            self._stop_sensors()
            self._preview_url = self._process = None
            self._state = dict(self._state, status="error", error="场景预览已退出，请检查运行日志并重新启动")
            return
        self._agent_url = None
        if self._state.get("mode") == "agent":
            self._agent_progress()
            self._state.pop("activity", None)
        with self._log as log:
            log.seek(max(0, log.tell() - 32768))
            lines = log.read().decode("utf-8", "replace").splitlines()
        ok = self._process.returncode == 0
        self._log = self._process = None
        state = dict(self._state, status="passed" if ok else "error")
        for line in lines:
            if line.startswith("Benchmark run: "):
                state["directory"] = line.removeprefix("Benchmark run: ")
            if line.startswith("steward: "):
                state["error"] = line[:500]
            if line.startswith("{"):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("scenario") == self._scenario:
                    state["status"] = row.get("status", state["status"])
                    if "trajectory" in row:
                        state["trajectory"] = row["trajectory"]
                    if row.get("error"):
                        state["error"] = str(row["error"])[:500]
        self._state = state

    def status(self):
        with self._lock:
            self._poll()
            if (self._state.get("phase") and not self._state.get("controlId")) or self._view is not None:
                return self._display()
            url, process = self._agent_url, self._process
            if not url or "agentViews" in self._state:
                return self._state
        try:
            cameras = windows_benchmark.cameras(url, 2)
        except (ValueError, OSError, HTTPException):
            cameras = []  # Retry on the next status poll without failing the task.
        with self._lock:
            if cameras and process is self._process and "agentViews" not in self._state:
                run = time.monotonic_ns()
                views = {f"run-{run}-{i}": name for i, name in enumerate(cameras)}
                self._state = dict(self._state, agentViews=views)
            return self._state

    def cancel(self, *, closing=False):
        """Let the CLI shut down the adapter and persist its structured result on SIGTERM."""
        with self._lock:
            self._closed |= closing
            if self._control:
                self._state = self._control.stop()
                self._control = None
                return self._state
            self._poll()
            worker = self._pending or self._worker
            if worker is not None:
                self._stop.set()
            elif self._state.get("initialViews"):
                self._frames = {}
                self._state = dict(self._state, status="stopped")
                del self._state["initialViews"]
            elif self._process is not None:
                self._stop_sensors()
                self._terminate(self._process)
                self._poll()
                self._state.pop("error", None)
                self._state = dict(self._state, status="stopped")
            if worker is None:
                return self._state
        worker.join(timeout=35)
        if worker.is_alive():
            raise HttpError(504, "任务仍在停止中，请稍后刷新状态")
        return self.status()
