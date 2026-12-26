"""Trial-side manager. Only the isolated robot sees candidate modules, never the scorer or DSH."""

from __future__ import annotations
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import threading
import time
import uuid

from baseline96 import load_baseline, policy_files
from research_cells import CellBroker
from research_diagnostic import _project
from research_policy import decode, source
from research_proxy import Proxy
import research_trace

HERE = Path(__file__).resolve().parent
MODULES = (
    "core96.py",
    "lite_policy.py",
    "research_cells.py",
    "research_child.py",
    "research_trace.py",
    "research_proxy.py",
)
REPORTS = {
    "actions.jsonl",
    "cells.jsonl",
    "locations.jsonl",
    "native_hooks.jsonl",
    "hooks.jsonl",
    "shared.jsonl",
    "engine.jsonl",
    "core.jsonl",
}
CELL = re.compile(
    r"perception-python/obs_[a-zA-Z0-9_-]{1,96}/(?:inputs/(?:data/f[0-4]\.npz|program\.py)|"
    r"observation\.json|manifest\.json|result\.json|writes\.json|action-review\.json|view\.png|"
    r"error\.txt|commit-error\.txt)"
)
PUBLIC_ENV = dict(
    PYTHONPATH="/work/src:/work/experiments/agentic:/work",
    HOME="/tmp",
    STEWARD_SOURCE="/work",
    STEWARD_EGO_ENGINE="universal_lite",
    STEWARD_ASSEMBLY_PROFILE="off",
    STEWARD_RUNTIME_PLUGINS="1",
    STEWARD_RGBD_ESTIMATOR="tracks",
    STEWARD_PYTHON_BELIEF_MODE="python-only",
    RSI_REV="/work/revision",
    PYTHONDONTWRITEBYTECODE="1",
)


def pinned_sources():
    from steward.ego.plugin_worker import resolve_image

    paths = [
        HERE / x
        for x in (
            *MODULES,
            "research_policy.py",
            "research_workspace.py",
            "research_runtime.py",
            "research_diagnostic.py",
            "research_tool_schema.py",
        )
    ]
    from research_diagnostic import _SUPPORT

    root = source()
    paths += [root / f for f in (*_SUPPORT, "src/steward/assets/generated.py") if (root / f).is_file()]
    return {
        "research_image": resolve_image()[0],
        **{"runtime/" + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }


def prepare(work, revision, version):
    frozen = load_baseline()
    files = {}
    for k, name in policy_files().items():
        path = revision / name
        if path.is_symlink():
            raise ValueError("Symlink in revision")
        if name not in version["files"]:
            if path.exists():
                raise ValueError("Unexpected revision data")
            continue
        raw = path.read_bytes()
        if version["files"][name] != hashlib.sha256(raw).hexdigest():
            raise ValueError("Revision changed after policy snapshot")
        files[k] = raw.decode()
    changes = decode(files.pop("robot"))
    _project(source(), work, changes)
    (work / "capture-lines").touch()
    (work / "revision").mkdir()
    for k, v in files.items():
        (work / "revision" / policy_files()[k]).write_bytes(v.encode())
    (work / "baseline_core.py").write_bytes(frozen["core"].encode())
    (work / "trace.json").write_text(
        json.dumps(research_trace.build(source(), decode(frozen["robot"]), changes))
    )
    for name in MODULES:
        (work / "experiments/agentic" / name).write_bytes((HERE / name).read_bytes())
    for p in (work, *work.rglob("*")):
        p.chmod(0o755 if p.is_dir() else 0o444)


def copy_reports(out, target):
    # Called only after the child and its mounts are gone. Reject links, devices and special files.
    count = size = 0
    for p in out.rglob("*"):
        count += 1
        if count > 20000:
            raise ValueError("Too many robot outputs")
        rel = p.relative_to(out).as_posix()
        if rel not in REPORTS and not CELL.fullmatch(rel) and not re.fullmatch(r"hook-r[0-9]+\.py", rel):
            continue
        info = p.lstat()
        size += info.st_size
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or size > 512 * 1024**2:
            raise ValueError("Invalid robot artifact")
        dst = target / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        with dst.open("xb") as sink, p.open("rb") as src:
            while part := src.read(256 * 1024):
                sink.write(part)


class IsolatedRobot:
    def __init__(self, directory, port, device, body, version):
        self.d, self.port, self.device, self.body = directory, port, device, body
        self.version = version
        self.stack = ExitStack()
        self.process = None
        self.binding = self
        self.name = "steward-research-" + uuid.uuid4().hex
        self.last_clock = None
        self.trial_clock = None
        self.status = {}

    def _read(self):
        file = self.out / "state.json"
        if file.exists():
            fd = os.open(file, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("Invalid state")
                self.status = json.loads(f.read(100001))
        if self.status.get("error"):
            raise RuntimeError(str(self.status["error"])[:320])
        return self.status

    def _clock(self, info):
        if info != self.last_clock:
            tmp = self.input / "next"
            tmp.write_text(json.dumps(info))
            tmp.chmod(0o444)
            tmp.replace(self.input / "clock.json")
            self.last_clock = info

    def _drain(self, stream):
        # A noisy robot cannot block on a full stderr pipe or grow an unbounded host log.
        with stream:
            while block := stream.read(4096):
                if len(self.errors) < 4096:
                    self.errors.extend(block[: 4096 - len(self.errors)])

    def busy(self):
        if self.process.poll() is not None:
            raise RuntimeError("Isolated robot exited early")
        if self.trial_clock:
            self._clock(self.trial_clock())
        return self._read().get("busy", True)

    def start(self, progress):
        from steward.ego.python_worker import sandbox_args
        from steward.ego.plugin_worker import resolve_image

        try:
            temp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="rs-", dir="/tmp")))
            work = temp / "work"
            self.out, self.input, ret = temp / "output", temp / "input", temp / "return"
            prepare(work, Path(os.environ["RSI_REV"]), self.version)
            for path in (self.out, self.input, ret):
                path.mkdir()
                # Only a single private leaf is visible through each mount. Parent is mode 0700.
                path.chmod(0o755 if path == self.input else 0o777)
            self._clock(progress)
            env = dict(PUBLIC_ENV, RESEARCH_BODY=self.body)
            for key in ("http_proxy", "https_proxy", "ftp_proxy", "no_proxy", "all_proxy"):
                env[key] = env[key.upper()] = ""
            services = dict(robot=self.port, sam=int(os.getenv("SAM_PORT_BASE", "36800")) + self.device)
            if os.getenv("STEWARD_POINT_SAM_PORT"):
                services["point"] = int(os.environ["STEWARD_POINT_SAM_PORT"])
                env["STEWARD_POINT_SAM_PORT"] = "1"
            args = sandbox_args(self.name) + ["--ulimit", "fsize=67108864:67108864"]

            def mount(src, dst, readonly=True):
                args.extend(["--mount", f"type=bind,src={src},dst={dst}" + (",readonly" if readonly else "")])

            mount(work, "/work")
            mount(self.input, "/input")
            mount(self.out, "/out", False)
            mount(ret, "/return", False)
            for kind, port in services.items():
                self.stack.callback(Proxy(temp / kind, port, kind).start().close)
                mount(temp / kind, "/links/" + kind)
            self.stack.callback(CellBroker(temp / "cells").start().close)
            mount(temp / "cells", "/links/cells")
            self.stack.callback(Proxy(self.port + 1, ret / "ego", "ego").start().close)
            for key, value in env.items():
                args.extend(["--env", key + "=" + value])
            image = resolve_image()
            if image[0] != self.version["sources"]["research_image"]:
                raise ValueError("Image changed")
            args += [
                "--workdir",
                "/work",
                "--entrypoint",
                image[1],
                image[0],
                "-B",
                "-u",
                "/work/experiments/agentic/research_child.py",
            ]
            self.process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            self.errors = bytearray()
            self.reader = threading.Thread(target=self._drain, args=(self.process.stderr,), daemon=True)
            self.reader.start()
            until = time.monotonic() + 70
            while time.monotonic() < until:
                if self._read().get("ready"):
                    return self
                if self.process.poll() is not None:
                    self.reader.join(1)
                    raise RuntimeError("Robot startup: " + self.errors[:400].decode(errors="replace"))
                time.sleep(0.12)
            raise TimeoutError("Isolated robot timed out")
        except BaseException as original:
            try:
                self.close()
            except Exception as cleanup:
                original.add_note(f"Shutdown: {str(cleanup)[:200]}")
            raise

    def close(self):
        try:
            if self.process is not None:
                stop = self.input / "stop"
                stop.touch()
                try:
                    rc = self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=15)
                    self.process.wait(timeout=10)
                    raise RuntimeError("Unresponsive research robot")
                finally:
                    self.reader.join(2)
                self.process = None
                state = self._read()
                if rc or state.get("ready") or not state.get("native"):
                    raise RuntimeError("Incomplete robot shutdown")
                copy_reports(self.out, self.d)
                return state
        finally:
            self.stack.close()
