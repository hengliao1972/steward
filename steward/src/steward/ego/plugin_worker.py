"""Bounded, host-initiated messages to one isolated Python process per revision."""
import json
import os
from pathlib import Path
import queue
import re
import selectors
import struct
import subprocess
import threading
import time
import uuid

from steward.ego.python_worker import IMAGE, sandbox_args


def resolve_image():
    try:
        raw = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}} {{json .Config.Entrypoint}}", IMAGE],
            timeout=10, stderr=subprocess.DEVNULL, text=True)
        digest, entry = raw.strip().split(" ", 1)
        interpreter = json.loads(entry)[0]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or not re.fullmatch(
                r"(?:/(?:[\w.-]+/)*)?python(?:3(?:\.\d+)?)?", interpreter):
            raise ValueError("expected Python image entry point")
        return digest, interpreter
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, TypeError) as exc:
        raise RuntimeError(f"isolated perception image unavailable: {IMAGE}") from exc


class PluginProcess:
    """No host mount, network or ambient credentials. Kill on any protocol error."""

    def __init__(self, source, image):
        self.name = "steward-plugin-" + uuid.uuid4().hex
        self.seq = 0
        bootstrap = Path(__file__).with_name("plugin_boot.py").read_text(encoding="utf8")
        args = sandbox_args(self.name) + ["-i", "--entrypoint", image[1], image[0], "-I", "-u", "-c", bootstrap]
        self.process = subprocess.Popen(args, bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)
        self._replies = None
        if os.name == "nt":
            # Windows selectors cannot wait on subprocess pipes; a daemon reader frames replies.
            self._replies = queue.Queue()
            threading.Thread(target=self._read_windows, name=f"{self.name}-read", daemon=True).start()
        try:
            if os.name != "nt":
                os.set_blocking(self.process.stdin.fileno(), False)
                os.set_blocking(self.process.stdout.fileno(), False)
            hooks = self.call({"source": source}, timeout=12)["hooks"]
            if not isinstance(hooks, list) or len(hooks) > 11 or not all(
                    isinstance(h, str) and re.fullmatch(r"on_[a-z_]{1,24}", h) for h in hooks):
                raise ValueError("invalid hook list")
            self.hooks = hooks
        except BaseException:
            self.close()
            raise

    def call(self, meta, pixels=b"", timeout=.25):
        deadline = time.monotonic() + timeout
        self.seq += 1
        body = json.dumps(dict(meta, seq=self.seq), allow_nan=False, separators=(",", ":")).encode()
        if len(body) > 4_194_304:
            raise ValueError("plugin input exceeds 4 MiB")
        pending = memoryview(struct.pack("!I", len(body)) + body + pixels)
        if os.name == "nt":
            self.process.stdin.write(bytes(pending))
            self.process.stdin.flush()
            left = max(0.0, deadline - time.monotonic())
            try:
                response = self._replies.get(timeout=left)
            except queue.Empty:
                raise TimeoutError("plugin frame deadline exceeded") from None
            if isinstance(response, BaseException):
                raise response
        else:
            reply, total = bytearray(), 4
            with selectors.DefaultSelector() as io:
                io.register(self.process.stdin, selectors.EVENT_WRITE)
                io.register(self.process.stdout, selectors.EVENT_READ)
                while pending or len(reply) < total:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("plugin frame deadline exceeded")
                    for key, event in io.select(left):
                        try:
                            if event == selectors.EVENT_WRITE:
                                pending = pending[os.write(key.fd, pending):]
                                if not pending:
                                    io.unregister(key.fd)
                            else:
                                if pending:
                                    raise ValueError("unsolicited plugin response")
                                chunk = os.read(key.fd, total-len(reply))
                                if not chunk:
                                    raise RuntimeError("plugin worker exited")
                                reply.extend(chunk)
                                if len(reply) == 4:
                                    size = struct.unpack("!I", reply)[0]
                                    if not 0 < size <= 65536:
                                        raise ValueError("invalid plugin response length")
                                    total += size
                        except BlockingIOError:
                            continue
            response = json.loads(reply[4:])
        if not isinstance(response, dict) or response.get("seq") != self.seq or "result" not in response:
            raise ValueError(str(response.get("error", "invalid plugin response"))[:1600]
                             if isinstance(response, dict) else "invalid plugin response")
        return response["result"]

    def _read_windows(self):
        stream = self.process.stdout

        def exact(n):
            buf = bytearray()
            while len(buf) < n:
                chunk = stream.read(n - len(buf))
                if not chunk:
                    raise RuntimeError("plugin worker exited")
                buf.extend(chunk)
            return bytes(buf)

        try:
            while True:
                head = exact(4)
                size = struct.unpack("!I", head)[0]
                if not 0 < size <= 65536:
                    raise ValueError("invalid plugin response length")
                self._replies.put(json.loads(exact(size)))
        except BaseException as exc:
            self._replies.put(exc)

    def close(self):
        p = self.process
        p.stdin.close()
        p.stdout.close()
        try:
            p.wait(timeout=.15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        # A disconnected Docker CLI does not guarantee the process inside has exited.
        subprocess.run(["docker", "rm", "-f", self.name], timeout=10, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
