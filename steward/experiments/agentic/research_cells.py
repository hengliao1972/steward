"""One private AF_UNIX broker per research episode, outside the candidate Ego.

The only host authority is the existing two sandbox workers. The client never
names host paths, Docker arguments, images or process IDs. Each plugin owns its
connection from creation to EOF. Only the socket file is mounted into Ego.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import struct
import tempfile
import threading
import time

MIB = 1024 * 1024
FRAME = re.compile(r"(?:f[0-4]|cam_[A-Za-z0-9_-]{1,128})\.npz")
FILES = {
    "manifest.json": 4096,
    "result.json": 6 * MIB,
    "view.png": 4 * MIB,
    "stderr.log": 512 * 1024,
    "error.txt": 32 * 1024,
}
# 24 MiB of staged frames + base64 + escaped source. Motion frames are much smaller.
CELL_LIMIT = 33 * MIB
# Large RGB-D packets use a bounded binary stream after the JSON header.
FRAME_LIMIT = 32 * MIB
PACKET_LIMIT = 160 * MIB
PLUGIN_LIMIT = 12 * MIB
REPLY_LIMIT = 15 * MIB
IDLE_SECONDS = 1800


def _require(condition, msg="invalid worker request"):
    if not condition:
        raise ValueError(msg)


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _bytes(data, cap):
    _require(isinstance(data, str) and len(data) <= (cap + 2) // 3 * 4)
    raw = base64.b64decode(data, validate=True)
    _require(0 < len(raw) <= cap)
    return raw


def _send(sock, data, cap, timeout=5):
    body = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    _require(len(body) <= cap, "oversized worker message")
    sock.settimeout(timeout)
    sock.sendall(struct.pack("!I", len(body)) + body)


def _receive(sock, cap, timeout, idle=None):
    """A deadline for the entire message, including clients sending partial bytes."""
    deadline = time.monotonic() + timeout

    def read(n):
        result = bytearray()
        while len(result) < n:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("worker message timed out")
            sock.settimeout(left)
            block = sock.recv(min(131072, n - len(result)))
            if not block:
                raise EOFError
            result.extend(block)
        return result

    if idle is not None:
        sock.settimeout(idle)
        first = sock.recv(1)
        if not first:
            raise EOFError
        deadline = time.monotonic() + timeout
        header = first + read(3)
    else:
        header = read(4)
    (n,) = struct.unpack("!I", header)
    _require(0 < n <= cap, "oversized worker message")
    raw = read(n)
    # Large payloads are meant to be base64 strings. Bound container/token fanout
    # before allocating Python objects from a potentially hostile JSON document.
    _require(
        raw.count(b"[") + raw.count(b"{") <= 131072 and raw.count(b",") <= 524288,
        "worker message too complex",
    )
    msg = json.loads(raw.decode("utf8"))
    _require(isinstance(msg, dict))
    return msg


def _source(text):
    _require(isinstance(text, str) and 0 < len(text.encode()) <= 65536, "invalid worker source")
    return text


def _names(keys):
    _require(
        1 <= len(keys) <= 21
        and all(isinstance(k, str) and FRAME.fullmatch(k) for k in keys)
        and sum(k.startswith("cam_") for k in keys) <= 16
        and len(set(keys)) == len(keys)
        and "f0.npz" in keys,
        "expected public f0..4.npz and up to 16 camera packets",
    )


def _stream_layout(sizes):
    """Validate the logical packet size before reading data or creating an alias."""
    _names(sizes)
    total = aliases = 0
    for name, n in sizes.items():
        if n == "=f0":
            aliases += 1
            _require(aliases == 1 and name.startswith("cam_"), "invalid primary camera alias")
            n = sizes["f0.npz"]
        _require(type(n) is int and 0 < n <= FRAME_LIMIT, "oversized RGB-D frame")
        total += n
    _require(total <= PACKET_LIMIT, "oversized observation set")


def _read_packets(con, sizes, directory):
    """Stream opaque bytes to private files. Only the worker container decodes images."""
    _stream_layout(sizes)
    deadline = time.monotonic() + 10
    alias = None
    for name, n in sorted(sizes.items()):
        if n == "=f0":
            alias = name
            continue
        with (directory / name).open("xb") as dst:
            while n:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("RGB-D upload timed out")
                con.settimeout(left)
                block = con.recv(min(n, 131072))
                if not block:
                    raise EOFError
                dst.write(block)
                n -= len(block)
    if alias is not None:
        try:
            os.link(directory / "f0.npz", directory / alias)
        except OSError:
            shutil.copyfile(directory / "f0.npz", directory / alias)


def _error(exc):
    # Never include host filesystem exceptions, subprocess arguments or tracebacks.
    if isinstance(exc, TimeoutError):
        return "sandbox timed out"
    if isinstance(exc, (ValueError, RuntimeError)):
        return str(exc)[:2400] or "invalid sandbox response"
    return "isolated worker unavailable"


class CellBroker:
    def __init__(self, path: Path):
        from steward.ego import plugin_worker, python_worker

        self.path = Path(path)
        self._run = python_worker.run_code
        self._plugin = plugin_worker.PluginProcess
        self._resolve = plugin_worker.resolve_image
        self._image = None
        self._image_lock = threading.Lock()
        self._lock = threading.Lock()
        self._connections = {}
        self._listener = None
        self._stop = threading.Event()
        self._slots = {"cell": threading.BoundedSemaphore(1), "plugin": threading.BoundedSemaphore(2)}

    def start(self):
        _require(self._listener is None and not self._stop.is_set(), "single-use broker")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.path.parent.lstat()
        _require(
            stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077,
            "use an owned private socket directory (0700)",
        )
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(self.path))  # never remove/replace an existing file
            self._listener = listener
            self.path.chmod(0o666)
            listener.listen(4)
            listener.settimeout(0.2)
            self._server = threading.Thread(target=self._serve, daemon=True)
            self._server.start()
        except BaseException:
            listener.close()
            if self._listener:
                self.path.unlink(missing_ok=True)
                self._listener = None
            raise
        return self

    def _serve(self):
        while not self._stop.is_set():
            try:
                con, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._lock:
                if self._stop.is_set() or len(self._connections) >= 4:
                    con.close()
                    continue
                worker = threading.Thread(target=self._serve_one, args=(con,), daemon=True)
                self._connections[con] = worker
                worker.start()

    def close(self):
        if not self._listener or self._stop.is_set():
            return
        self._stop.set()
        self._listener.close()
        self._server.join()
        self.path.unlink(missing_ok=True)
        with self._lock:
            running = list(self._connections.items())
            for con, _ in running:
                with contextlib.suppress(OSError):
                    con.shutdown(socket.SHUT_RDWR)
        # Existing workers enforce their own execution + Docker cleanup deadlines.
        for _, thread in running:
            thread.join()

    def _pinned(self):
        with self._image_lock:
            if self._image is None:
                self._image = self._resolve()
            return self._image

    def _serve_one(self, con):
        try:
            req = _receive(con, CELL_LIMIT, 10)
            op = req.get("op")
            if op == "image" and set(req) == {"op"}:
                _send(con, {"image": self._pinned()}, 4096)
                return
            _require(
                op in self._slots
                and set(req) == ({"op", "source", "frames"} if op == "cell" else {"op", "source"})
            )
            source = _source(req["source"])
            slot = self._slots[op]
            _require(slot.acquire(blocking=False), "sandbox worker limit reached")
            try:
                if op == "cell":
                    _send(con, self._cell(source, req["frames"], con), REPLY_LIMIT)
                else:
                    self._session(con, source)
            finally:
                slot.release()
        except (EOFError, ConnectionError):
            pass
        except Exception as exc:
            with contextlib.suppress(Exception):
                _send(con, {"error": _error(exc)}, 16384)
        finally:
            con.close()
            with self._lock:
                self._connections.pop(con, None)

    def _cell(self, source, frames, con=None):
        _require(isinstance(frames, dict))
        _names(frames)
        with tempfile.TemporaryDirectory(prefix="steward-cell-") as tmp:
            directory = Path(tmp)
            # Opaque bytes only. Do not open untrusted NPZs on the host.
            if con is not None and type(frames["f0.npz"]) is int:
                _read_packets(con, frames, directory)
            else:
                remaining = 24 * MIB
                for name, encoded in frames.items():
                    raw = _bytes(encoded, min(8 * MIB, remaining))
                    remaining -= len(raw)
                    (directory / name).write_bytes(raw)
            case = directory / "case"
            image, _ = self._pinned()
            _require(not self._stop.is_set(), "broker shutting down")
            reply = {"artifacts": {}}
            try:
                self._run(source, directory, case, names=sorted(frames), image_id=image)
            except Exception as exc:
                reply["failure"] = _error(exc).replace(tmp, "<sandbox>")
            for name, cap in FILES.items():
                f = case / name
                if f.is_file() and 0 < f.stat().st_size <= cap:
                    raw = f.read_bytes()
                    if name in ("stderr.log", "error.txt"):
                        raw = raw.replace(os.fsencode(tmp), b"<sandbox>")
                    reply["artifacts"][name] = _b64(raw)
            return reply

    def _session(self, con, source):
        image = self._pinned()
        _require(not self._stop.is_set(), "broker shutting down")
        plugin = self._plugin(source, image)
        pixels = b""
        try:
            _send(con, {"hooks": plugin.hooks}, 4096)
            while not self._stop.is_set():
                msg = _receive(con, PLUGIN_LIMIT, 3, idle=IDLE_SECONDS)
                if msg == {"op": "close"}:
                    break
                _require(set(msg) == {"op", "meta", "pixels", "timeout"} and msg["op"] == "call")
                meta, timeout = msg["meta"], msg["timeout"]
                _require(type(timeout) in (int, float) and 0 < timeout <= 0.25)
                _require(isinstance(meta, dict) and not {"source", "seq"}.intersection(meta))
                shape = meta.get("image_shape")
                _require(
                    isinstance(shape, list)
                    and len(shape) == 2
                    and all(type(x) is int and 1 <= x <= 4096 for x in shape)
                )
                if msg["pixels"] is not None:
                    pixels = _bytes(msg["pixels"], 5 * MIB)
                _require(len(pixels) == shape[0] * shape[1] * 5, "invalid plugin RGB-D size")
                result = plugin.call(meta, pixels, timeout=timeout)
                _send(con, {"result": result}, 128 * 1024)
        finally:
            plugin.close()
        _send(con, {"closed": True}, 1024)


def _connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(5)
        sock.connect(os.fspath(path))
    except BaseException:
        sock.close()
        raise
    return sock


def _rpc(sock, message, cap, timeout, packets=None):
    try:
        _send(sock, message, cap)
        if packets is not None:
            deadline = time.monotonic() + 10
            for name, n in sorted(message["frames"].items()):
                if n != "=f0":
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("RGB-D upload timed out")
                    sock.settimeout(left)
                    sock.sendall(packets[name])
        resp = _receive(sock, REPLY_LIMIT, timeout)
    except EOFError as e:
        raise RuntimeError("sandbox broker disconnected") from e
    if "error" in resp:
        raise ValueError(resp["error"])
    return resp


def install_client(path):
    """Install before the perception stack. Return the host-stop notification callback."""
    from steward.ego import plugin_worker, python_worker
    terminal = threading.Event()

    def resolve_image():
        with _connect(path) as sock:
            return tuple(_rpc(sock, {"op": "image"}, 1024, 15)["image"])

    def run_code(source, frames_dir, case_dir, names=None, image_id=None):
        frames, case = Path(frames_dir), Path(case_dir)
        _source(source)
        if image_id is not None:
            _require(image_id == resolve_image()[0], "worker image differs from pinned image")
        if names is None:
            names = sorted(p.name for p in frames.iterdir() if FRAME.fullmatch(p.name))
        _names(names)
        data = {}
        remaining = PACKET_LIMIT
        for name in names:
            f = frames / name
            _require(f.is_file() and not f.is_symlink() and 0 < f.stat().st_size <= min(FRAME_LIMIT, remaining),
                     "RGB-D frame exceeds worker budget")
            with f.open("rb") as stream:
                data[name] = stream.read(min(FRAME_LIMIT, remaining) + 1)
            _require(0 < len(data[name]) <= min(FRAME_LIMIT, remaining))
            remaining -= len(data[name])
        # Snapshot the bytes sent, rather than trusting the input paths to stay unchanged.
        case.mkdir(parents=True)
        destination = case / "inputs" / "data"
        destination.mkdir(parents=True)
        for name, raw in data.items():
            target = destination / name
            target.write_bytes(raw)
            target.chmod(0o444)
        program = case / "inputs" / "program.py"
        program.write_text(source, encoding="utf8")  # match python_worker.run_code's manifest
        program.chmod(0o444)
        sizes = {k: len(v) for k, v in data.items()}
        large = max(sizes.values()) > 8 * MIB or sum(sizes.values()) > 24 * MIB
        if large:
            for name, packet in data.items():
                if name.startswith("cam_") and packet == data["f0.npz"]:
                    sizes[name] = "=f0"
                    break
            _stream_layout(sizes)
        req = dict(op="cell", source=source, frames=sizes if large else {k: _b64(v) for k, v in data.items()})
        with _connect(path) as sock:
            resp = _rpc(sock, req, CELL_LIMIT, 95, packets=data if large else None)
        for name, encoded in resp["artifacts"].items():
            _require(name in FILES)
            (case / name).write_bytes(_bytes(encoded, FILES[name]))
        if "failure" in resp:
            raise ValueError(resp["failure"])
        return json.loads((case / "result.json").read_bytes())

    class PluginProcess:
        def __init__(self, source, image):
            _require(tuple(image) == resolve_image(), "plugin image differs from pinned image")
            self._previous = None
            self._stream = _connect(path)
            try:
                self.hooks = _rpc(self._stream, {"op": "plugin", "source": _source(source)}, MIB, 30)["hooks"]
            except BaseException:
                self._stream.close()
                raise

        def call(self, meta, pixels=b"", timeout=0.25):
            # on_estimate and on_motion share the same sample. Never reuse across processes.
            raw = bytes(pixels)
            message = dict(
                op="call", meta=meta, timeout=timeout, pixels=None if raw == self._previous else _b64(raw)
            )
            try:
                result = _rpc(self._stream, message, PLUGIN_LIMIT, 3)["result"]
                self._previous = raw
                return result
            except BaseException:
                self._stream.close()
                raise

        def close(self):
            if self._stream.fileno() != -1:
                with self._stream, contextlib.suppress(ValueError, RuntimeError, OSError):
                    # During a live replacement, wait for the previous plugin to release
                    # its slot. After host stop, EOF already drives _session's finally.
                    # CellBroker.close joins that cleanup outside the robot exit deadline.
                    if not terminal.is_set():
                        _rpc(self._stream, {"op": "close"}, 1024, 15)

    plugin_worker.resolve_image = resolve_image
    plugin_worker.PluginProcess = PluginProcess
    python_worker.run_code = run_code
    return terminal.set
