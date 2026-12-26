"""Fixed-destination HTTP relay for a --network none Lite research container.

Use a private, per-trial directory. Mount host-owned sockets read-only, and a
separate writable directory for the container's Ego listener. Each side enforces
the same frozen routes. Neither side imports candidate code or follows redirects.
"""

from __future__ import annotations

import contextlib
import http.client
import os
from pathlib import Path
import re
import socket
import socketserver
import stat
import threading
from urllib.parse import parse_qsl, urlencode

# Public robot ports, Sam3Client, point_location and UniversalLiteRuntime.
# Never derive a permission set from runtime/candidate modules.
_ROUTES = {
    "robot": {
        "GET": {
            "/identity",
            "/sensors",
            "/sensors/proprioception",
            "/sensors/kinematics",
            "/sensors/rgbd",
            "/camera/rgb",
            "/sensors/cameras",
            "/sensors/cameras/calibration",
        },
        "POST": {"/command", "/telemetry", "/clock/wait", "/clock/release", "/clock/renew"},
    },
    "sam": {"POST": {"/api/segment"}},
    "point": {"POST": {"/locate"}},
    "ego": {
        "GET": {"/ego/control", "/ego/state", "/ego/summary", "/ego/receipt", "/skill/status"},
        "POST": {
            "/ego/perception/python",
            "/ego/perception/locate",
            "/ego/estimator/plugin",
            "/ego/predict",
            "/skill/run",
            "/skill/wait",
            "/skill/stop",
            "/ego/alert",
            "/ego/move-tcp-delta",
            "/ego/gripper",
            "/ego/base-delta",
        },
    },
}
_QUERY = {
    "/sensors/rgbd": {"camera"},
    "/camera/rgb": {"camera", "width", "height"},
    "/ego/receipt": {"id"},
    "/skill/status": {"job"},
    "/ego/summary": {"entity", "position_tolerance_mm", "size_tolerance_mm", "max_age_s"},
}
_TIMEOUT = {"robot": 120, "sam": 130, "point": 42, "ego": 420}
_MIB = 1024 * 1024
_MAX_IN = {"robot": 2 * _MIB, "sam": 18 * _MIB, "point": 18 * _MIB, "ego": 8 * _MIB}
_MAX_OUT = {"robot": 32 * _MIB, "sam": 32 * _MIB, "point": 8 * _MIB, "ego": 32 * _MIB}
_JSON = re.compile(r'application/json(?:; *charset="?utf-8"?)?', re.I)
_FORM = re.compile(r"multipart/form-data; *boundary=[a-zA-Z0-9_.-]{1,70}", re.I)
_LOCAL = "127.0.0.1"


class _Denied(Exception):
    def __init__(self, status=403):
        self.status = status


def _route(kind, method, raw):
    path, sep, query = raw.partition("?")
    if path not in _ROUTES[kind].get(method, ()):
        raise _Denied()
    if not sep:
        return path
    if path not in _QUERY or not query:
        raise _Denied()
    args = parse_qsl(query, keep_blank_values=True, strict_parsing=True, max_num_fields=4)
    if len(dict(args)) != len(args):
        raise _Denied()
    for key, value in args:
        if key not in _QUERY[path] or not re.fullmatch(r"[a-zA-Z0-9_:.+-]{1,128}", value):
            raise _Denied()
        if key in {"width", "height"} and not (value.isdecimal() and 0 < int(value) <= 2048):
            raise _Denied()
    return path + "?" + urlencode(args)


class _Upstream(http.client.HTTPConnection):
    """Connect once to a configured socket, ignoring Host and proxy settings."""

    def __init__(self, target, timeout):
        self.target = target
        super().__init__(_LOCAL, target if isinstance(target, int) else 80, timeout=timeout)

    def connect(self):
        if isinstance(self.target, Path):
            if not stat.S_ISSOCK(self.target.lstat().st_mode) and os.name != "nt":
                raise OSError("invalid target")
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(self.timeout)
            self.sock.connect(str(self.target))
        else:
            super().connect()


class _Handler(socketserver.StreamRequestHandler):
    # Only one request per connection. Rebuild the request and response from
    # scratch. No upgrades, CONNECT, transfer coding, pipelining or header relay.
    timeout = 15

    def _read(self):
        request = self.rfile.readline(4097)
        match = re.fullmatch(rb"(GET|POST) (/[!-~]{0,4060}) HTTP/1\.[01]\r\n", request)
        if not match:
            raise _Denied()
        method, raw = (s.decode("ascii") for s in match.groups())
        headers = {}
        remaining = 16384
        while remaining > 0:
            line = self.rfile.readline(remaining)
            remaining -= len(line)
            if line == b"\r\n":
                break
            field = re.fullmatch(rb"([A-Za-z0-9-]+):[ \t]*([ -~]*)\r\n", line)
            if not field:
                raise _Denied(400)
            name, value = field.groups()
            key = name.decode("ascii").lower()
            if key in headers or key in {
                "upgrade",
                "expect",
                "transfer-encoding",
                "content-encoding",
                "trailer",
                "proxy-connection",
            }:
                raise _Denied(400)
            headers[key] = value.decode("ascii").strip()
        else:
            raise _Denied(431)
        if headers.get("connection", "close").lower() not in {"close", "keep-alive"}:
            raise _Denied(400)
        if method == "POST" and "content-length" not in headers:
            raise _Denied(411)
        length = headers.get("content-length", "0")
        if not re.fullmatch(r"[0-9]{1,10}", length):
            raise _Denied(400)
        n = int(length)
        if n > _MAX_IN[self.server.kind]:
            raise _Denied(413)
        outbound = {"Connection": "close"}
        if method == "GET":
            if n:
                raise _Denied(400)
            return method, _route(self.server.kind, method, raw), None, outbound
        # Drain a well-framed bounded POST before rejecting its path. Closing
        # with an unread request body can reset TCP and lose the HTTP error.
        body = self.rfile.read(n)
        if len(body) != n:
            raise _Denied(400)
        path = _route(self.server.kind, method, raw)
        media = headers.get("content-type", "")
        pattern = _FORM if self.server.kind == "sam" else _JSON
        if not pattern.fullmatch(media):
            raise _Denied(415)
        outbound["Content-Type"] = media
        return method, path, body, outbound

    def _relay(self, request):
        kind = self.server.kind
        limit = _MAX_OUT[kind]
        with contextlib.closing(_Upstream(self.server.target, _TIMEOUT[kind])) as up:
            if self.server.stopping.is_set():
                raise _Denied(503)
            up.request(*request)
            with up.getresponse() as reply:
                if not (200 <= reply.status <= 299 or 400 <= reply.status <= 599):
                    raise _Denied(502)
                if reply.length is not None and reply.length > limit:
                    raise _Denied(502)
                media = reply.getheader("Content-Type", "application/octet-stream")
                if media not in {
                    "image/png",
                    "application/octet-stream",
                    "text/plain",
                } and not _JSON.fullmatch(media):
                    media = "application/octet-stream"
                body = reply.read(limit + 1)
                if len(body) > limit or reply.length:
                    raise _Denied(502)
                return reply.status, media, body

    def handle(self):
        try:
            status, media, body = self._relay(self._read())
        except (_Denied, ValueError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, _Denied):
                status = exc.status
            elif isinstance(exc, TimeoutError):
                status = 504
            else:
                status = 400 if isinstance(exc, ValueError) else 502
            media, body = "application/json", b'{"error":"relay rejected request or upstream unavailable"}'
        with contextlib.suppress(OSError):
            reason = http.client.responses.get(status, "Reply")
            self.wfile.write(
                (
                    f"HTTP/1.1 {status} {reason}\r\nContent-Type: {media}\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                ).encode()
            )
            self.wfile.write(body)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 32
    allow_reuse_address = os.name != "nt"

    def __init__(self, listen, target, kind):
        self.kind, self.target = kind, target
        self.stopping = threading.Event()
        self.slots = threading.BoundedSemaphore(8)
        if isinstance(listen, Path):
            self.address_family = socket.AF_UNIX
            self.allow_reuse_address = False
            addr = str(listen)
        else:
            addr = (_LOCAL, listen)
        super().__init__(addr, _Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Proxy:
    """Relay one fixed service. Path means AF_UNIX, int means IPv4 loopback.

    Pass listen=0 to allocate an ephemeral TCP port and read it via .port.
    The host must own the parent directory of any host-side listener.
    """

    def __init__(self, listen: Path | int, target: Path | int, kind: str):
        if kind not in _ROUTES:
            raise ValueError("unknown proxy kind")
        for endpoint, minimum in ((listen, 0), (target, 1)):
            if isinstance(endpoint, Path):
                if not endpoint.is_absolute() or ".." in endpoint.parts or "\0" in str(endpoint):
                    raise ValueError("expected absolute socket path")
            elif type(endpoint) is not int or not minimum <= endpoint <= 65535:
                raise ValueError("expected Path or loopback port")
        self.listen, self.target, self.kind = listen, target, kind
        self.port = self._server = self._bound = self._thread = None

    def start(self):
        if self._server:
            raise RuntimeError("already started")
        uds = isinstance(self.listen, Path)
        if uds and os.path.lexists(self.listen):
            raise FileExistsError(str(self.listen))
        self._server = _Server(self.listen, self.target, self.kind)
        try:
            if uds:
                self._bound = self.listen.lstat()
                if os.name != "nt":
                    self.listen.chmod(0o666)
            else:
                self.port = self._server.server_address[1]
            self._thread = threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True)
            self._thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if not self._server:
            return
        self._server.stopping.set()
        if self._thread and self._thread.is_alive():
            self._server.shutdown()
            self._thread.join()
        self._server.server_close()
        self._server = self._thread = None
        if self._bound:
            with contextlib.suppress(FileNotFoundError):
                current = self.listen.lstat()
                if os.path.samestat(current, self._bound) and (
                    stat.S_ISSOCK(current.st_mode) or os.name == "nt"
                ):
                    self.listen.unlink()
            self._bound = None
