"""Per-episode host relay and the isolated container's loopback bridge (stdlib only)."""

from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
from select import select
import socket
from socketserver import BaseRequestHandler, TCPServer, ThreadingMixIn
from threading import BoundedSemaphore, Event, Lock, Thread


MESSAGES = "/anthropic/v1/messages"
SEGMENT = "/sam3/api/segment"
# Allow the provider's 20 MiB of inline images plus the conversation and tool definitions.
ROUTES = {MESSAGES: ("deepseek", "api.deepseek.com", 32 * 1024 * 1024),
          SEGMENT: ("sam", "127.0.0.1", 4 * 1024 * 1024)}
MAX_REPLY = 8 * 1024 * 1024
STREAM_IDLE_S = 300  # DSH DeepSeek provider default, per read, not total stream time.
BRIDGE_IDLE_S = STREAM_IDLE_S + 30
TOOL_BETA = "mid-conversation-tool-changes-2026-07-01"


class Usage:
    """Bound provider concurrency without cutting a valid episode short."""

    def __init__(self):
        self.lock = Lock()
        self.slots = {"deepseek": BoundedSemaphore(1), "sam": BoundedSemaphore(4)}
        self.completed = {"deepseek": 0, "sam": 0}

    @contextmanager
    def slot(self, service):
        slot = self.slots[service]
        if not slot.acquire(timeout=10):
            yield False
            return
        try:
            yield True
        finally:
            slot.release()

    def record(self, service):
        with self.lock:
            self.completed[service] += 1

    def counts(self):
        with self.lock:
            return self.completed.copy()


def _message(body):
    """Validate the destination model and preserve the project's token budgets."""
    data = json.loads(body)
    if (not isinstance(data, dict) or data.get("model") not in ("deepseek-flash", "deepseek-v4-flash")
            or data.get("stream") is not True or not isinstance(data.get("messages"), list)
            or not data["messages"] or type(data.get("max_tokens")) is not int or data["max_tokens"] < 1):
        raise ValueError("Unsupported Messages request")
    # Only inline media may accompany this episode, never references to account files.
    def inline_only(value):
        if isinstance(value, dict):
            if "file_id" in value or value.get("type") == "url":
                raise ValueError("External media are disabled")
            for child in value.values():
                inline_only(child)
        elif isinstance(value, list):
            for child in value:
                inline_only(child)

    inline_only(data["messages"])
    thinking = data.get("thinking")
    if isinstance(thinking, dict) and "budget_tokens" in thinking:
        budget = thinking["budget_tokens"]
        if type(budget) is not int or not 0 < budget < data["max_tokens"]:
            raise ValueError("Invalid thinking budget")
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class _Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        # Even a malformed request line may contain sensitive text.
        pass

    def _headers(self, status, content_type="application/json", length=0):
        self.send_response_only(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def do_GET(self):
        self._headers(200 if self.path == "/health" else 404)

    def do_POST(self):
        if self.path not in ROUTES:
            return self._headers(404)
        service, host, limit = ROUTES[self.path]
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch("[1-9][0-9]{0,8}", lengths[0])):
            return self._headers(400)
        size = int(lengths[0])
        if size > limit:
            return self._headers(413)
        # Bound concurrent JSON decoding as well as upstream requests.
        with self.server.usage.slot(service) as acquired:
            if not acquired or self.server.closing.is_set():
                return self._headers(503)
            self._read_and_forward(service, host, size)

    def _read_and_forward(self, service, host, size):
        body = self.rfile.read(size)
        if len(body) != size:
            return self._headers(400)
        mime = self.headers.get("Content-Type", "")
        if service == "deepseek":
            if self.headers.get_content_type() != "application/json":
                return self._headers(415)
            try:
                body = _message(body)
            except (ValueError, RecursionError):
                return self._headers(400)
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
                       "anthropic-version": "2023-06-01", "x-api-key": self.server.key}
            if self.headers.get("anthropic-beta") == TOOL_BETA:
                headers["anthropic-beta"] = TOOL_BETA
        else:
            if not re.fullmatch("multipart/form-data; boundary=[0-9a-f]{32}", mime):
                return self._headers(415)
            headers = {"Content-Type": mime}
        self._forward(service, host, body, headers)

    def _forward(self, service, host, body, headers):
        self.started = False
        try:
            # The shared SAM gateway balances across four devices. Use one local replica.
            if service == "sam":
                upstream, path = HTTPConnection(host, 18100, timeout=120), "/api/segment"
            else:
                upstream, path = HTTPSConnection(host, timeout=STREAM_IDLE_S), MESSAGES
            with closing(upstream) as connection:
                connection.request("POST", path, body, headers)
                with connection.getresponse() as response:
                    if response.status != 200:
                        return self._headers(response.status if 400 <= response.status <= 599 else 502)
                    self._reply(response, service)
        except (OSError, HTTPException, ValueError, RecursionError):
            # Never pass credentials, upstream errors or redirects back to PR code.
            if not self.started:
                self._headers(502)

    def _reply(self, response, service):
        kind = response.headers.get_content_type()
        if service == "sam":
            raw = response.read(MAX_REPLY + 1)
            if kind != "application/json" or len(raw) > MAX_REPLY or response.length:
                raise ValueError("Expected bounded SAM response")
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise ValueError("Missing SAM results")
            self.started = True
            self._headers(200, kind, len(raw))
            self.wfile.write(raw)
        else:
            if kind != "text/event-stream":
                raise ValueError("Expected Messages stream")
            self.started = True
            self._headers(200, kind, None)
            while True:
                # Bound one buffered line. DSH and the episode driver own the stream lifetime.
                line = response.readline(MAX_REPLY + 1)
                if (not line or len(line) > MAX_REPLY or self.server.closing.is_set()
                        or self.server.key.encode() in line):
                    raise ValueError("Invalid or incomplete Messages stream")
                if line.startswith(b"data:"):
                    data = json.loads(line[5:])
                    if not isinstance(data, dict) or data.get("type") == "error":
                        raise ValueError("Messages error")
                    if data.get("type") == "message_stop":
                        self.wfile.write(line + b"\n")
                        break
                self.wfile.write(line)
        self.server.usage.record(service)


class _Server(ThreadingMixIn, TCPServer):
    """Join all request threads on close. Limit even direct socket users in the container."""

    def __init__(self, address, handler):
        self.slots = BoundedSemaphore(6)
        self.closing = Event()
        super().__init__(address, handler)

    def process_request(self, request, address):
        if self.slots.acquire(blocking=False):
            super().process_request(request, address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, request, address):
        # Close a broken local connection without logging user input or credential errors.
        pass


@contextmanager
def serve(socket_path: Path, key: str):
    """Expose only api.sock in a private bind directory until the episode finishes."""
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Missing or invalid DeepSeek credential")

    class UnixServer(_Server):
        address_family = socket.AF_UNIX

    with UnixServer(str(socket_path), _Handler) as server:
        try:
            socket_path.chmod(0o666)
            server.key, server.usage = key, Usage()
            thread = Thread(target=server.serve_forever, args=(0.1,))
            thread.start()
            try:
                yield server.usage
            finally:
                server.closing.set()
                server.shutdown()
                thread.join()
        finally:
            socket_path.unlink(missing_ok=True)


class _Bridge(BaseRequestHandler):
    """Move bytes between the two container-local endpoints without accessing credentials."""

    def handle(self):
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(BRIDGE_IDLE_S)
            self.request.settimeout(BRIDGE_IDLE_S)
            peer.connect(self.server.path)
            sockets = (self.request, peer)
            while True:
                ready, _, _ = select(sockets, [], [], BRIDGE_IDLE_S)
                if not ready:
                    return
                for source in ready:
                    chunk = source.recv(65536)
                    if not chunk:
                        return
                    (peer if source is self.request else self.request).sendall(chunk)


if __name__ == "__main__":
    with _Server(("127.0.0.1", 18650), _Bridge) as bridge:
        bridge.path = "/relay/api.sock"
        bridge.serve_forever()
