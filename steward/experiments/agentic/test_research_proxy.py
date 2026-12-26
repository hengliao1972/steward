"""Local mock services only. Run on Linux to include the actual Unix hop."""

import ast
import concurrent.futures
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from research_proxy import Proxy, _ROUTES


class _Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.calls.append((self.path, self.headers, body))
        if self.path == "/clock/wait":
            self.server.waiting.set()
            self.server.release.wait(3)
        binary = self.path.startswith("/sensors/rgbd")
        data = b"PK\x00\xff" if binary else body or b"{}"
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/octet-stream" if binary else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Location", "http://untrusted.invalid/")
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET


class TestProxy(unittest.TestCase):
    def setUp(self):
        mock = self.mock = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
        mock.calls, mock.status = [], 200
        mock.waiting, mock.release = threading.Event(), threading.Event()
        threading.Thread(target=mock.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(mock.server_close)
        self.addCleanup(mock.shutdown)
        self.addCleanup(mock.release.set)

    def proxy(self, kind="robot", listen=0, target=None):
        p = Proxy(listen, target or self.mock.server_port, kind).start()
        self.addCleanup(p.close)
        return p

    def call(self, p, path, body=None, media="application/json"):
        c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=4)
        try:
            c.request(
                "GET" if body is None else "POST",
                path,
                body,
                {"Host": "untrusted.invalid", "Content-Type": media, "Authorization": "strip"},
            )
            response = c.getresponse()
            self.assertIsNone(response.getheader("Location"))
            return response.status, response.read()
        finally:
            c.close()

    def test_lite_matches_frozen_source(self):
        source = Path(__file__).resolve().parents[2] / "src/steward/ego/universal_lite.py"
        if not source.is_file():
            self.skipTest("source not bundled")
        routes = next(
            ast.literal_eval(n.value)
            for n in ast.parse(source.read_text(encoding="utf-8")).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_LITE_ROUTES"
        )
        routes.add(("POST", "/ego/perception/locate"))
        self.assertEqual(routes, {(m, p) for m, paths in _ROUTES["ego"].items() for p in paths})

    def test_robot_rgbd_and_command(self):
        p = self.proxy()
        self.assertEqual(self.call(p, "/sensors/rgbd?camera=eye_in_hand"), (200, b"PK\x00\xff"))
        self.mock.status = 409
        self.assertEqual(self.call(p, "/command", b'{"a":1}'), (409, b'{"a":1}'))
        self.assertEqual(len(self.mock.calls), 2)
        for _, headers, _ in self.mock.calls:
            self.assertEqual(headers["Host"], "127.0.0.1:%d" % self.mock.server_port)
            self.assertNotIn("Authorization", headers)

    def test_restricted_routes(self):
        for kind, path, body, wrong in (
            ("point", "/locate", b"{}", "/health"),
            ("ego", "/ego/summary?entity=e%3A8&max_age_s=1", None, "/ego/query"),
            ("ego", "/ego/perception/locate", b"{}", "/ego/explore"),
            ("sam", "/api/segment", b"--abc\r\n\x00\xff", "/api/health"),
        ):
            p = self.proxy(kind)
            media = "multipart/form-data; boundary=abc" if kind == "sam" else "application/json"
            self.assertEqual(self.call(p, path, body, media), (200, body or b"{}"))
            self.assertEqual(self.call(p, wrong, body, media)[0], 403)
        self.assertEqual(len(self.mock.calls), 4)

    def test_denied_without_forward(self):
        p = self.proxy()
        for path in [
            "/score",
            "/score-progress.jsonl",
            "//identity",
            "/sensors/../identity",
            "/%69dentity",
            "/identity?next=score",
            "/camera/rgb?width=65535",
            "/sensors/rgbd?camera=a&camera=b",
            "/sensors/rgbd?camera=%2Fscore",
            "http://untrusted.invalid/identity",
            "/command",
        ]:
            self.assertEqual(self.call(p, path)[0], 403, path)
        for request in [
            b"GET /sensors HTTP/1.1\r\nUpgrade: websocket",
            b"CONNECT localhost:80 HTTP/1.1",
            b"POST /command HTTP/1.1",
            b"POST /command HTTP/1.1\r\nTransfer-Encoding: chunked",
            b"POST /command HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 0",
            b"POST /command HTTP/1.1\r\nContent-Length: 99999999",
        ]:
            with socket.create_connection(("127.0.0.1", p.port), timeout=3) as s:
                s.sendall(request + b"\r\n\r\n")
                self.assertTrue(s.recv(128).startswith(b"HTTP/1.1 4"), request)
        self.assertEqual(self.mock.calls, [])

    def test_no_redirect_and_limits(self):
        p = self.proxy()
        self.mock.status = 307
        self.assertEqual(self.call(p, "/identity")[0], 502)
        self.mock.status = 200
        with patch.dict("research_proxy._MAX_OUT", robot=1):
            self.assertEqual(self.call(p, "/identity")[0], 502)
        self.assertEqual(len(self.mock.calls), 2)

    def test_wait_does_not_block_sensors(self):
        p = self.proxy()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.call, p, "/clock/wait", b"{}")
            self.assertTrue(self.mock.waiting.wait(1))
            self.assertEqual(self.call(p, "/identity")[0], 200)
            self.assertFalse(future.done())
            self.mock.release.set()
            self.assertEqual(future.result()[0], 200)

    def test_safe_bind(self):
        for target in [0, True, -1, 65536, "http://localhost", Path("relative")]:
            with self.assertRaises(ValueError):
                Proxy(0, target, "robot")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                Proxy(path, 9000, "robot").start()
            self.assertEqual(path.read_bytes(), b"keep")

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires AF_UNIX")
    def test_unix_round_trip_and_safe_close(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            inner = self.proxy(listen=path)
            try:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o666)
                with self.assertRaises(FileExistsError):
                    Proxy(path, 9000, "robot").start()
                outer = self.proxy(target=path)
                self.assertEqual(self.call(outer, "/sensors/rgbd"), (200, b"PK\x00\xff"))
                self.assertEqual(self.call(outer, "/command", b"{}"), (200, b"{}"))
            finally:
                inner.close()
            self.assertFalse(path.exists())
            replacement = self.proxy(listen=path)
            path.unlink()
            path.write_bytes(b"keep")
            replacement.close()
            self.assertEqual(path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
