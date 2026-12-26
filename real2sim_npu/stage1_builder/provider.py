"""Optional per-run bridge. Only the parent reads a key, from a terminal without echo."""
from contextlib import contextmanager
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import resource
import secrets
import threading

import requests


@contextmanager
def deepseek():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Refuse noninteractive execution if no controlling terminal exists.
    with open("/dev/tty", "w") as tty:
        key = getpass("DeepSeek API key for this run: ", stream=tty).strip()
    if not key:
        raise ValueError("Missing API key")
    ticket = secrets.token_hex(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            if not secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + ticket):
                return self.send_error(401)
            self.connection.settimeout(60)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 40_000_000:
                    return self.send_error(413)
                body = self.rfile.read(size)
                for message in json.loads(body)["messages"]:
                    parts = message.get("content")
                    if isinstance(parts, list):
                        for part in parts:
                            if part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/"):
                                continue
                            if part["type"] != "text":
                                return self.send_error(400)
            except (KeyError, ValueError, TypeError, AttributeError):
                return self.send_error(400)
            with requests.Session() as client:
                client.trust_env = False
                sent = False
                try:
                    with client.post("https://api.deepseek.com/chat/completions", data=body,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                                     stream=True, allow_redirects=False, timeout=(15, 300)) as res:
                        if res.status_code != 200:
                            return self.send_error(res.status_code if 400 <= res.status_code < 600 else 502)
                        self.send_response(200)
                        self.send_header("Content-Type", res.headers.get("Content-Type", "application/json"))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        sent = True
                        for chunk in res.iter_content(1024):
                            self.wfile.write(chunk)
                except (requests.RequestException, OSError):
                    if not sent:
                        self.send_error(502)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", ticket
        finally:
            server.shutdown()
            thread.join()
