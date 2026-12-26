"""Check each DSH profile's first model request on loopback without a model account."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import trial

# Tool arrays from isolated DSH sessions, including schema, description and order.
SNAPSHOTS = {
    ("bridge", "0"): (14, "00586873a253c6faeae31a30c06745372411cc01c6fc055d63bae9485c5f775e"),
    ("universal_lite", "0"): (17, "4ec71b9dfcc7d31d28c5d62fa028feb830de5de7d6e233af53d2d27317bccbd6"),
    ("universal_lite", "1"): (32, "7dda63f8c22507c340d3762421d72d44888bf9ff13443b1a3ce5b9705adf67c2"),
}


def capture(engine, legacy):
    requests = Queue()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(dict(assemblyProfile="off", perceptionPython=True, runtimePlugins=True))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "tools" in body:
                requests.put(body["tools"])
            self.reply({"error": {"message": "End of offline capture"}}, 400)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as tmp:
        port = server.server_port
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with patch.dict(os.environ, STEWARD_EGO_ENGINE=engine, STEWARD_LITE_LEGACY_SKILLS=legacy,
                            DEEPSEEK_API_KEY="offline", DEEPSEEK_BASE_URL=f"http://127.0.0.1:{port}"):
                guidance, version = trial.policy()
                actor, reader, _ = trial.launch_agent(Path(tmp), port, "offline", guidance, version)
            try:
                return requests.get(timeout=45)
            finally:
                trial.stop(actor)
                reader.join(timeout=5)
                if reader.is_alive():
                    raise RuntimeError("DSH output stream did not close")
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    for (engine, flag), expected in SNAPSHOTS.items():
        tools = capture(engine, flag)
        raw = json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        actual = len(tools), hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Review {engine} legacy={flag} tools. Expected {expected}, got {actual}")
        print(engine, flag, *actual)
