"""No external ports. Set RSI_LIVE_CPU=1 on a Docker worker to also test a disposable robot."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen, Request
from urllib.parse import parse_qs, urlparse
import io

from research_runtime import IsolatedRobot, copy_reports, pinned_sources
from research_policy import encode, source
from baseline96 import load_baseline, _contents
import promotion96


class RuntimeTest(unittest.TestCase):
    def test_no_exposure(self):
        a = {"robot": "a"}
        b = {"robot": "b"}
        k = ("robocasa", 0)

        def trial(name):
            return {k: {"source_hits": {name: 1}}}

        p = trial("a.py@hello")
        self.assertFalse(promotion96.no_exposure(a, b, {}, p, p))
        for name in ("a.py@hello[deletion]", "c.toml@segment[usage]", "a.py@other"):
            self.assertEqual(promotion96.no_exposure(a, b, {}, p, trial(name)), {k})

    def test_filter(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            dst = Path(t) / "trial"
            out.mkdir()
            for f in ["result.json", "actor.jsonl", "policy.json", "shared.jsonl", "cells.jsonl"]:
                (out / f).write_text("[]")
            copy_reports(out, dst)
            self.assertEqual(sorted(x.name for x in dst.iterdir()), ["cells.jsonl", "shared.jsonl"])

    def test_pure_removal_requires_control_line_and_two_visits(self):
        file = "src/steward/ego/example.py"

        def version(src):
            return {"robot": json.dumps({"changes": {file: src}})}

        a = version("def f(x):\n    x = x + 3\n    return x\n")
        b = version("def f(x):\n    return x\n")
        key = ("libero", 85)
        hit = {key: dict(source_hits={file + "@f[deletion]": 1})}
        control = {key: dict(source_lines={file: [2, 3]})}
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, hit), set())
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, {key: {}}), {key})
        control[key]["source_lines"][file] = [3]
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, hit), {key})

    @unittest.skipUnless(os.getenv("RSI_LIVE_CPU") == "1", "explicit Docker test")
    def test_docker_isolation(self):
        from lite.test_lite_integration import FakePort
        import numpy as np

        robot = FakePort("libero-mounted-panda")

        class Fake(BaseHTTPRequestHandler):
            def do_GET(self):
                data = robot.identity() if self.path == "/identity" else robot.sensors()
                payload = json.dumps(data).encode()
                kind = "application/json"
                if self.path.startswith("/sensors/rgbd?"):
                    buf = io.BytesIO()
                    cam = parse_qs(urlparse(self.path).query)["camera"][0]
                    np.savez(
                        buf,
                        header=json.dumps(dict(data, episode="offline")),
                        camera=cam,
                        depth=np.full((128, 128), 460, dtype=np.uint16),
                        fovy=48.0,
                        rgb=np.zeros((128, 128, 3), dtype=np.uint8),
                    )
                    payload = buf.getvalue()
                    kind = "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        with tempfile.TemporaryDirectory() as t, ThreadingHTTPServer(("127.0.0.1", 0), Fake) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.shutdown)
            rev = Path(t) / "rev"
            rev.mkdir()
            with patch.dict(
                os.environ,
                RSI_REV=str(rev),
                STEWARD_POINT_SAM_PORT="1",
                RSI_NATIVE_CORE="1",
                RSI_RESEARCH="1",
                STEWARD_EGO_ENGINE="universal_lite",
                RSI_LITE_BIDIRECTIONAL="1",
                SAM_PORT_BASE="1",
            ):
                name = "src/steward/ego/point_location.py"
                candidate = load_baseline()
                code = (source() / name).read_text()
                candidate["robot"] = encode(
                    {
                        name: code.replace(
                            "dict(pointSegmentation=True,", "dict(offlineProbe=42,pointSegmentation=True,"
                        )
                    }
                )
                files = _contents(candidate)
                for k, v in files.items():
                    (rev / k).write_bytes(v)
                version = dict(
                    files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                    sources=pinned_sources(),
                )
                b = IsolatedRobot(Path(t), srv.server_port, 0, robot.body, version)
                b.start(dict(remainingSeconds=60, physicsSteps=0, horizonSteps=10))
                try:
                    with urlopen(f"http://127.0.0.1:{srv.server_port+1}/ego/control", timeout=10) as response:
                        data = json.load(response)
                    self.assertEqual(data.get("engine"), "universal_lite")
                    self.assertEqual(data.get("offlineProbe"), 42)
                    program = (
                        "import numpy as np\nwith np.load(DATA/'f0.npz') as d:\n"
                        "    result={'distance':int(np.median(d['depth_mm']))}"
                    )
                    req = Request(
                        f"http://127.0.0.1:{srv.server_port+1}/ego/perception/python",
                        json.dumps(dict(source=program)).encode(),
                        {"Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=40) as response:
                        record = json.load(response)
                    self.assertEqual(record.get("result"), dict(distance=460), str(record)[:350])
                    self.assertFalse(b.busy())
                finally:
                    state = b.close()
                self.assertTrue(any(k.endswith(".capabilities") for k in state["source_hits"]))
                self.assertTrue(state["source_lines"].get(name))
                self.assertEqual(code, (source() / name).read_text())
                self.assertFalse(robot.commands)
                self.assertTrue((Path(t) / "cells.jsonl").is_file())
                self.assertEqual(len(list(Path(t).rglob("*/inputs/data/f0.npz"))), 1)
