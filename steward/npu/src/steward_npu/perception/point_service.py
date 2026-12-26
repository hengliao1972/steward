"""Loopback HTTP service for RGB-only Qwen and interactive SAM3 localization."""

import argparse
import base64
import http.client
import io
import json
import logging
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from .point_feedback import MODEL, infer
from .point_geometry import as_png, unique_keys
from .point_model import InteractiveSAM

MAX_BODY = 18 * 1024 * 1024
MAX_SIDE = 2048
TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9 '-]{0,94}")


class ServiceError(Exception):
    """An HTTP status and a public error message safe to return to callers."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class LocalVision:
    """Talk only to the operator's loopback Qwen server. Redirects are never followed."""

    def __init__(self, port):
        self.port = port

    def _request(self, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2 if payload is None else 8)
        try:
            if payload is None:
                conn.request("GET", "/health")
            else:
                conn.request("POST", "/identify", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ServiceError(502, "VLM rejected the request")
            raw = response.read(16385)
            if len(raw) > 16384:
                raise ServiceError(502, "VLM response too large")
            data = json.loads(raw, object_pairs_hook=unique_keys)
        except TimeoutError:
            raise ServiceError(504, "VLM timed out") from None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise ServiceError(502, "VLM unavailable or returned invalid JSON") from None
        finally:
            conn.close()
        if (not isinstance(data, dict) or data.get("ok", True) is not True
                or data.get("model") != MODEL):
            raise ServiceError(502, "Unexpected VLM response or model")
        return data

    def health(self):
        if self._request().get("ready") is not True:
            raise ServiceError(503, "VLM is not ready")

    def identify(self, png, question):
        reply = self._request(dict(image=base64.b64encode(png).decode("ascii"), question=question))
        answer, seconds = reply.get("answer"), reply.get("seconds")
        if (not isinstance(answer, str) or not answer.strip() or len(answer) > 2048
                or type(seconds) not in (int, float) or not 0 <= seconds <= 9):
            raise ServiceError(502, "Invalid VLM answer")
        return dict(answer=answer.strip(), model=MODEL, seconds=round(seconds, 4))


def _decode(raw):
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(data, dict) or set(data) != {"target", "image"}:
            raise ValueError
        target, image = data["target"], data["image"]
        if not isinstance(target, str) or not TARGET.fullmatch(target) or not isinstance(image, str):
            raise ValueError
        with Image.open(io.BytesIO(base64.b64decode(image, validate=True)), formats=["PNG"]) as source:
            if (source.mode != "RGB" or "transparency" in source.info
                    or max(source.size) > MAX_SIDE or source.is_animated):
                raise ValueError
            rgb = np.asarray(source)
    except (ValueError, RecursionError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ServiceError(400, "Expected an English target and base64 RGB PNG up to 2048x2048") from None
    return target, rgb


def _locate(raw, vision, sam, trace_dir):
    target, rgb = _decode(raw)
    trace_id = uuid.uuid4().hex
    trace = trace_dir / trace_id if trace_dir is not None else None
    if trace is not None:
        trace.mkdir(mode=0o700)
    mask, evidence = infer(rgb, target, vision, sam, trace=trace)
    return dict(
        ok=True, target=target, model=MODEL, trace_id=trace_id,
        width=rgb.shape[1], height=rgb.shape[0], rgb_sha256=evidence["rgb_sha256"],
        mask=base64.b64encode(as_png(mask)).decode("ascii"), rounds=len(evidence["rounds"]),
        **{key: evidence.get(key) for key in (
            "review", "point_xy", "box_xyxy", "quality", "accepted_round",
            "reason", "vlm_calls", "sam_calls", "seconds",
        )},
    )


class PointServer(ThreadingHTTPServer):
    """Keep a single device owner, including while a timed-out job drains."""

    def __init__(self, port, device, vision, sam, trace_dir=None):
        self.device = device
        self.vision = vision
        self.sam = sam
        self.trace_dir = trace_dir
        self.busy = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam")
        self.deadline = 32
        super().__init__(("127.0.0.1", port), _Handler)

    def locate(self, raw):
        if not self.busy.acquire(blocking=False):
            raise ServiceError(429, "Point service busy")
        try:
            job = self.worker.submit(_locate, raw, self.vision, self.sam, self.trace_dir)
        except RuntimeError:
            self.busy.release()
            raise ServiceError(503, "Point service stopping") from None
        job.add_done_callback(lambda _: self.busy.release())
        try:
            return job.result(timeout=self.deadline)
        except TimeoutError:
            raise ServiceError(504, "Point service timed out") from None

    def server_close(self):
        super().server_close()
        self.worker.shutdown(wait=True)


class _Handler(BaseHTTPRequestHandler):
    server: PointServer
    timeout = 5

    def log_message(self, format, *args):
        """Never log client-controlled paths, queries or request lines."""

    def _send(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self._send(404, dict(ok=False, error="Unknown route"))
        try:
            self.server.vision.health()
        except ServiceError as exc:
            return self._send(503, dict(ok=False, ready=False, error=str(exc)))
        self._send(200, dict(ok=True, ready=True, busy=self.server.busy.locked(),
                             device=self.server.device, model=MODEL))

    def _body(self):
        if self.path != "/locate":
            raise ServiceError(404, "Unknown route")
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0])
                or "Transfer-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"):
            raise ServiceError(400, "Expected JSON with Content-Length")
        size = int(lengths[0])
        if size > MAX_BODY:
            raise ServiceError(413, "Image request too large")
        try:
            raw = self.rfile.read(size)
        except TimeoutError:
            raise ServiceError(408, "Request timed out") from None
        if len(raw) != size:
            raise ServiceError(400, "Incomplete request")
        return raw

    def do_POST(self):
        try:
            result = self.server.locate(self._body())
        except ServiceError as exc:
            return self._send(exc.status, dict(ok=False, error=str(exc)))
        except Exception:
            logging.exception("Point inference failed")
            return self._send(500, dict(ok=False, error="Point inference failed"))
        self._send(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--port", default=36998, type=int)
    parser.add_argument("--vlm-port", default=36997, type=int)
    parser.add_argument("--memory-fraction", default=0.48, type=float)
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    if args.device < 0 or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.device):
        parser.error("ASCEND_RT_VISIBLE_DEVICES must expose exactly --device")
    if not args.ckpt.is_file() or not 0 < args.memory_fraction <= 1:
        parser.error("Provide a SAM3 checkpoint and memory fraction in (0, 1]")
    if not 1 <= args.port <= 65535 or not 1 <= args.vlm_port <= 65535 or args.port == args.vlm_port:
        parser.error("Specify distinct service and VLM ports in 1..65535")
    if args.trace_dir is not None:
        args.trace_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    vision = LocalVision(args.vlm_port)
    sam = InteractiveSAM(args.ckpt, args.memory_fraction)
    with PointServer(args.port, args.device, vision, sam, args.trace_dir) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
