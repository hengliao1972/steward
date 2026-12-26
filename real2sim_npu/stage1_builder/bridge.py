"""Run the unmodified 7430 application on a private loopback URL for one DSH invocation."""
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time

HERE = Path(__file__).resolve().parent


def load_backend(workspace, out):
    sam = int(os.getenv("SAM3_PORT", "18461"))
    foundation = int(os.getenv("FOUNDATION_PORT", "7450"))
    os.environ.update(R2S_WORKSPACE=str(workspace), AR2S_OUT_ROOT=str(out),
                      AR2S_SAM3_URL=f"http://127.0.0.1:{sam}",
                      SAM3_URL=f"http://127.0.0.1:{sam}",
                      REAL2SCENE_FOUNDATION_URL=f"http://127.0.0.1:{foundation}")
    steward_src = HERE.parents[1] / "steward/src"
    if not steward_src.is_dir():
        steward_src = HERE.parents[1] / "src"
    sys.path[:0] = [str(HERE / "backend"), str(HERE), str(HERE.parent), str(steward_src)]
    import cv2
    cv2.setNumThreads(1)
    import real2scene_22tools_server as api
    # The archived server lists public fallbacks. Never fall through to them.
    api.SAM3_URLS = [os.environ["SAM3_URL"]]
    api.SAM3D_URLS = []
    if api.build_mjcf is None:
        raise RuntimeError("Missing steward.scene.mjcf.build_mjcf in this checkout")
    return api


@contextmanager
def serve(api):
    from fastapi import FastAPI
    import uvicorn
    protected = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    prefix = "/" + secrets.token_hex(24)
    protected.mount(prefix, api.app)
    server = uvicorn.Server(uvicorn.Config(protected, log_level="error", access_log=False))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local Real2Sim backend did not start")
                time.sleep(0.05)
            yield "http://127.0.0.1:%d%s" % (sock.getsockname()[1], prefix)
        finally:
            server.should_exit = True
            thread.join(timeout=5)
