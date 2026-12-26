"""Configure headless Linux OSMesa rendering before the first MuJoCo import in tests."""
from __future__ import annotations

import ctypes
import os
import sys


def prepare_headless_gl() -> None:
    if sys.platform == "linux":
        for cand in (
            "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
            "/usr/lib/aarch64-linux-gnu/libstdc++.so.6",
        ):
            if os.path.isfile(cand):
                try:
                    ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break
        os.environ.setdefault("MUJOCO_GL", "osmesa")


prepare_headless_gl()
