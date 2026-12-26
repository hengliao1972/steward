"""Select the installed Linux LIBERO environment and the current v2 task manifest."""

import json
import os
from pathlib import Path

ST = Path(__file__).resolve().parents[3]
DB = Path(os.environ.get("STEWARD_BENCH_ROOT", Path.home()/".cache/steward/benchmarks/0f266fed3a39a7fa"))
RT = Path(os.environ.get("LIBERO_RUNTIME", Path.home()/".local/share/steward-runtime/daily"))
MANIFEST = DB/"config/benchmark-splits.v2.json"


def case(split, index):
    if split not in ("train", "validation") or index < 0:
        raise ValueError("Select a LIBERO v2 train or validation index")
    raw = MANIFEST.read_bytes()
    params = dict(json.loads(raw)["benchmarks"]["libero"][split][index], init="0")
    body = "libero-mounted-panda-floor" if params["suite"] == "libero_object" else "libero-mounted-panda"
    return dict(benchmark="libero", scenario="bench:libero", split=split, index=index, params=params,
                body=body, mode="agent", splitVersion="v2")


def port_env(out, body):
    paths = [DB/"sources/LIBERO-master", RT/"mirror", RT/"lb-other", ST/"benchmarks/robot_ports",
             RT/"extra", RT/"common", ST/"src"]
    return dict({k:os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if k in os.environ},
                PYTHONPATH=os.pathsep.join(map(str, paths)), STEWARD_BODY=body, STEWARD_PROFILE_PATH=str(ST/"embodiments/generated"/(body + ".yaml")),
                LIBERO_CONFIG_PATH=str(DB/"config/libero"), STEWARD_CAPTURE_DIR=str(out/"raw"),
                TORCH_DEVICE_BACKEND_AUTOLOAD="0", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="2",
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_DISABLE_JIT="1",
                STEWARD_BENCH_RENDERER="native", PYTHONDONTWRITEBYTECODE="1")
