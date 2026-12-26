"""Native Windows runtimes for the pinned benchmark adapters.

The console and CLI share the same interpreter selection. Installation is an
explicit local operation, never triggered by listing scenes or by an HTTP call.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import venv


@dataclass(frozen=True)
class Runtime:
    """Imports needed before downloading assets, and packages for a private environment."""

    imports: tuple[str, ...]
    packages: tuple[str, ...]
    standalone: str | None = None


_LIBERO = Runtime(("robosuite", "torch", "bddl", "easydict", "yaml", "gym", "h5py", "matplotlib", "future"),
                  ("numpy==1.26.4", "mujoco==2.3.7", "robosuite==1.4.1", "bddl==1.0.1",
                   "torch==2.8.0", "easydict", "pyyaml", "pillow", "gym==0.25.2", "h5py",
                   "matplotlib", "cloudpickle", "future==1.0.0", "opencv-python==4.11.0.86"))
RUNTIMES = {
    "metaworld": Runtime(("metaworld", "gymnasium"), ("metaworld==3.1.2", "gymnasium==1.4.0", "pillow")),
    "libero": _LIBERO,
    "libero-pro": _LIBERO,
    "libero-plus": Runtime(_LIBERO.imports + ("skimage", "wand"), _LIBERO.packages + ("scikit-image", "Wand==0.7.4")),
    "aloha": Runtime(("dm_control", "gymnasium"),
                     ("dm-control==1.0.31", "mujoco==3.3.5", "numpy==1.26.4", "gymnasium==1.4.0", "pillow")),
    "calvin": Runtime(("pybullet", "hydra", "quaternion", "gym", "git"),
                      ("numpy==1.26.4", "pybullet==3.2.7", "gym==0.26.2", "hydra-core==1.3.2", "GitPython",
                       "numpy-quaternion", "opencv-python-headless==4.11.0.86", "pillow")),
    "vlabench": Runtime(("dm_control", "open3d", "cv2", "colorlog", "h5py", "rrt_algorithms", "sklearn", "openai"),
                        ("dm-control==1.0.31", "mujoco==3.3.5", "numpy==1.26.4", "pillow", "open3d==0.19.0",
                         "opencv-python-headless==4.11.0.86", "colorlog", "scikit-learn", "PyYAML", "h5py",
                         "openai", "rtree==1.2.0", "networkx", "plotly")),
    "robocasa": Runtime(("mujoco", "numba", "h5py", "trimesh", "shapely", "cv2", "pynput"),
                        ("numpy==2.2.5", "mujoco==3.3.1", "gymnasium==1.4.0", "numba==0.61.2", "pillow", "h5py", "PyYAML",
                         "opencv-python-headless==4.11.0.86", "imageio", "scipy", "termcolor", "trimesh",
                         "shapely", "tqdm", "lxml", "pynput")),
    "molmospaces": Runtime(
        ("molmo_spaces", "molmospaces_resources", "torch", "wandb", "nltk"),
        ("mujoco==3.5.0", "molmospaces-resources==0.0.2", "torch==2.8.0", "numpy==1.26.4",
         "opencv-python==4.11.0.86", "nltk==3.9.2", "wandb==0.31.3", "compress-json", "stringcase",
         "msgpack-numpy", "scikit-image", "scipy", "h5py", "networkx", "lxml", "matplotlib", "gymnasium",
         "imageio", "psutil", "pydantic", "nvidia-ml-py", "websockets", "pillow", "trimesh", "shapely",
         "lmdb", "scikit-learn", "xxhash", "zstandard", "future", "einops"),
        standalone="molmo_spaces==0.2.9",
    ),
    "maniskill3": Runtime(("sapien", "torch", "mani_skill", "pytorch_kinematics"),
                          ("sapien==3.0.3", "mani_skill==3.0.1", "numpy==1.26.4", "opencv-python==4.11.0.86",
                           "torch==2.8.0", "setuptools<81")),
}


def _environment(name):
    runtime = RUNTIMES[name]
    dependencies = (*runtime.packages, runtime.standalone) if runtime.standalone else runtime.packages
    key = hashlib.sha256(json.dumps(dependencies).encode()).hexdigest()[:12]
    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (home / "steward" / "windows" / f"{sys.implementation.cache_tag}-{key}").resolve()


def install(name):
    """Install one simulator separately from Steward. Only a completed environment is selectable."""
    if sys.platform != "win32" or name not in RUNTIMES:
        raise ValueError("select a native Windows benchmark: " + ", ".join(RUNTIMES))
    destination = _environment(name)
    python = destination / "Scripts/python.exe"
    ready = destination / ".ready"
    if ready.exists() and python.is_file():
        print(f"{name}: {python}")
        return
    venv.create(destination, with_pip=True)
    runtime = RUNTIMES[name]
    pip = [str(python), "-I", "-m", "pip", "install"]
    subprocess.run([*pip, *runtime.packages], check=True)
    if runtime.standalone:
        # The offline MolmoSpaces runner does not use its Linux-only Beaker scheduler.
        subprocess.run([*pip, "--no-deps", runtime.standalone], check=True)
    if name == "vlabench":
        from steward.windows_rrt import install_vlabench
        install_vlabench(destination)
    if name == "libero-plus":
        try:
            subprocess.run([str(python), "-I", "-c", "import wand.api"], check=True)
        except subprocess.CalledProcessError as exc:
            raise ValueError("install ImageMagick x64 with DLLs, set MAGICK_HOME and retry") from exc
    check = ("from importlib.util import find_spec; import sys; "
             "sys.exit(any(find_spec(module) is None for module in sys.argv[1:]))")
    subprocess.run([str(python), "-I", "-c", check, *runtime.imports], check=True)
    ready.touch()
    print(f"{name}: {python}")


def configure(name, spec):
    """Select a local interpreter and remove Linux-only display settings from a published spec."""
    home = _environment(name)
    python = home / "Scripts/python.exe"
    if python.is_file() and (home / ".ready").is_file():
        spec["python"] = str(python)
    elif any(find_spec(module) is None for module in RUNTIMES[name].imports):
        spec["install"] = f"steward benchmark install --benchmark {name}"
    env = spec["env"]
    for key in ("PYOPENGL_PLATFORM", "MUJOCO_GL", "EGL_PLATFORM", "LIBGL_ALWAYS_SOFTWARE"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", NUMBA_DISABLE_JIT="1")
    if name == "libero-plus" and os.environ.get("MAGICK_HOME"):
        env["MAGICK_HOME"] = os.environ["MAGICK_HOME"]
    if name.startswith("libero"):
        env["MUJOCO_GL"] = "glfw"
    spec["native"] = name


def command(name, argv):
    """Launch the pinned port via the local bootstrap with the selected interpreter."""
    return [*argv[:2], str(Path(__file__).with_name("windows_adapter.py")), name, *argv[2:]]


def depth_segmenter():
    """Use Ego's local calibrated depth clusters for ports that send RGB-D without masks."""
    import numpy as np
    from steward.ego.segmenter import Segmentation, Segmenter, SegmenterConfig

    class DepthOnly(Segmenter):
        def segment_frames(self, frames):
            return [Segmentation(np.zeros(rgb.shape[:2], dtype=np.uint8), {}) for rgb, _ in frames]

        def zoom_frames(self, frames, clusters=None):
            return [frame[0] for frame in frames]

    return DepthOnly(SegmenterConfig(geometric_fill=True, fill_supports_only=False), client=None)


def cameras(url, timeout):
    """Resolve the names advertised by the connected robot, never from the browser."""
    with urlopen(url + "/sensors", timeout=timeout) as response:
        sensors = json.load(response)
    rows = sensors.get("cameras") if isinstance(sensors, dict) else None
    if not isinstance(rows, list) or not rows or any(
            not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] for row in rows):
        raise ValueError("robot did not report usable cameras")
    return [row["id"] for row in rows]


def smoke(url, out, name, deadline, cancel=None):
    """Exercise the connected simulator, including every RGB-D camera and one real movement."""
    import numpy as np
    from steward.benchmark import _score

    def remaining():
        if cancel and cancel.is_set():
            raise RuntimeError("smoke test cancelled")
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("native smoke test timed out")
        return min(seconds, 30) if cancel else seconds

    def read(path, command=None):
        data = None if command is None else json.dumps(command).encode()
        request = Request(url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=remaining()) as response:
            return response.read()

    def joints():
        frame = json.loads(read("/sensors/kinematics"))
        if not isinstance(frame, dict) or not isinstance(frame.get("joint_encoders"), dict):
            raise ValueError("missing joint encoders")
        return frame["joint_encoders"]

    frames = {}
    for camera in cameras(url, remaining()):
        data = read("/sensors/rgbd?" + urlencode({"camera": camera}))
        with np.load(io.BytesIO(data), allow_pickle=False) as frame:
            if "rgb" not in frame or "depth" not in frame:
                raise ValueError(f"missing RGB-D frame from {camera}")
            rgb, depth = frame["rgb"], frame["depth"]
            if rgb.shape != (*depth.shape, 3) or depth.ndim != 2 or not depth.size:
                raise ValueError(f"invalid RGB-D dimensions for {camera}")
            frames[camera] = dict(rgb_std=float(rgb.std()), depth_valid=float((depth > 0).mean()))
    before = joints()
    initial = _score(out)
    if name != "robocasa":
        read("/clock/wait", {"seconds": 1.0, "timeoutS": remaining()})
        idle = _score(out)
    if name == "robodojo":
        joint = "L_joint1"
    elif name == "aloha":
        joint = "vx300s_right/waist"
    elif name == "molmospaces":
        joint = next((key for key in before if key.endswith("fr3_joint1")), None)
    else:
        joint = "lift"
    if joint not in before:
        raise ValueError(f"no smoke joint for {name}")
    target = float(before[joint]) + (.05 if joint == "lift" else .15)
    read("/command", {"lift": target} if joint == "lift" else {"joints": {joint: target}})
    read("/clock/wait", {"seconds": 1.5 if name == "robocasa" else 3.0, "timeoutS": remaining()})
    after = joints().get(joint)
    score = _score(out)
    checks = {
        "frames_ok": all(f["rgb_std"] > 1 and f["depth_valid"] > .1 for f in frames.values()),
        "arm_moved_ok": after is not None and float(after) - float(before[joint]) > .02,
        "eval_ok": bool(score.get("lang") or score.get("instruction")),
    }
    # RoboCasa charges idle time to the episode. Other ports must stay on the initial step.
    if name != "robocasa":
        checks["idle_wait_ok"] = initial.get("steps") == idle.get("steps") == 0
    report = dict(checks, frames=frames, joint=joint, positions=[before[joint], after])
    report["pass"] = all(checks.values())
    (out / "smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
