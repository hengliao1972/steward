"""Set up the pinned LIBERO releases inside an isolated Windows adapter process."""

import ctypes
from importlib.util import find_spec
from pathlib import Path
import sys
from types import ModuleType


def prepare(name: str, root: Path) -> None:
    """Use MuJoCo's own DLL and GLFW with the robosuite 1.4.1 Windows wheel."""
    import mujoco

    suite = find_spec("robosuite")
    if suite is None or not suite.origin:
        raise ImportError(f"install robosuite==1.4.1 with steward benchmark install --benchmark {name}")

    # robosuite loads its private rendering options before selecting a GL context.
    options = ModuleType("robosuite.macros_private")
    options.MUJOCO_GPU_RENDERING = False
    sys.modules[options.__name__] = options
    expected = Path(suite.origin).parent / "utils" / "mujoco.dll"
    installed = Path(mujoco.__file__).with_name("mujoco.dll")
    original = ctypes.WinDLL

    def load_library(path, *args, **kwargs):
        if isinstance(path, str) and Path(path) == expected:
            path = str(installed)
        return original(path, *args, **kwargs)

    # The wheel attempts to load a second, unbundled mujoco.dll next to binding_utils.py.
    ctypes.WinDLL = load_library
    try:
        from robosuite.models.base import MujocoXML
    finally:
        ctypes.WinDLL = original

    resolve = MujocoXML.resolve_asset_dependency

    def resolve_assets(model):
        resolve(model)
        # LIBERO arena styles locate textures with split("/") on the resolved XML path.
        for node in model.asset.findall("./*[@file]"):
            node.set("file", Path(node.get("file")).as_posix())

    MujocoXML.resolve_asset_dependency = resolve_assets
