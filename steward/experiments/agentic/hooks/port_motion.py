"""Bridge compatibility imports for the shared Lite motion implementation."""
import os
from pathlib import Path
import sys

# Standalone hook imports may have only this directory on sys.path.
_source = Path(os.environ.get("STEWARD_SOURCE", Path(__file__).resolve().parents[3])) / "src"
if (_source / "steward/ego/lite_port_motion.py").is_file():
    sys.path.insert(0, str(_source))
    try:
        from steward.ego import lite_port_motion as _motion
    finally:
        sys.path.pop(0)
else:
    from steward.ego import lite_port_motion as _motion

__all__ = (
    "COMMON", "GUIDES", "PLANAR", "Rig", "base_pose", "number", "pose",
    "prepare", "request", "rigid", "rotation", "vector", "xyzq",
)
globals().update({name: getattr(_motion, name) for name in __all__})
