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
    "DUAL_ARM", "COMMON", "GUIDES", "PLANAR", "Rig", "base_pose", "number", "pose",
    "prepare", "request", "rigid", "rotation", "vector", "xyzq",
    "LateralAlignmentError", "ReachabilityError", "reachability_precheck",
    "orient_from_vectors",
    "VALID_MOTION_MODES", "MAX_ASYNC_TICKS",
    "estimate_motion_ticks", "_tcp_cmd_to_odom_matrix",
)
globals().update({name: getattr(_motion, name) for name in __all__})
