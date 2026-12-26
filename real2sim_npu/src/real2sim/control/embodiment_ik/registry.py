"""Auto-dispatching registry that instantiates the exact dedicated controller for any MuJoCo robot scene."""
from __future__ import annotations

import mujoco as mj

from .base import BaseEmbodimentController, EmbodimentFamily, detect_embodiment
from .dual_arm import DualArmTabletopController
from .franka_panda import FrankaPandaController
from .g1_humanoid import G1HumanoidController
from .mobile_base import MobileBaseController
from .six_dof_arm import SixDofArmController


def load_embodiment_controller(
    m: mj.MjModel,
    d: mj.MjData,
    *,
    keyframe: str | None = None,
) -> BaseEmbodimentController:
    """Detect robot embodiment from MJCF and return its dedicated IK & control class."""
    spec = detect_embodiment(m)
    if spec.family in (EmbodimentFamily.G1_DEX1, EmbodimentFamily.G1_DEX3):
        return G1HumanoidController(m, d, spec, keyframe=keyframe)
    if spec.family in (EmbodimentFamily.MOBILE_DUAL_ARM, EmbodimentFamily.MOBILE_SINGLE_ARM):
        return MobileBaseController(m, d, spec, keyframe=keyframe)
    if spec.family == EmbodimentFamily.FRANKA_PANDA:
        return FrankaPandaController(m, d, spec, keyframe=keyframe)
    if spec.family in (EmbodimentFamily.PIPER_6DOF, EmbodimentFamily.SO101_5DOF):
        return SixDofArmController(m, d, spec, keyframe=keyframe)
    if spec.family == EmbodimentFamily.DUAL_ARM_ALOHA:
        return DualArmTabletopController(m, d, spec, keyframe=keyframe)
    return SixDofArmController(m, d, spec, keyframe=keyframe)
