"""Resolve the renderer before the simulator imports OpenGL or Vulkan."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

VERSIONS = ("auto", "native", "cpu", "t2", "t3", "t4")
AUTO_PORTS = frozenset({"libero", "libero_plus", "libero_pro", "robocasa", "metaworld", "robotwin"})
WORLD = "steward_bot"


def configure(group: str, requested: str, env: dict[str, str], repo: Path) -> str:
    """Set a child environment. Explicit versions fail closed, auto can recover on CPU."""
    card = env.get("NPU_DEVICE", os.getenv("NPU_DEVICE", ""))
    group = group.replace("-", "_")
    mode = requested
    env.pop("STEWARD_RENDER_FALLBACK", None)
    if mode == "auto":
        if group not in AUTO_PORTS and group != WORLD:
            if card:
                warnings.warn(f"{group}: no automatic T4 path, using native rendering", RuntimeWarning)
            mode = "native"
        elif card.isdecimal():
            mode = "t4"
            env["STEWARD_RENDER_FALLBACK"] = "cpu"
        else:
            warnings.warn(f"{group}: T4 needs NPU_DEVICE, using native rendering", RuntimeWarning)
            mode = "native"
    if mode in ("t2", "t3", "t4"):
        if not card.isdecimal():
            raise ValueError(f"{mode} requires NPU_DEVICE set to one physical card")
        env.update(NPU_DEVICE=card, ASCEND_RT_VISIBLE_DEVICES=card)
        src = str(repo / "steward/npu/src")
        env["STEWARD_NPU_SRC"] = src
        for key in ("PYTHONPATH", "LB_SIDE_PYTHONPATH"):
            previous = env.get(key, "")
            if key == "PYTHONPATH" or previous:
                env[key] = os.pathsep.join(dict.fromkeys([src, *filter(None, previous.split(os.pathsep))]))
        if mode == "t3" and group != "robotwin":
            env["STEWARD_TEX_LIT_DEVICE"] = "npu:0"
        if mode == "t4":
            env["STEWARD_NPU_PBR_BACKEND"] = "ascendc"
    if mode == "cpu" or env.get("STEWARD_RENDER_FALLBACK"):
        if group == "robotwin":
            override = env.get("STEWARD_LAVAPIPE_ICD") or os.getenv("STEWARD_LAVAPIPE_ICD")
            icd = Path(override) if override else next(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"), None)
            if not icd or "libvulkan_lvp" not in json.loads(icd.read_text()).get("ICD", {}).get("library_path", ""):
                raise ValueError("CPU RoboTwin requires the Mesa Lavapipe Vulkan driver")
            env.update(VK_ICD_FILENAMES=str(icd), VK_DRIVER_FILES=str(icd))
        elif group in AUTO_PORTS or group == WORLD:
            if not sys.platform.startswith("linux"):
                raise ValueError("CPU MuJoCo requires Linux with OSMesa")
            env.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LIBGL_ALWAYS_SOFTWARE="1")
        else:
            raise ValueError(f"No verified CPU renderer for {group}")
    name = {"cpu": "native", "t2": "npu_tex", "t3": "t3_pre93" if group == "robotwin" else "tex_lit"}.get(mode, mode)
    env.update(STEWARD_BENCH_RENDERER=name, STEWARD_RENDER_REQUESTED=requested)
    if group == WORLD:
        if mode == "t3":
            raise ValueError("World needs instance IDs. T3 supports RGB-D replay only")
        env["STEWARD_RENDER_BACKEND"] = "mujoco" if name == "native" else name
    return name
