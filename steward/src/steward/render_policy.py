"""Resolve the renderer before the simulator imports OpenGL or Vulkan."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

VERSIONS = ("auto", "native", "cpu", "t2", "t3", "t4", "t5")
MUJOCO_PORTS = frozenset({
    "aloha", "libero", "libero_plus", "libero_pro", "metaworld", "molmospaces", "robocasa", "vlabench",
})
AUTO_PORTS = MUJOCO_PORTS | {"robotwin"}
WORLD = "steward_bot"


# Shared by direct ports, benchmark and RSI. Hardware paths belong to the caller.
MUJOCO_DEFAULTS = {
    "STEWARD_MUJOCO_SHADING": "gouraud",
    "STEWARD_MUJOCO_COVERAGE": "gl8",
    "STEWARD_T4_RGB_SSAA": "1",
    "STEWARD_NPU_PBR_CHECK_STATUS": "1",
}
ROBOTWIN_DEFAULTS = {"RT_CPU_SHADER": "default", "RT_CPU_SHADOWS": "0", "SAPIEN3_NPU_SHADOWS": "0"}
# Only single-sample RGB is filtered. Depth, IDs and multisample color keep their original grids.
T5_EDGE_CAMERAS = {
    "libero": "agentview",
    "libero_plus": "agentview",
    "aloha": "top",
    "metaworld": "corner",
    "vlabench": "left",
}
T5_SETTINGS = {
    "robocasa": {"RC_T4_RGB": "msaa4", "RC_T4_DEPTH_SAMPLE": "mesa4"},
    "molmospaces": {"MS_T4_RGB": "adaptive"},
    "vlabench": {},
}


def _camera_defaults(group, mode, env):
    env.pop("STEWARD_T5_EDGE_CAMERA", None)
    if mode == "t5" and group in T5_EDGE_CAMERAS:
        env["STEWARD_T5_EDGE_CAMERA"] = T5_EDGE_CAMERAS[group]
    if group == "robotwin":
        env.update(ROBOTWIN_DEFAULTS)
    if group not in MUJOCO_PORTS or mode not in ("t4", "t5"):
        return
    defaults = MUJOCO_DEFAULTS
    shading = "STEWARD_MUJOCO_SHADING"
    if env.get(shading, os.getenv(shading, defaults[shading])).strip().lower() == "ggx":
        defaults = dict(defaults, STEWARD_MUJOCO_COVERAGE="legacy")
    for key, default in defaults.items():
        env.setdefault(key, os.getenv(key, default))
    for settings in T5_SETTINGS.values():
        for key in settings:
            env.pop(key, None)
    if mode == "t5" and group in T5_SETTINGS:
        env.setdefault("STEWARD_RENDER_SIDECAR", "0")
        env.update(T5_SETTINGS[group])


def configure(group: str, requested: str, env: dict[str, str], repo: Path) -> str:
    """Set a child environment. Explicit versions fail closed, auto can recover on CPU."""
    card = env.get("NPU_DEVICE", os.getenv("NPU_DEVICE", ""))
    group = group.replace("-", "_")
    mode = requested
    env.pop("STEWARD_RENDER_FALLBACK", None)
    if mode == "auto":
        if group not in AUTO_PORTS and group != WORLD:
            if card:
                warnings.warn(f"{group}: no automatic NPU path, using native rendering", RuntimeWarning)
            mode = "native"
        elif card.isdecimal():
            mode = "t5" if group in MUJOCO_PORTS else "t4"
            env["STEWARD_RENDER_FALLBACK"] = "cpu"
        else:
            warnings.warn(f"{group}: NPU rendering needs NPU_DEVICE, using native rendering", RuntimeWarning)
            mode = "native"
    if mode == "t5" and group not in MUJOCO_PORTS:
        raise ValueError(f"No T5 renderer for {group}")
    if mode in ("t2", "t3", "t4", "t5"):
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
        if mode in ("t4", "t5"):
            env["STEWARD_NPU_PBR_BACKEND"] = "ascendc"
    _camera_defaults(group, mode, env)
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
    name = {"t5": "t4", "cpu": "native", "t2": "npu_tex", "t3": "t3_pre93" if group == "robotwin" else "tex_lit"}.get(mode, mode)
    env.update(STEWARD_RENDER_PIPELINE=mode, STEWARD_BENCH_RENDERER=name, STEWARD_RENDER_REQUESTED=requested)
    if group == WORLD:
        if mode == "t3":
            raise ValueError("World needs instance IDs. T3 supports RGB-D replay only")
        env["STEWARD_RENDER_BACKEND"] = "mujoco" if name == "native" else name
    return name


def check_render_report(group: str, pipeline: str, report: dict) -> None:
    """Require every recorded capture to match the selected benchmark pipeline."""
    group = group.replace("-", "_")
    if pipeline not in ("t4", "t5") or group not in AUTO_PORTS:
        raise ValueError(f"No T4/T5 comparison for {group} with {pipeline}")
    if report.get("renderer_pipeline", pipeline) != pipeline or report.get("renderer_verified") is False:
        raise ValueError(f"Non-comparable {pipeline} report for {group}")
    actual = report.get("renderer")
    if group == "robotwin":
        if pipeline != "t4":
            raise ValueError("No T5 renderer for robotwin")
        runtime = actual.get("runtime") if isinstance(actual, dict) else None
        if (not isinstance(runtime, dict) or actual.get("renderer") != "t4" or runtime.get("fallback")
                or type(runtime.get("ascendc_captures")) is not int
                or actual.get("fallback") or runtime.get("using_ascendc") is not True or runtime.get("shadows_active") is not False
                or runtime.get("other_captures") or runtime["ascendc_captures"] < 1):
            raise ValueError("RoboTwin requires continuous T4 Ascend C captures with shadows off")
        return
    runtime = report.get("renderer_runtime")
    if (not isinstance(runtime, dict) or actual != "t4" or runtime.get("mode") != "t4"
            or runtime.get("pipeline") != pipeline or runtime.get("fallback")):
        raise ValueError(f"Missing MuJoCo {pipeline} pipeline evidence")
    profiles = runtime.get("camera_profiles")
    if (not isinstance(profiles, list) or not profiles
            or runtime.get("rgb_ssaa", 1) != int(MUJOCO_DEFAULTS["STEWARD_T4_RGB_SSAA"])):
        raise ValueError(f"Missing or incompatible {pipeline} camera profiles")
    total = 0
    for profile in profiles:
        _check_profile(group, pipeline, profile)
        if pipeline == "t5" and group in ("libero", "libero_pro") and "suite" in report:
            suite = report["suite"]
            objects = suite == "libero_object" or str(suite).startswith("libero_object_")
            if profile["rgb_samples"] != (2 if objects and profile["camera"] == "agentview" else 1):
                raise ValueError(f"Unexpected T5 sampling for {suite}")
        if "camera_size" in report and report["camera_size"] != [profile["width"], profile["height"]]:
            raise ValueError(f"Camera resolution differs from {group} report")
        total += profile["captures"]
    if type(runtime.get("captures")) is not int or total != runtime.get("captures"):
        raise ValueError(f"Incomplete {pipeline} capture evidence")


def _check_profile(group, pipeline, profile):
    if (not isinstance(profile, dict) or type(profile.get("captures")) is not int or profile["captures"] < 1
            or not profile.get("camera") or any(type(profile.get(k)) is not int or profile[k] < 1
                                                for k in ("width", "height", "rgb_samples"))
            or profile.get("operator") != "SapienBatchPbrShade" or profile.get("status_checked") is not True
            or profile.get("shading") != MUJOCO_DEFAULTS["STEWARD_MUJOCO_SHADING"]
            or profile.get("coverage") != MUJOCO_DEFAULTS["STEWARD_MUJOCO_COVERAGE"]):
        raise ValueError(f"Unverified {pipeline} Ascend C camera settings for {group}")
    room = pipeline == "t5" and group == "molmospaces"
    casa = pipeline == "t5" and group == "robocasa"
    samples = (3, 4) if room else (4,) if casa else (1,)
    if pipeline == "t5" and group in ("libero", "libero_pro", "vlabench"):
        camera = profile["camera"]
        allowed = (1, 3, 4) if group == "vlabench" and camera == "forward" else (1,)
        if group != "vlabench" and camera == "agentview":
            allowed = (1, 2)
        if profile.get("camera_samples") not in allowed:
            raise ValueError(f"Invalid {group} camera policy for {camera}")
        samples = (profile["camera_samples"],)
    edge_aa = pipeline == "t5" and T5_EDGE_CAMERAS.get(group) == profile["camera"] and profile.get("rgb_samples") == 1
    if (profile.get("edge_aa") is not edge_aa or profile.get("rgb_samples") not in samples or profile.get("adaptive_room") is not room
            or profile.get("msaa4") is not (not room and profile["rgb_samples"] > 1)
            or "rgb_depth_sample" not in profile
            or profile["rgb_depth_sample"] != ([.375, .875] if casa else None)):
        raise ValueError(f"Unexpected {pipeline} sampling for {group} camera {profile.get('camera')}")
