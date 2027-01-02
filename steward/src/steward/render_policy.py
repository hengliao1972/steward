"""Resolve the renderer before the simulator imports OpenGL or Vulkan."""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

VERSIONS = ("auto", "native", "cpu", "t2", "t3", "t4", "t5", "t6")
MUJOCO_PORTS = frozenset({
    "aloha", "libero", "libero_plus", "libero_pro", "metaworld", "molmospaces", "robocasa", "vlabench",
})
AUTO_PORTS = MUJOCO_PORTS | {"robotwin"}
SAPIEN3_PORTS = frozenset({"robotwin", "maniskill3"})
SAPIEN2_PORTS = frozenset({"maniskill2", "simplerenv"})
T6_PORTS = MUJOCO_PORTS | SAPIEN3_PORTS | SAPIEN2_PORTS
CAMERA_PIPELINES = frozenset({"t5", "t6"})
WORLD = "steward_bot"


# Shared by direct ports, benchmark and RSI. Hardware paths belong to the caller.
MUJOCO_DEFAULTS = {
    "STEWARD_MUJOCO_SHADING": "gouraud",
    "STEWARD_MUJOCO_COVERAGE": "gl8",
    "STEWARD_T4_RGB_SSAA": "1",
    "STEWARD_NPU_PBR_CHECK_STATUS": "1",
}
ROBOTWIN_DEFAULTS = {"RT_CPU_SHADER": "default", "RT_CPU_SHADOWS": "0", "SAPIEN3_NPU_SHADOWS": "0"}
MUJOCO_CAMERA_SETTINGS = {
    "robocasa": {"RC_T4_RGB": "msaa4", "RC_T4_DEPTH_SAMPLE": "mesa4"},
    "molmospaces": {"MS_T4_RGB": "adaptive"},
    "vlabench": {},
}


def _camera_defaults(group, mode, env):
    if group == "robotwin":
        env.update(ROBOTWIN_DEFAULTS)
    if group not in MUJOCO_PORTS or mode not in ("t4", "t5", "t6"):
        return
    defaults = MUJOCO_DEFAULTS
    shading = "STEWARD_MUJOCO_SHADING"
    if env.get(shading, os.getenv(shading, defaults[shading])).strip().lower() == "ggx":
        defaults = dict(defaults, STEWARD_MUJOCO_COVERAGE="legacy")
    for key, default in defaults.items():
        env.setdefault(key, os.getenv(key, default))
    for settings in MUJOCO_CAMERA_SETTINGS.values():
        for key in settings:
            env.pop(key, None)
    if mode in CAMERA_PIPELINES and group in MUJOCO_CAMERA_SETTINGS:
        env.setdefault("STEWARD_RENDER_SIDECAR", "0")
        env.update(MUJOCO_CAMERA_SETTINGS[group])


def _t6_defaults(group, env):
    """Select a simulator implementation independently of legacy CLI names."""
    if group not in T6_PORTS:
        raise ValueError(f"No T6 renderer for {group}")
    for key in ("SAPIEN3_NPU_MATERIALS", "SAPIEN3_NPU_RASTER", "SAPIEN_NPU_NORMAL_FRAMES",
                "SX_NPU_FUSED", "SX_PIPELINE", "SX_FAST_RGBD", "SX_NPU_S2_NORMALS", "MS3_NPU_SENSORS"):
        env.pop(key, None)
    if group in SAPIEN3_PORTS:
        env.update(SAPIEN3_NPU_MATERIALS="1", SAPIEN_NPU_NORMAL_FRAMES="1",
                   SAPIEN3_NPU_RASTER="1", SAPIEN3_NPU_SHADOWS="0")
        if group == "maniskill3":
            env["MS3_NPU_SENSORS"] = "1"
        vendor = "STEWARD_SAPIEN3_VENDOR"
    elif group in SAPIEN2_PORTS:
        env["SAPIEN_NPU_NORMAL_FRAMES"] = "1"
        if group == "simplerenv":
            env.update(SX_NPU_FUSED="1", SX_PIPELINE="1", SX_FAST_RGBD="1", SX_NPU_S2_NORMALS="1")
        vendor = "STEWARD_SAPIEN2_VENDOR" if group == "simplerenv" else "STEWARD_NPU_TEX_VENDOR"
    else:
        vendor = "STEWARD_NPU_TEX_VENDOR"
    path = env.get(vendor) or os.getenv(vendor)
    if path:
        env["STEWARD_NPU_TEX_VENDOR"] = path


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
    if mode == "t6":
        _t6_defaults(group, env)
    if mode == "t5" and group not in MUJOCO_PORTS:
        raise ValueError(f"No T5 renderer for {group}")
    if mode in ("t2", "t3", "t4", "t5", "t6"):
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
        if mode in ("t4", "t5", "t6"):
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
    name = {"t6": "tex_lit" if group in SAPIEN2_PORTS else "t4", "t5": "t4", "cpu": "native", "t2": "npu_tex", "t3": "t3_pre93" if group == "robotwin" else "tex_lit"}.get(mode, mode)
    env.update(STEWARD_RENDER_PIPELINE=mode, STEWARD_BENCH_RENDERER=name, STEWARD_RENDER_REQUESTED=requested)
    if group == WORLD:
        if mode == "t3":
            raise ValueError("World needs instance IDs. T3 supports RGB-D replay only")
        env["STEWARD_RENDER_BACKEND"] = "mujoco" if name == "native" else name
    return name


def check_render_report(group: str, pipeline: str, report: dict) -> None:
    """Require every recorded capture to match the selected benchmark pipeline."""
    group = group.replace("-", "_")
    if pipeline not in ("t4", "t5", "t6") or group not in (T6_PORTS if pipeline == "t6" else AUTO_PORTS):
        raise ValueError(f"No comparison for {group} with {pipeline}")
    if report.get("renderer_pipeline", pipeline) != pipeline or report.get("renderer_verified") is False:
        raise ValueError(f"Non-comparable {pipeline} report for {group}")
    actual = report.get("renderer")
    if group in SAPIEN2_PORTS:
        runtime = report.get("renderer_runtime")
        fused = group == "simplerenv"
        if (actual != "tex_lit" or not isinstance(runtime, dict) or runtime.get("pipeline") != pipeline
                or runtime.get("fallback") or type(runtime.get("captures")) is not int or runtime["captures"] < 1
                or runtime.get("pipelined") is not fused or not isinstance(runtime.get("workers"), list)
                or not runtime["workers"]):
            raise ValueError(f"Missing {group} SAPIEN 2 captures")
        for worker in runtime["workers"]:
            if (not isinstance(worker, dict) or worker.get("benchmark") != group or worker.get("fallback")
                    or worker.get("ready") is not True or worker.get("using_ascendc") is not fused
                    or worker.get("mode") != actual or worker.get("device") != "npu:0" or not worker.get("cameras")):
                raise ValueError(f"Unverified {group} SAPIEN 2 camera worker")
        return
    if group in SAPIEN3_PORTS:
        if pipeline not in ("t4", "t6"):
            raise ValueError("No T5 renderer for robotwin")
        if group == "maniskill3":
            actual = dict(renderer=actual, runtime=report.get("renderer_runtime"))
        runtime = actual.get("runtime") if isinstance(actual, dict) else None
        if pipeline == "t6" and (not isinstance(runtime, dict) or runtime.get("pipeline") != pipeline
                                 or any(runtime.get(k) is not True for k in ("layered", "normal_frames", "raster"))
                                 or (group == "maniskill3" and not runtime.get("sensor_cameras"))):
            raise ValueError(f"Missing {group} T6 material or sensor evidence")
        if (not isinstance(runtime, dict) or actual.get("renderer") != "t4" or runtime.get("fallback")
                or type(runtime.get("ascendc_captures")) is not int
                or actual.get("fallback") or runtime.get("using_ascendc") is not True or runtime.get("shadows_active") is not False
                or runtime.get("other_captures") or runtime["ascendc_captures"] < 1):
            raise ValueError(f"{group} requires continuous {pipeline} Ascend C captures with shadows off")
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
        if pipeline in CAMERA_PIPELINES and group in ("libero", "libero_pro") and "suite" in report:
            suite = report["suite"]
            objects = suite == "libero_object" or str(suite).startswith("libero_object_")
            if profile["rgb_samples"] != (2 if objects and profile["camera"] == "agentview" else 1):
                raise ValueError(f"Unexpected {pipeline} sampling for {suite}")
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
    room = pipeline in CAMERA_PIPELINES and group == "molmospaces"
    casa = pipeline in CAMERA_PIPELINES and group == "robocasa"
    samples = (3, 4) if room else (4,) if casa else (1,)
    if pipeline in CAMERA_PIPELINES and group in ("libero", "libero_pro", "vlabench"):
        camera = profile["camera"]
        allowed = (1, 3, 4) if group == "vlabench" and camera == "forward" else (1,)
        if group != "vlabench" and camera == "agentview":
            allowed = (1, 2)
        if profile.get("camera_samples") not in allowed:
            raise ValueError(f"Invalid {group} camera policy for {camera}")
        samples = (profile["camera_samples"],)
    if (profile.get("rgb_samples") not in samples or profile.get("adaptive_room") is not room
            or profile.get("msaa4") is not (not room and profile["rgb_samples"] > 1)
            or "rgb_depth_sample" not in profile
            or profile["rgb_depth_sample"] != ([.375, .875] if casa else None)):
        raise ValueError(f"Unexpected {pipeline} sampling for {group} camera {profile.get('camera')}")
