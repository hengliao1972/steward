"""RSI version selection for benchmark bodies and RoboCasa camera settings."""

from pathlib import Path

from steward.rsi_v9 import ROBOTWIN

ROBOCASA = "robocasa-panda-omron"
POLICY = Path(__file__).with_name("policy.txt")
SEGMENTATION = Path(__file__).with_name("sam.toml")
DEFAULT_VERSION = "v11"
MODEL = "deepseek-flash"
EFFORT = "low"


def builtin_version(embodiment, settings):
    """Return the built-in policy version, leaving other overrides to the profile."""
    version = settings.get("RSI_VERSION", settings.get("DORO_VERSION")) or DEFAULT_VERSION
    if embodiment in (ROBOTWIN, ROBOCASA) and version == "v11":
        return version
    if embodiment == ROBOTWIN and version == "v9":
        return version
    return None


def selected(embodiment, settings):
    """Select only the PandaOmron camera and contact configuration."""
    return embodiment == ROBOCASA and builtin_version(embodiment, settings) == "v11"


def configure(runtime):
    """Express detections in the TCP command frame and calibrate the fixed contact views."""
    from steward.rsi_v11.contact import VIEWS, pivot_mount
    from steward.embodiments import generated_profile

    cameras = generated_profile(ROBOCASA)["cameras"]
    runtime.measure_in_base = True
    runtime.camera_mounts.update({c["id"]: pivot_mount(c, 0.) for c in cameras if c["id"] in VIEWS})
    runtime.executor.config.grasp_wait_s = .65
    runtime.config.block_settle_s = 2.5
