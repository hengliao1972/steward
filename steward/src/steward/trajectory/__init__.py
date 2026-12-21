"""Opt-in benchmark recording and the shared trajectory dataset format."""

from pathlib import Path

LIBERO_FAMILY = ("libero", "libero-plus", "libero-pro")


def default_root() -> Path:
    """Use the checkout root from source and the current directory in an installed wheel."""
    here = Path(__file__).resolve()
    project = here.parents[3]
    if (project / "src/steward/cli.py").is_file() and project.name == "steward":
        return project.parent / "trajectory_dataset"
    return Path.cwd() / "trajectory_dataset"
