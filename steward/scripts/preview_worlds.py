"""Prepare a standalone initial Steward World and an observer camera for a preview."""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco

from steward.assets.world_files import read_world_scene
from steward.authoring.imported_kitchens import SCENARIOS, kitchen_directory, kitchen_scenario
from steward.authoring.service import (AuthoringService, BUILTIN_SCENARIOS, is_local_scenario,
                                       load_published_scenario, published_names, restore_builtin_visuals)
from steward.benchmark_download import installation, retired_world
from steward.glrender import free_camera
from steward.scene.imported_mjcf import ImportedMjcf
from steward.world import DEFAULT_WORLD_APPEARANCE
from steward.world.sim import HIDDEN_GROUP, WorldSim


def world_names() -> list[str]:
    """Return the 34 local World scenarios and four fixed RoboCasa365 kitchens."""
    return sorted(BUILTIN_SCENARIOS) + sorted(SCENARIOS)


# Distance, azimuth, elevation and target height for the fixed kitchen layouts.
# The default overhead view can land behind a wall or cupboard.
_KITCHEN_VIEWS = {
    "robocasa365-open-cabinet": (2.85, 146, -27, 1.0),
    "robocasa365-load-dishwasher": (3.0, 148, -34, 0.84),
    "robocasa365-prepare-coffee": (2.65, 113, -20, 0.94),
    "robocasa365-store-leftovers-in-bowl": (3.3, 93, -53, 0.76),
}


def _overview(scenario: dict, aspect: float) -> dict:
    name = scenario["name"]
    if name.startswith("test-lab-rack-"):
        aim, distance, azimuth, elevation = [-0.45, -0.60, 0.98], 4.05, 60, -20
    elif name.startswith("puzzle-"):
        aim, distance, azimuth, elevation = [-0.48, -0.85, 0.78], 3.05, 95, -47
    elif name in {"test-size-select", "test-handle-heading", "test-buffer-swap", "test-protected-glass"}:
        aim, distance, azimuth, elevation = [0.18, 0, 0.73], 2.6, 111, -38
    elif name == "test-drawer-retrieval":
        aim, distance, azimuth, elevation = [0.18, 0.40, 0.65], 3.1, 90, -38
    elif name in {"test-occluded-search", "test-table-cleanup"}:
        aim, distance, azimuth, elevation = [-0.52, -0.58, 0.64], 4.75, 84, -47
    elif name.startswith("phase0-"):
        aim, distance, azimuth, elevation = [0, 0.25, 0.8], 5.8, 90, -39
    elif name in {"test-obstacle-detour", "test-inspection-route"}:
        aim, distance, azimuth, elevation = [0, 0, 0.55], 8.45, 90, -58
    else:
        aim, distance, azimuth, elevation = [-0.25, -0.15, 0.55], 7, 90, -50
    view = {"lookat": aim, "distance": distance, "azimuth": azimuth, "elevation": elevation}
    view.update(scenario.get("view") or {})
    if name in _KITCHEN_VIEWS:
        distance, azimuth, elevation, z = _KITCHEN_VIEWS[name]
        view.update(lookat=[*view["lookat"][:2], z], distance=distance, azimuth=azimuth, elevation=elevation)
    elif name == "merom-house":
        view.update(distance=14.8, azimuth=0, elevation=-90)
    elif name == "screw-board":
        view.update(lookat=[0, -0.98, 0.74], distance=2.85, azimuth=130, elevation=-49)
    elif name == "toy-assembly":
        view.update(lookat=[0, -0.75, 0.6], distance=4.4, azimuth=90, elevation=-49)
    elif name in {"cobot-table", "cobot-kitchen"}:
        view.update(distance=2.22)
    elif name == "cobot-errand":
        view.update(distance=4.1)
    elif name == "open-cookware-stow":
        view.update(lookat=[0.18, 0.32, 0.78], distance=4.55, azimuth=47, elevation=-52)
    elif name.startswith("open-"):
        view.update(lookat=[0.6, -0.4, 0.79], distance=1.55, azimuth=108, elevation=-51)
    view["distance"] *= max(1.0, 1.5 / aspect)
    return view


def build_world(name: str, root: str | Path, *, width: int = 960, height: int = 640,
                appearance: str = DEFAULT_WORLD_APPEARANCE, seed: int = 17) -> tuple[
                    mujoco.MjModel, mujoco.MjData, mujoco.MjvCamera, dict]:
    """Create an isolated observer model, its initial state, camera and scene JSON without running physics."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid scenario name")
    record = Path(root) / "scenarios" / f"{name}.json"
    mount = installation()
    on_mount = mount and Path(root).resolve().is_relative_to(mount.resolve())
    if retired_world(name) and (on_mount or not is_local_scenario(name, record)):
        raise ValueError(f"No installed scenario named {name!r}")
    if name in SCENARIOS:
        scenario = kitchen_scenario(name)
    elif on_mount and not record.is_file():
        raise ValueError(f"No installed scenario named {name!r}")
    elif not on_mount and name in published_names() and not is_local_scenario(name, record):
        scenario = load_published_scenario(name)
    elif record.is_file():
        scenario = json.loads(record.read_bytes())
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", scenario["scene"]):
            raise ValueError("Invalid scene name")
        scene_path = Path(root) / "scenes" / (scenario["scene"] + ".json")
        scenario["sceneState"] = read_world_scene(scene_path)
        if not on_mount:
            restore_builtin_visuals(name, scenario["sceneState"])
    else:
        if name not in BUILTIN_SCENARIOS:
            raise ValueError(f"No installed scenario named {name!r}")
        service = AuthoringService(root)
        service.ensure_scenario(name)
        scenario = service.load_scenario(name)
    imported = None
    overview = None
    if "importedModel" in scenario:
        imported = ImportedMjcf.load(kitchen_directory(scenario["importedModel"]))
        x, y, z = scenario["view"]["lookat"]
        overview = {"name": "overview", "pos": [x, y - 2.8, z + 3.6], "target": [x, y, z], "fovy": 55}
    scene = scenario["sceneState"]
    sim = WorldSim(scene, freeze_idle=True, seed=seed, appearance=appearance, imported_model=imported,
                   overview_camera=overview)
    spec = _overview(scenario, width / height)
    model = sim.model
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    model.geom_group[sim.cutaway_walls(spec)] = HIDDEN_GROUP
    return model, sim.data, free_camera(spec), scene
