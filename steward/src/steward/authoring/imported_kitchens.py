"""Registration of locally installed, fixed kitchen scene bundles."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from steward.scene.schema import exact, pose

SCENARIOS = {
    "robocasa365-open-cabinet": ("OpenCabinet", 257),
    "robocasa365-store-leftovers-in-bowl": ("StoreLeftoversInBowl", 1607),
    "robocasa365-load-dishwasher": ("LoadDishwasher", 1058),
    "robocasa365-prepare-coffee": ("PrepareCoffee", 1208),
}
PANDAOMRON = "robocasa-panda-omron"
_PACKAGE = Path(__file__).resolve().parents[1] / "assets" / "robocasa365"
_CHECKOUT = Path(__file__).resolve().parents[3] / "assets" / "robocasa365"


def kitchen_directory(name: str) -> Path:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown built-in kitchen {name!r}")
    return (_PACKAGE if _PACKAGE.is_dir() else _CHECKOUT) / name


def kitchen_scenario(name: str) -> dict:
    from steward.scene.imported_mjcf import read_bundle_file

    directory = kitchen_directory(name)
    manifest = json.loads((directory / "manifest.json").read_text())
    reference = json.loads(read_bundle_file(directory, "reference.json", manifest["files"]["reference.json"]))
    task, seed = SCENARIOS[name]
    if (reference["simulation"]["task"], reference["initial"]["seed"]) != (task, seed):
        raise ValueError(f"Installed kitchen does not match scenario {name!r}")
    scene = json.loads(read_bundle_file(directory, "scene.json", manifest["files"]["scene.json"]))
    robot = next(entity for entity in scene["entities"] if entity["id"] == "w:robot-1")
    x, y, _ = robot["pose"]["value"]["p"]
    return {
        "name": name,
        "scene": name,
        "sceneState": scene,
        "view": {"lookat": [x, y, 0.8], "distance": 4.6},
        "task": reference["initial"]["instruction"],
        "robots": ["w:robot-1"],
        "importedModel": name,
        "referenceTask": task,
        "referenceSeed": seed,
        "goal": task_goal(task, reference),
    }


def _mjcf_pose(element: ET.Element) -> dict:
    return pose(list(map(float, element.get("pos", "0 0 0").split())),
                list(map(float, element.get("quat", "1 0 0 0").split())))


def pandaomron_robot() -> dict:
    """Derive the Ego kinematic chain, with measured odometry as its root."""
    from steward.scene.imported_mjcf import read_bundle_file

    name = "robocasa365-open-cabinet"
    directory = kitchen_directory(name)
    files = json.loads((directory / "manifest.json").read_text())["files"]
    model = ET.fromstring(read_bundle_file(directory, "model.xml", files["model.xml"]))
    robot = next(entity for entity in kitchen_scenario(name)["sceneState"]["entities"] if entity["role"] == "robot")
    tree = robot["body"]
    base = "mobilebase0_base"
    tree["links"] = [link for link in tree["links"] if link["id"] != "robot0_base"]
    joints = [joint for joint in tree["joints"] if joint["child"] != base]
    for joint in joints:
        for field in ("q", "qd"):
            joint[field]["value"] = [joint[field]["value"]]
        if "limits" in joint:
            lower, upper = joint["limits"]["value"]
            joint["limits"]["value"] = {"lo": lower, "hi": upper}
    children = {joint["child"] for joint in joints}
    root = model.find(f".//body[@name='{base}']")
    for parent in root.iter("body"):
        for child in parent.findall("body"):
            name = child.attrib["name"]
            if name not in children:
                joints.append({"id": f"fixed/{name}", "parent": parent.attrib["name"], "child": name,
                               "type": exact("fixed").to_dict(), "origin": exact(_mjcf_pose(child)).to_dict(),
                               "q": exact([]).to_dict(), "qd": exact([]).to_dict()})
    tree["joints"] = joints
    links = {link["id"]: link for link in tree["links"]}
    for body in root.iter("body"):
        link = links[body.attrib["name"]]
        inertia = body.find("inertial")
        if inertia is not None:
            link["inertial"] = exact({"mass": float(inertia.attrib["mass"]),
                                      "diagonal": list(map(float, inertia.attrib["diaginertia"].split())),
                                      "pose": _mjcf_pose(inertia)}).to_dict()
        geometry = []
        for geom in body.findall("geom"):
            if geom.get("type") == "box" and geom.get("size"):
                geometry.append({"kind": "primitive", "shape": "box",
                                 "size": [2 * float(size) for size in geom.attrib["size"].split()],
                                 "pose": _mjcf_pose(geom)})
        if geometry:
            link["geometry"] = {"visual": geometry}
    gripper = next(link for link in tree["links"] if link["id"] == "gripper0_right_eef")
    gripper["affordances"] = [exact("grasp-point").to_dict()]
    return robot


def task_goal(task: str, reference: dict) -> dict | None:
    if task == "OpenCabinet":
        return cabinet_goal(reference)
    parameters = reference["simulation"].get("task_parameters", {})
    if not parameters and task != "LoadDishwasher":
        return None
    fixture_key = {"LoadDishwasher": "dishwasher", "StoreLeftoversInBowl": "fridge",
                   "PrepareCoffee": "coffee_machine"}[task]
    return {"kind": "imported-kitchen", "task": task, "parameters": parameters,
            "fixture": reference["fixtureRefs"][fixture_key]}


def cabinet_goal(reference: dict) -> dict:
    """Require both door hinges of the designated cabinet to reach 90% open."""
    fixture = reference["fixtureRefs"]["fxtr"]
    joints = reference["simulation"]["joints"]
    checks = []
    for side in ("left", "right"):
        name = f"{fixture}_{side}doorhinge"
        minimum, maximum = joints[name]["range"]
        if minimum < 0:
            threshold = maximum - 0.90 * (maximum - minimum)
            lower, upper = -1e9, threshold
        else:
            threshold = minimum + 0.90 * (maximum - minimum)
            lower, upper = threshold, 1e9
        checks.append({"kind": "joint", "entity": f"w:{fixture}_main",
                       "joint": name, "min": lower, "max": upper})
    return {"kind": "episode-checks", "protect": [], "milestones": [],
            "outcomes": [{"id": "cabinet-doors-open", "all": checks}], "settleS": 0.0}
