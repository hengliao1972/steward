"""Bodies generated from a benchmark robot's own model files (``steward/embodiments/generated/*.yaml``).

A generated profile is written by ``steward/tools/embodiment_from_model.py`` from the model a benchmark
simulates (with the path and sha256 of every file it read) and is never edited by hand. The file is JSON,
which is also YAML, so Steward reads it without a YAML dependency.

:func:`generated_body` builds the scene entity the Ego Runtime plans with: the kitchen robot's planar
structure (planar root, lift, reach, wrist, head) carrying the robot's own geometry -- its base collision
box posed about the point the base turns about, the arm's mount ahead of and beside that point, lift and
reach limits spanning the arm's tabulated workspace and the jaws opening as wide as the real gripper's.
A profile with ``links`` and ``cameras`` also carries the robot's own bodies (moving on its real joints, for the
self-mask) and its own cameras; without them the head link (cameras) is the kitchen robot's.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

_PACKAGED = Path(__file__).resolve().parents[1] / "profiles" / "generated"
GENERATED_DIR = _PACKAGED if _PACKAGED.is_dir() else Path(__file__).resolve().parents[3] / "embodiments" / "generated"


def load_profile(path: Path) -> dict:
    """A generated profile, checked for the fields the body and its arm are built from."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in ("id", "display", "generated", "base", "arms", "gripper") if k not in profile]
    if missing:
        raise ValueError(f"generated profile {path} lacks {', '.join(missing)}")
    base = profile["base"]
    for key in ("footprint", "centre", "pivot", "height", "groundClearance"):
        if key not in base:
            raise ValueError(f"generated profile {path}: base lacks {key}")
    if not profile["generated"].get("sources"):
        raise ValueError(f"generated profile {path} records no source files")
    travel = profile["arms"][0].get("travel")
    for where, box in [("base.standing", b) for b in base.get("standing") or []] + (
            [("arms[0].travel", travel)] if travel else []):
        lo, hi = box.get("min"), box.get("max")
        if not (isinstance(lo, list) and isinstance(hi, list) and len(lo) == len(hi) == 3
                and all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lo, hi))):
            raise ValueError(f"generated profile {path}: {where} box {box!r} is not a min/max pair of 3-vectors")
    if travel and not all(math.isfinite(float(travel.get(k, math.nan))) for k in ("lift", "reach")):
        raise ValueError(f"generated profile {path}: arms[0].travel lacks a finite lift and reach")
    return profile


def generated_profiles(directory: Path = GENERATED_DIR) -> dict[str, dict]:
    """Every generated profile in ``directory``, by id."""
    out = {}
    for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else []:
        profile = load_profile(path)
        if profile["id"] != path.stem:
            raise ValueError(f"generated profile {path} has id {profile['id']!r}; the file must be named after it")
        out[profile["id"]] = profile
    return out


def _arm_extent(profile: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(lift, reach)`` intervals the arm's tabulated workspace spans (``Piper`` arms: their own model's)."""
    arm = profile["arms"][0]
    if arm.get("model") == "grid":
        from steward.ego.grid_arm import GridArm

        g = GridArm(profile).geometry
        return (g.lift_min, g.lift_max), (g.reach_min, g.reach_max)
    raise ValueError(f"generated arm model {arm.get('model')!r} has no planar body")


def generated_body(profile: dict) -> dict:
    """The scene entity (a dict) of the generated body ``profile``.

    A profile whose arm is a Piper pair (``arms[0].model == "piper"``) is the AgileX USD body with the profile's
    base box: its arms, torso and cameras are that model's own."""
    if profile["arms"][0].get("model") == "piper":
        return _piper_body(profile)
    from steward.assets.generators import steward_bot

    entity = steward_bot().to_dict()
    entity["category"] = {**entity["category"], "value": profile["id"]}
    entity["asset"] = {"id": profile["id"]}
    links = {link["id"]: link for link in entity["body"]["links"]}
    joints = {j["id"]: j for j in entity["body"]["joints"]}

    base = profile["base"]
    (length, width), (cx, cy), (px, py) = base["footprint"], base["centre"], base["pivot"]
    height, clearance = float(base["height"]), float(base["groundClearance"])
    box = copy.deepcopy(links["base"]["geometry"]["collision"][0])
    box["size"] = [float(length), float(width), height]
    box["pose"] = {**box["pose"], "p": [cx - px, cy - py, clearance + height / 2]}
    links["base"]["geometry"]["collision"] = [box]

    arm = profile["arms"][0]
    if arm.get("model") == "arx_x5":
        _real_links(entity, profile)
        return entity
    mount = joints["gripper_mount"]["origin"]["value"]["p"][0]
    lift_origin = joints["lift"]["origin"]["value"]
    lift_origin["p"] = [float(arm["tool_offset"]) - mount, float(arm["lateral"]), lift_origin["p"][2]]
    (lift_lo, lift_hi), (reach_lo, reach_hi) = _arm_extent(profile)
    for jid, lo, hi in (("lift", lift_lo, lift_hi), ("reach", reach_lo, reach_hi)):
        joint = joints[jid]
        joint["limits"]["value"] = {**joint["limits"]["value"], "lo": lo, "hi": hi}
        joint["q"]["value"] = [min(max(joint["q"]["value"][0], lo), hi)]

    opening = profile["gripper"].get("openingM")
    if opening:
        for prim in links["gripper"]["geometry"].get("visual", []):
            y = prim.get("pose", {}).get("p", [0.0, 0.0, 0.0])[1]
            if prim.get("shape") == "box" and abs(y) > 1e-9:
                prim["pose"]["p"][1] = math.copysign(opening / 2 + prim["size"][1] / 2, y)
    if profile.get("links"):
        _real_links(entity, profile)
    return entity


_STAND_INS = ("base", "head", "carriage", "arm")  # kitchen-robot links with no part on a generated robot
_MODEL = "model/"  # link id prefix of the robot's own bodies (a body may share a kitchen-robot link's name)


_ROOT_FRAME = "model/@root"  # a fixed root's own frame at the pivot (no turret heading): the scene's cameras hang on it


def _real_links(entity: dict, profile: dict, stand_ins: tuple[str, ...] = _STAND_INS, root: str = "base") -> None:
    """Hang the robot's own bodies (``profile["links"]``) under the planar root, moving on the joints the port reports,
    so the self-mask (``EgoEstimator.body_boxes``) follows the real posture; mount the cameras on the bodies that carry
    them in the model. On a fixed root (``base.fixedRoot``) the bodies hang from the root's own frame, which the
    turret heading does not turn, and a ``world`` camera (one the scene mounts, posed in that frame at the pivot)
    hangs there too. The kitchen robot's base, head, carriage and arm drawings, which the robot does not have, go;
    the planar joints and the gripper (the grasp point Steward plans with) stay, flagged ``"selfMask": false`` so
    only the real bodies mask the robot's own pixels and points. ``stand_ins`` are the links whose
    drawings and cameras go, ``root`` the link the robot's root body hangs from (its ``origin`` is on that link)."""
    from steward.assets.generators import primitive

    links = {link["id"]: link for link in entity["body"]["links"]}
    own = [s for lid in stand_ins for s in links[lid].get("sensors", [])]  # the entity's cameras the robot's replace
    for lid in stand_ins:
        links[lid].setdefault("geometry", {})["visual"] = []
        links[lid]["sensors"] = []
    joints = entity["body"]["joints"]
    home = profile["arms"][0].get("home") or {}
    for body in profile["links"]:
        lid = _MODEL + body["body"]
        entity["body"]["links"].append(_link(links[root], lid, [
            primitive("box", box["size"], {"p": box["p"], "q": box["q"]}, [0.5, 0.5, 0.5, 1.0]) for box in body["boxes"]]))
        # A body on several joints: one frame per joint, in the model's order, the last one the body's own.
        parent, origin = _MODEL + body["parent"] if body["parent"] else root, body["origin"]
        for k, joint in enumerate(body["joints"]):
            child = lid if k == len(body["joints"]) - 1 else f"{lid}/{joint['name']}"
            if child != lid:
                entity["body"]["links"].append(_link(links[root], child, []))
            joints.append({"id": joint["name"], "parent": parent, "child": child, "type": {"value": joint["type"]},
                           "origin": {"value": origin}, "axis": {"value": joint["axis"]},
                           "anchor": {"value": joint["anchor"]}, "q": {"value": [float(home.get(joint["name"], 0.0))]}, "qd": {"value": [0.0]}})
            parent, origin = child, {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}
        if not body["joints"]:
            joints.append({"id": f"{lid}/mount", "parent": parent, "child": lid,
                           "type": {"value": "fixed"}, "origin": {"value": origin}, "q": {"value": [0.0]},
                           "qd": {"value": [0.0]}})
    fixed = bool(profile["base"].get("fixedRoot"))
    if fixed:  # the root's bodies keep the root's own heading, not the turret heading of the planar base
        for joint in joints:
            if joint["parent"] == root and joint["child"].startswith(_MODEL):
                joint["yawLocked"] = True
    # The kitchen robot's planar chain (lift, reach, wrist, hand, gripper) stays for planning, but its drawings are
    # not where this robot's body is: they leave the self-mask, which the real bodies hung above make up.
    for link in entity["body"]["links"]:
        if not link["id"].startswith(_MODEL):
            link["selfMask"] = False
    world_cams = [cam for cam in profile.get("cameras") or [] if cam.get("world")]
    if world_cams:
        if not fixed:
            raise ValueError(f"generated profile {profile['id']}: world cameras {[c['id'] for c in world_cams]} "
                             "need a fixed root (a moving root has no frame the scene's cameras stand still in)")
        entity["body"]["links"].append(_link(links[root], _ROOT_FRAME, []))
        joints.append({"id": f"{_ROOT_FRAME}/mount", "parent": root, "child": _ROOT_FRAME, "type": {"value": "fixed"},
                       "origin": {"value": {"p": [0.0, 0.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}}, "q": {"value": [0.0]},
                       "qd": {"value": [0.0]}, "yawLocked": True})
    links = {link["id"]: link for link in entity["body"]["links"]}
    for cam in profile.get("cameras") or []:
        # a camera the robot's model names itself (a benchmark's official camera) is built from the profile alone
        old = next((s for s in own + _kitchen_sensors() if s["id"] == cam["id"]), None) or {
            "id": cam["id"], "kind": cam.get("kind", "rgbd"), "rateHz": cam.get("rateHz", 10), "intrinsics": {}}
        # a camera whose model fixes its image size (width, height) keeps it, so fovy spans the same pixels
        size = {k: int(cam[k]) for k in ("width", "height") if k in cam}
        if not old["intrinsics"] and len(size) != 2:
            raise ValueError(f"generated profile {profile['id']}: camera {cam['id']} is the robot model's own, so the "
                             "profile must give its width and height")
        host = _ROOT_FRAME if cam.get("world") else _MODEL + cam["body"]
        links[host].setdefault("sensors", []).append(
            {**old, "mount": cam["mount"], "intrinsics": {**old["intrinsics"], "fovy": cam["fovy"], **size}})


def _link(like: dict, lid: str, visual: list[dict]) -> dict:
    """A link drawn with ``visual`` boxes, its other fields (inertial) copied from ``like``."""
    return {**copy.deepcopy({k: v for k, v in like.items() if k not in ("geometry", "sensors")}),
            "id": lid, "name": lid, "geometry": {"visual": visual}}


def _kitchen_sensors() -> list[dict]:
    from steward.assets.generators import steward_bot

    return [s for link in steward_bot().to_dict()["body"]["links"] for s in link.get("sensors", [])]


def _piper_body(profile: dict) -> dict:
    if profile["arms"][0].get("mounts"):
        from steward.ego.generated_piper import piper_body

        return piper_body(profile)
    from steward.assets.agilex import agilex_usd
    from steward.ego.bodies import with_base_footprint

    entity = with_base_footprint(agilex_usd(), {k: profile["base"][k] for k in
                                                ("footprint", "centre", "pivot", "height", "groundClearance")})
    entity["category"] = {**(entity.get("category") or {}), "value": profile["id"]}
    entity["asset"] = {"id": profile["id"]}
    return entity
