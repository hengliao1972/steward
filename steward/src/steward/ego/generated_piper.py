"""A Piper pair mounted where a generated profile puts a benchmark robot's arms (``arms[0].model == "piper"``
with ``mounts``, as ``steward/tools/embodiment_from_model.py`` writes for RoboTwin's aloha-agilex).

The body is the AgileX USD model -- its Piper arms, IK, skills settings and cameras -- with the robot's own geometry
from the profile: each arm's mount pose (position above the floor and heading) in the frame of the point the base
turns about, the torso held at the USD profile's runtime height (the robot has no torso joint, and the cameras stay
where that height puts them), and the base collision box of the robot's chassis. The USD superstructure keeps its
visual meshes but loses its collision: the robot's model has no collision geometry there, and the arms now hang
where it stands.

The deployment posture is solved, not configured: the working tip is the profile's ``arms[0].deploy`` record,
which the generator fills by :data:`DEPLOY_RULE` (:func:`deploy_tip`) from the robot arm's tabulated tool-down
workspace and the Piper solver; the deployment joints are the Piper IK of that tip. The task heights (lift ceiling,
stow, approach, recovery and drawer-entry heights, and the cap on the Piper workspace floors) come the same way from the
profile's ``arms[0].heights`` record, filled by :data:`HEIGHTS_RULE` (:func:`body_heights`).
"""
from __future__ import annotations

import base64
import copy
import dataclasses
import math

import numpy as np

from steward.ego.kinematics import _link_pose
from steward.math3d import matrix_from_quat, pose_compose, pose_inverse, quat_from_matrix
from steward.scene.schema import pose


def _rpy_quat(rpy) -> list[float]:
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    m = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                  [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                  [-sp, cp * sr, cp * cr]])
    return [float(v) for v in quat_from_matrix(m)]


def _joint(model: dict, jid: str) -> dict:
    return next(j for j in model["body"]["joints"] if j["id"] == jid)


def _link(model: dict, lid: str) -> dict:
    return next(link for link in model["body"]["links"] if link["id"] == lid)


def piper_body(profile: dict, settings: dict | None = None) -> dict:
    """The scene entity of ``profile``: the AgileX USD body carrying the robot's mounts, fixed torso and chassis."""
    from steward.assets.agilex import build_agilex_model
    from steward.assets.agilex_profile import load_agilex_profile

    settings = load_agilex_profile() if settings is None else settings
    model = copy.deepcopy(build_agilex_model(settings))
    arm = profile["arms"][0]
    height = float(settings["lift_home"])
    lift = _joint(model, "lift")
    lift["limits"]["value"] = {**lift["limits"]["value"], "lo": height, "hi": height}
    lift["q"]["value"] = [height]
    joints = {j["id"]: j["q"]["value"][0] for j in model["body"]["joints"] if j["q"]["value"]}
    for side, mount in arm["mounts"].items():
        joint = _joint(model, f"{side}_mount")
        parent = _link_pose(model, joints, joint["parent"])
        target = {"p": [float(v) for v in mount["p"]], "q": _rpy_quat(mount["rpy"])}
        local = pose_compose(pose_inverse(parent), target)
        joint["origin"]["value"] = pose([float(v) for v in local["p"]], [float(v) for v in local["q"]])
    base = profile["base"]
    base_pose = _link_pose(model, joints, "base")
    if np.abs(matrix_from_quat(base_pose["q"]) - np.eye(3)).max() > 1e-9:
        raise ValueError("the USD base link is not level with the floor frame")
    (length, width), (cx, cy), (px, py) = base["footprint"], base["centre"], base["pivot"]
    h, clearance = float(base["height"]), float(base["groundClearance"])
    base_link = _link(model, "base")
    from steward.scene.schema import primitive

    box = primitive("box", [float(length), float(width), h])
    box["pose"] = pose([cx - px - base_pose["p"][0], cy - py - base_pose["p"][1], clearance + h / 2 - base_pose["p"][2]])
    base_link.setdefault("geometry", {})["collision"] = [box]
    for lid in ("box_link", "frame"):
        _link(model, lid).get("geometry", {}).pop("collision", None)
    model["category"] = {**(model.get("category") or {}), "value": profile["id"]}
    model["asset"] = {"id": profile["id"]}
    if profile.get("links"):
        # The robot's own links on its real joints and its own cameras; the USD drawings and cameras go.
        from steward.assets.generated import _real_links

        children = {j["child"] for j in model["body"]["joints"]}
        ids = tuple(link["id"] for link in model["body"]["links"])
        _real_links(model, profile, stand_ins=ids, root=next(lid for lid in ids if lid not in children))
    return model


def _envelope(profile: dict):
    """``(reaches, lifts, bitmap)`` of the robot arm's tool-down flange workspace (profile ``arms[0].envelope``)."""
    env = profile["arms"][0]["envelope"]
    (r0, r1, rs), (l0, l1, ls) = env["grid"]["reach"], env["grid"]["lift"]
    reaches = np.round(np.arange(int(round((r1 - r0) / rs)) + 1) * rs + r0, 6)
    lifts = np.round(np.arange(int(round((l1 - l0) / ls)) + 1) * ls + l0, 6)
    bits = np.unpackbits(np.frombuffer(base64.b64decode(env["reachable"]), dtype=np.uint8))
    return reaches, lifts, bits[: reaches.size * lifts.size].astype(bool).reshape(reaches.size, lifts.size)


def robot_holds(profile: dict, reach: float, lift: float, tcp_offset: float) -> bool:
    """Whether the robot's own arm holds a tool-down pinch point ``reach`` ahead of its mount at ``lift``: its flange,
    ``tcp_offset`` above, lies in a tabulated cell whose neighbours on the grid all hold too."""
    reaches, lifts, bitmap = _envelope(profile)
    z = lift + tcp_offset
    i = np.searchsorted(reaches, reach) - 1
    k = np.searchsorted(lifts, z) - 1
    if i < 0 or k < 0 or i + 1 >= reaches.size or k + 1 >= lifts.size:
        return False
    return bool(bitmap[i:i + 2, k:k + 2].all())


DEPLOY_RULE = ("tool-down cells (wrist yaw, roll and pitch 0) on the profile's envelope grid, inside the Piper arm's "
               "lift and reach bounds and no lower than the working arm's mount (the surfaces the arm reaches over lie "
               "below it), that both the robot's arm holds (robot_holds) and the Piper solver reaches; the tip is the "
               "cell nearest the cells' centroid (ties: lower reach, then lower lift)")


def deploy_tip(profile: dict, arm) -> dict:
    """The working tip by :data:`DEPLOY_RULE`, with the cells it was chosen from: a record for the profile's
    ``arms[0].deploy`` (written by the generator, read back by :func:`prepare_generated_piper`)."""
    tcp = float(np.linalg.norm(arm.ik.tcp_offsets[arm.config.arm]))
    reaches, lifts, _ = _envelope(profile)
    g = arm.geometry
    floor = float(profile["arms"][0]["mounts"][arm.config.arm]["p"][2])
    both = []
    for r in reaches:
        for z in lifts:
            lift = round(float(z) - tcp, 6)
            if not (g.reach_min <= r <= g.reach_max and max(g.lift_min, floor) <= lift <= g.lift_max):
                continue
            if robot_holds(profile, float(r), lift, tcp) and arm.reachable(lift, float(r), wrist_pitch=0.0):
                both.append((round(float(r), 6), lift))
    if not both:
        raise ValueError(f"{profile['id']}: no tool-down tip both the robot's arm and the Piper solver hold")
    cr = sum(c[0] for c in both) / len(both)
    cz = sum(c[1] for c in both) / len(both)
    reach, lift = min(both, key=lambda c: (math.hypot(c[0] - cr, c[1] - cz), c))
    return {"rule": DEPLOY_RULE, "mount_height": floor, "cells": len(both), "centroid": [round(cr, 4), round(cz, 4)],
            "reach": reach, "lift": lift,
            "reach_span": [min(c[0] for c in both), max(c[0] for c in both)],
            "lift_span": [min(c[1] for c in both), max(c[1] for c in both)]}


HEIGHTS_RULE = ("the tool-down cells of DEPLOY_RULE without its mount floor (the held set); ceiling = the highest lift "
                "in the held set, which caps the arm's lift range, recovery_lift_max and every piper_envelope floor; "
                "stow_lift = the lowest held lift at the motion retract reach (nearest grid column) no lower than the "
                "working arm's mount; approach_floor and drawer_entry_lift = the deploy tip lift")


def body_heights(profile: dict, arm, retract_reach: float) -> dict:
    """The body's task heights by :data:`HEIGHTS_RULE`, with the cells they were read from: a record for the profile's
    ``arms[0].heights`` (written by the generator after ``deploy``, read back by :func:`prepare_generated_piper`)."""
    tcp = float(np.linalg.norm(arm.ik.tcp_offsets[arm.config.arm]))
    reaches, lifts, _ = _envelope(profile)
    g = arm.geometry
    mount = float(profile["arms"][0]["mounts"][arm.config.arm]["p"][2])
    held = []
    for r in reaches:
        for z in lifts:
            lift = round(float(z) - tcp, 6)
            if not (g.reach_min <= r <= g.reach_max and g.lift_min <= lift <= g.lift_max):
                continue
            if robot_holds(profile, float(r), lift, tcp) and arm.reachable(lift, float(r), wrist_pitch=0.0):
                held.append((round(float(r), 6), lift))
    if not held:
        raise ValueError(f"{profile['id']}: no tool-down cell both the robot's arm and the Piper solver hold")
    column = min({c[0] for c in held}, key=lambda r: (abs(r - retract_reach), r))
    stow = [c[1] for c in held if c[0] == column and c[1] >= mount]
    if not stow:
        raise ValueError(f"{profile['id']}: no held cell at the retract reach {column} m above the mount")
    deploy = profile["arms"][0]["deploy"]
    ceiling = max(c[1] for c in held)
    return {"rule": HEIGHTS_RULE, "cells": len(held), "mount_height": mount,
            "reach_span": [min(c[0] for c in held), max(c[0] for c in held)],
            "lift_span": [min(c[1] for c in held), ceiling], "retract_column": column,
            "ceiling": ceiling, "recovery_lift_max": ceiling, "stow_lift": min(stow),
            "approach_floor": float(deploy["lift"]), "drawer_entry_lift": float(deploy["lift"])}


def hold_tool_down(profile: dict, arm) -> None:
    """Make ``arm.reachable`` refuse a tool-down tip (wrist pitch 0) the robot's own arm does not hold
    (:func:`robot_holds`), so plans never ask the Piper solver for a reach the robot's arm stops short of; the arm's
    reach range is capped by :func:`prepare_generated_piper` at the held set's farthest reach (``heights.reach_span``)."""
    reaches, lifts, bitmap = _envelope(profile)
    tcp = float(np.linalg.norm(arm.ik.tcp_offsets[arm.config.arm]))
    piper = arm.reachable

    def holds(reach: float, lift: float) -> bool:
        i = int(np.searchsorted(reaches, reach)) - 1
        k = int(np.searchsorted(lifts, lift + tcp)) - 1
        return 0 <= i and 0 <= k and i + 1 < reaches.size and k + 1 < lifts.size and bool(bitmap[i:i + 2, k:k + 2].all())

    def reachable(lift: float, reach: float, wrist_yaw: float = 0.0, wrist_roll: float = 0.0,
                  wrist_pitch: float = 0.0) -> bool:
        if abs(wrist_pitch) < 1e-9 and not holds(reach, lift):
            return False
        return piper(lift, reach, wrist_yaw, wrist_roll, wrist_pitch)

    arm.reachable = reachable


def prepare_generated_piper(profile: dict, base):
    """``(model, arm, config)`` of a generated Piper-pair body, as :func:`steward.ego.agilex.prepare_agilex` resolves
    the AgileX USD body, with the deployment posture solved for the robot's mounts."""
    from steward.assets.agilex_profile import load_agilex_profile
    from steward.ego.agilex import configured_arm

    settings = load_agilex_profile()
    model = piper_body(profile, settings)
    from steward.ego.motion_policy import PiperMotionPolicy
    from steward.ego.piper_workspace import piper_envelope

    arm, _ = configured_arm(model, settings)
    deploy, heights = profile["arms"][0].get("deploy"), profile["arms"][0].get("heights")
    if deploy is None:
        raise ValueError(f"{profile['id']}: the profile records no deployment tip (generator --deploy)")
    if heights is None:
        raise ValueError(f"{profile['id']}: the profile records no task heights (generator, after the deploy tip)")
    # The robot's arm holds nothing above the held set's ceiling: cap the arm's range there before its floors are
    # read from the Piper solver, and cap each floor too (a floor the solver only finds higher is unusable here).
    ceiling = float(heights["ceiling"])
    arm.geometry = dataclasses.replace(arm.geometry, lift_max=ceiling, reach_max=float(heights["reach_span"][1]))
    hold_tool_down(profile, arm)
    floors = {k: (min(v, ceiling) if k.endswith(("_lift", "_floor")) else v)
              for k, v in piper_envelope(arm, settings["motion"]["retract_reach"]).items()}
    arm.motion_policy = PiperMotionPolicy(dataclasses.replace(
        arm.motion_policy.settings, approach_floor=float(heights["approach_floor"]),
        recovery_lift_max=float(heights["recovery_lift_max"])))
    lift, reach = float(deploy["lift"]), float(deploy["reach"])
    rest = {j["id"]: j["q"]["value"][0] for j in model["body"]["joints"] if j["q"]["value"]}
    arm.virtualize({"joints": {n: rest[n] for n in ("lift", *arm.names)}})  # the solve starts at the rest posture
    out = arm.command({"lift": lift, "reach": reach, "wrist_pitch": 0.0, "wrist_yaw": 0.0, "wrist_roll": 0.0})
    arm.invalidate_target()
    arm._last = {}
    deploy = tuple(float(out["joints"][n]) for n in arm.names)
    arm.config = dataclasses.replace(arm.config, deploy_joints=deploy, working_lift=lift, working_reach=reach)
    floors = {**floors, "working_lift": lift, "working_reach": reach}
    motion_floors = {k: v for k, v in floors.items() if k != "elevated_grasp_floor"}
    motion = dataclasses.replace(base.motion, **{**settings["motion"], "stow_lift": float(heights["stow_lift"])},
                                 **motion_floors, wrist_pitch_max=arm.geometry.wrist_pitch_max)
    planning = {k: tuple(v) if isinstance(v, list) else v for k, v in settings["planning"].items()}
    esim = dataclasses.replace(base.esim, **planning, elevated_grasp_floor=floors["elevated_grasp_floor"],
                               drawer_entry_lift=float(heights["drawer_entry_lift"]),
                               tilted_carry_floor=floors["tilted_carry_floor"])
    config = dataclasses.replace(base, motion=motion, esim=esim)
    if profile["base"].get("fixedRoot"):
        config = _fixed_root(profile, arm, config)
    return model, arm, config


def _fixed_root(profile: dict, arm, config):
    """``config`` for a Piper pair on a fixed root (``base.fixedRoot``): the fixed-root motion and planner of
    :func:`steward.ego.bodies.fixed_root_config`, its held lifts read from the arm's own ``reachable`` (tool level) on
    the profile's envelope grid (grasp-point lifts: the flange grid less the tool length), keeping the solved deploy
    posture as the working posture (the arm's ``deploy_joints`` are solved for it)."""
    from steward.ego.bodies import fixed_root_config

    reaches, lifts, _ = _envelope(profile)
    tcp = float(np.linalg.norm(arm.ik.tcp_offsets[arm.config.arm]))
    g = arm.geometry
    reaches = [float(r) for r in reaches if g.reach_min <= r <= g.reach_max]
    lifts = [round(float(z) - tcp, 6) for z in lifts if g.lift_min <= float(z) - tcp <= g.lift_max]
    out = fixed_root_config(profile, arm, config, reaches, lifts)
    return dataclasses.replace(out, motion=dataclasses.replace(
        out.motion, working_lift=config.motion.working_lift, working_reach=config.motion.working_reach))
