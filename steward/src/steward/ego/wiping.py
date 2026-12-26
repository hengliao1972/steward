"""Predict and execute a straight wiping stroke with a held cloth and the planar arm."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from steward.ego.esim import PredictionError
from steward.ego.motion_errors import SkillFailed
from steward.ego.planner import entity_box
from steward.math3d import wrap_angle

if TYPE_CHECKING:
    from steward.ego.esim import Esim
    from steward.ego.skills import Job, SkillExecutor
    from steward.scene.schema import SceneState


def _offset(params: dict, name: str) -> tuple[float, float]:
    value = params.get(name)
    if (not isinstance(value, list) or len(value) != 2
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in value)):
        raise PredictionError(f"wipe requires {name} as two finite surface-frame coordinates")
    return value[0], value[1]


def predict(planner: Esim, scene: SceneState, params: dict) -> dict:
    """Check a held cloth's sweep, dock and slide before issuing a wipe receipt."""
    held = planner._held(scene)
    if held is None or held.category.value != "cloth":
        raise PredictionError("wipe requires a held cleaning cloth")
    body = planner._self(scene)
    if not any(joint.id == "reach" for joint in body.rigid.joints):
        raise PredictionError("wipe requires a planar reach actuator")
    surface = scene.find(params.get("on", ""))
    if surface is None or surface.category.value not in ("table", "counter"):
        raise PredictionError("wipe requires a table or counter in on")

    start, end = _offset(params, "offset"), _offset(params, "endOffset")
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if not 0.06 <= length <= 0.26 or min(abs(dx), abs(dy)) > 1e-6:
        raise PredictionError("wipe strokes must run 0.06–0.26 m parallel to a surface axis")
    area, _, top = entity_box(surface)
    cloth, bottom, _ = entity_box(held)
    joints = planner._arm_joints(scene)
    lift = top + joints["lift"] - bottom + 0.007
    hover = lift + 0.055
    wrist_yaw = joints.get("wrist_yaw", 0.0)
    wrist_roll = joints.get("wrist_roll", 0.0)
    if abs(wrap_angle(wrist_roll)) > 0.1:
        raise PredictionError("wipe requires the cloth to be held flat")
    radius = math.hypot(cloth.hx, cloth.hy)
    mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    direction = area.yaw + math.atan2(dy, dx)
    lx, ly, *_ = planner._held_relative(scene)
    rel_x, rel_y = lx - planner.tool_offset - joints["reach"], ly - planner.lateral

    def world(x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(area.yaw), math.sin(area.yaw)
        return area.cx + c * x - s * y, area.cy + s * x + c * y

    samples = math.ceil(length / 0.015)
    for i in range(samples + 1):
        xy = [start[0] + dx * i / samples, start[1] + dy * i / samples]
        chosen, _ = planner._choose_spot(scene, surface, area, held, cloth, xy, clearance=0.015, edge_keep=radius)
        if math.dist(chosen, world(*xy)) > 1e-6:
            raise PredictionError("wipe sweep intersects an object on the surface")

    def grip_at(heading: float) -> tuple[float, float]:
        x, y = world(*mid)
        c, s = math.cos(heading), math.sin(heading)
        return x - c * rel_x + s * rel_y, y - s * rel_x - c * rel_y

    def heading_issue(heading: float) -> str | None:
        return "the arm must point along the stroke" if abs(math.sin(heading - direction)) > 0.001 else None

    def approach_path(heading: float, reach: float, _near: float, pitch: float) -> bool:
        return all(planner.reach_min <= endpoint <= planner.reach_max
                   and all(planner.arm.reachable(z, endpoint, wrist_yaw, wrist_roll, pitch) for z in (lift, hover))
                   for endpoint in (reach - length / 2, reach + length / 2))

    dock = planner._approach(scene, surface, grip_at, lift, {held.id}, heading_issue=heading_issue,
                             lifts=[hover, lift], wrist=lambda _: (wrist_yaw, wrist_roll), approach_path=approach_path)
    delta = math.copysign(length / 2, math.cos(dock["yaw"] - direction))
    plan = {**dock, "object": held.id, "support": surface.id, "spot": list(world(*mid)),
            "gripSpot": list(grip_at(dock["yaw"])), "lift": lift, "hover": hover, "strokeHalf": delta,
            "reachMin": planner.reach_min, "reachMax": planner.reach_max, "gentle": True}
    return planner._receipt(scene, "wipe", params, 0.06, [], plan)


def execute(executor: SkillExecutor, job: Job, plan: dict) -> None:
    """Slide at surface height, keeping the cloth held through the return to clearance."""
    executor._dock(job, plan)
    if not executor._state()["gripper"]["holding"]:
        raise SkillFailed("the gripper lost its cloth before wiping")
    executor._align_lateral(plan["gripSpot"])
    centre = executor._reach_to(plan["gripSpot"])
    start, end = centre - plan["strokeHalf"], centre + plan["strokeHalf"]
    if not all(plan["reachMin"] <= reach <= plan["reachMax"] for reach in (start, end)):
        raise SkillFailed("wipe endpoints are outside the reach range after docking")
    executor._set_joint("lift", plan["hover"], ramp=False, tol=0.008)
    executor._set_joint("reach", start, ramp=False, tol=0.008)
    executor._set_joint("lift", plan["lift"], ramp=False, tol=0.006)
    executor._set_joint("reach", end, ramp=False, tol=0.008)
    executor._set_joint("lift", plan["hover"], ramp=False, tol=0.008)
    executor._exit_long_reach(plan)
    executor._backoff(plan)
    if not executor._state()["gripper"]["holding"]:
        raise SkillFailed("the gripper lost its cloth during wiping")
    job.postcondition = {"kind": "wipe", "object": plan["object"], "support": plan["support"],
                         "strokeHalfM": float(plan["strokeHalf"]), "clothHeld": True}
    job.message = "wipe stroke executed; check the surface with the camera"
