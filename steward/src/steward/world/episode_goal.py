"""Score ordered milestones, continuous constraints and settled outcomes on the World side."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING

import mujoco

from steward.math3d import pose_compose, pose_inverse, quat_angle_between, quat_rotate, wrap_angle, yaw_from_quat
from steward.scene.schema import Relation

if TYPE_CHECKING:
    from steward.world.sim import WorldSim

KIND = "episode-checks"


class _Sample:
    """Read a single physics step. WorldSim holds its lock while the scorer reads it."""

    def __init__(self, sim: WorldSim, events: list[dict]):
        self.sim = sim
        self.events = events
        self._poses: dict[str, dict] = {}

    def pose(self, entity: str) -> dict:
        if entity not in self._poses:
            self._poses[entity] = self.sim._entity_pose(entity)
        return self._poses[entity]

    @cached_property
    def relations(self) -> list[Relation]:
        return self.sim._relations()

    @cached_property
    def contacts(self) -> set[frozenset[str]]:
        sim = self.sim
        pairs = set()
        for contact in sim.data.contact:
            if contact.dist > 0:
                continue
            a = sim._body_entity.get(int(sim.model.geom_bodyid[contact.geom1]))
            b = sim._body_entity.get(int(sim.model.geom_bodyid[contact.geom2]))
            if a and b and a != b:
                pairs.add(frozenset((a, b)))
        return pairs

    def engaged(self, robot: str) -> set[str]:
        return {link for link, state in self.sim.robots[robot].grippers.items()
                if state.attached is not None or state.handle is not None}

    def holding(self, entity: str, link: str | None = None) -> bool:
        return any(state.attached == entity for robot in self.sim.robots.values()
                   for gripper, state in robot.grippers.items() if link is None or link == gripper)


class EpisodeGoal:
    """Score one episode without retaining the sequence of physics samples."""

    def __init__(self, goal: dict, sim: WorldSim):
        self.goal = goal
        self.sim = sim
        self.protections = goal["protect"]
        self.milestones = goal["milestones"]
        self.outcomes = goal["outcomes"]
        self.reset()

    def reset(self) -> None:
        """Capture the starting poses and discard progress from the previous episode."""
        self.initial_poses = {entity.id: self.sim._entity_pose(entity.id) for entity in self.sim.template.entities}
        self._next_event = len(self.sim.events)
        self._next_stage = 0
        self._stage_since: float | None = None
        self._used_grippers: dict[str, set[str]] = {}
        self._footprints: dict[str, float] = {}
        self._violations: dict[str, float] = {}
        self._settled_since: float | None = None
        self._terminal: dict[str, bool] = {}
        self._last_step = -1
        self._collision_geoms: dict[str, list[int]] = defaultdict(list)
        for geom, body in enumerate(self.sim.model.geom_bodyid):
            owner = self.sim._body_entity.get(int(body))
            if owner and (self.sim.model.geom_contype[geom] or self.sim.model.geom_conaffinity[geom]):
                self._collision_geoms[owner].append(geom)
        initial = _Sample(self.sim, [])
        for check in self.protections + self.milestones + self.outcomes:
            for rule in check["all"]:
                if rule["kind"] == "parked":
                    self._used_grippers[rule["entity"]] = set()
                if rule["kind"] in ("ordered-row", "size-stack"):
                    for item in rule["items"]:
                        if item not in self._footprints:
                            width, depth, _ = self.sim.entity_obb(item).size
                            self._footprints[item] = width * depth
                self._matches(rule, initial)

    def _ascending(self, items: list[str]) -> bool:
        # Equal meshes can differ slightly after transformation into their local axes.
        return all(self._footprints[a] <= 1.01 * self._footprints[b] for a, b in pairwise(items))

    def _stacked(self, rule: dict, sample: _Sample) -> bool:
        """Nested bowls have sloped contacts that can fall below the flat support normal threshold."""
        base = rule["entity"]
        positions = {item: sample.pose(item)["p"] for item in rule["items"]}
        chain = sorted(positions, key=lambda item: positions[item][2])
        if not self._supported(sample, chain[0], base, rule.get("link")) or not self._ascending(chain[::-1]):
            return False
        if any(sample.holding(item) for item in chain):
            return False
        for lower, upper in pairwise(chain):
            a, b = positions[lower], positions[upper]
            if b[2] <= a[2] + 0.001 or math.dist(a[:2], b[:2]) > rule["offsetM"]:
                return False
            if self._supported(sample, upper, base) or frozenset((lower, upper)) not in sample.contacts:
                return False
        return True

    def _matches(self, rule: dict, sample: _Sample) -> bool:
        entity = rule["entity"]
        match rule["kind"]:
            case "initial-pose":
                current, start = sample.pose(entity), self.initial_poses[entity]
                aligned = abs(sum(a * b for a, b in zip(current["q"], start["q"], strict=True)))
                return math.dist(current["p"], start["p"]) <= rule["positionM"] and aligned >= math.cos(math.radians(5))
            case "base-stopped":
                joints = self.sim.build.names[entity].root_joints
                vx, vy, turn = (float(self.sim.data.joint(joint).qvel[0]) for joint in joints)
                return math.hypot(vx, vy) <= rule["speedMps"] and abs(turn) <= rule["turnRadPerSec"]
            case "region":
                x, y, _ = sample.pose(entity)["p"]
                xmin, xmax, ymin, ymax = rule["bounds"]
                return xmin <= x <= xmax and ymin <= (abs(y) if rule.get("eitherSide") else y) <= ymax
            case "near":
                return math.dist(sample.pose(entity)["p"][:2], sample.pose(rule["reference"])["p"][:2]) <= rule["distanceM"]
            case "visible":
                return self.sim.primary_camera_sees(rule["robot"], entity)
            case "surface-clean":
                return self.sim.cleaning.clean(entity)
            case "placement":
                reference = sample.pose(rule["reference"])
                delta = pose_compose(pose_inverse(reference), sample.pose(entity))
                x, y, height = rule["offset"]
                if math.hypot(delta["p"][0] - x, delta["p"][1] - y) > rule["positionM"]:
                    return False
                if abs(delta["p"][2] - height) > rule["heightM"] or sample.holding(entity):
                    return False
                if "rotation" in rule and quat_angle_between(delta["q"], rule["rotation"]) > math.radians(15):
                    return False
                up = rule.get("up", 1)
                if up:
                    alignment = quat_rotate(delta["q"], [0.0, 0.0, 1.0])[2]
                    if alignment * up < math.cos(math.radians(20)):
                        return False
                if "yawDeg" in rule:
                    error = wrap_angle(yaw_from_quat(delta["q"]) - math.radians(rule["yawDeg"]))
                    angle = abs(error)
                    if rule.get("halfTurn"):
                        angle = min(angle, math.pi - angle)
                    if angle > math.radians(15):
                        return False
                return self._supported(sample, entity, rule["reference"])
            case "supported":
                return not sample.holding(entity) and self._supported(sample, entity, rule["support"], rule.get("link"))
            case "upright":
                return quat_rotate(sample.pose(entity)["q"], [0.0, 0.0, 1.0])[2] >= math.cos(math.radians(20))
            case "allowed-support":
                return sample.holding(entity) or all(
                    r.b["entity"] in rule["supports"] and r.b.get("link") != "drawer"
                    for r in sample.relations if r.type == "supported-by" and r.a["entity"] == entity
                )
            case "ordered-row":
                frame = pose_inverse(sample.pose(entity))
                positions = {item: pose_compose(frame, sample.pose(item))["p"] for item in rule["items"]}
                row = sorted(positions, key=lambda item: positions[item][0])
                ys = [point[1] for point in positions.values()]
                return (max(ys) - min(ys) <= rule["spreadM"]
                        and all(positions[a][0] < positions[b][0] for a, b in pairwise(row))
                        and (self._ascending(row) or self._ascending(row[::-1])))
            case "size-stack":
                return self._stacked(rule, sample)
            case "grasp-limit":
                return len(sample.engaged(entity)) <= rule["max"]
            case "parked":
                used = self._used_grippers[entity]
                if not used or sample.engaged(entity):
                    return False
                joints = self.sim.build.names[entity].joints
                return all(abs(self.sim._joint_q(joints[key]) - target) <= rule["toleranceRad"]
                           for link in used for key, target in rule["arms"][link].items())
            case "within":
                delta = pose_compose(pose_inverse(sample.pose(rule["container"])), sample.pose(entity))
                return all(lo <= coordinate <= hi for coordinate, (lo, hi) in zip(delta["p"], rule["bounds"], strict=True))
            case "joint":
                joint = self.sim.build.names[entity].joints[rule["joint"]]
                return rule["min"] <= self.sim._joint_q(joint) <= rule["max"]
            case "holding":
                return sample.holding(entity, rule.get("link")) == rule.get("required", True)
            case "carry-crossing":
                if not sample.holding(entity):
                    return True
                x, y, _ = sample.pose(rule["robot"])["p"]
                xmin, xmax = rule["xRange"]
                ymin, ymax = rule["yRange"]
                return not xmin <= x <= xmax or ymin <= y <= ymax
            case "grasp-heading":
                heading = math.radians(rule["yawDeg"])
                tolerance = math.radians(rule["toleranceDeg"])
                return all(abs(wrap_angle(event["baseYaw"] - heading)) <= tolerance for event in sample.events
                           if event["type"] == "grasp/attach" and event.get("entity") == entity)
            case "no-contact":
                other = rule["other"]
                if frozenset((entity, other)) in sample.contacts:
                    return False
                if not (sample.holding(entity) or sample.holding(other)):
                    return True
                # Ideal grasping can disable collisions on the carried object.
                return all(mujoco.mj_geomDistance(self.sim.model, self.sim.data, a, b, 0.001, None) > 0
                           for a in self._collision_geoms[entity] for b in self._collision_geoms[other])
            case "no-event":
                link = rule.get("link")
                return not any(event.get("entity") == entity and event["type"] == rule["event"]
                               and (link is None or event.get("gripper") == link) for event in sample.events)
            case unknown:
                raise ValueError(f"unknown episode goal predicate {unknown!r}")

    @staticmethod
    def _supported(sample: _Sample, entity: str, support: str, link: str | None = None) -> bool:
        return any(relation.type == "supported-by" and relation.a["entity"] == entity
                   and relation.b["entity"] == support and (link is None or relation.b.get("link") == link)
                   for relation in sample.relations)

    def _passes(self, check: dict, sample: _Sample) -> bool:
        return all(self._matches(rule, sample) for rule in check["all"])

    def sample(self) -> None:
        """Record physics evidence before the next step or a progress read."""
        sim = self.sim
        events = sim.events[self._next_event:]
        self._next_event += len(events)
        if any(event["type"] == "world/edit" for event in events):
            self._violations.setdefault("unedited-world", sim.time)
        if "unedited-world" in self._violations:
            self._terminal.clear()
            return
        if sim.step_count == self._last_step and not events:
            return
        self._last_step = sim.step_count
        sample = _Sample(sim, events)
        for robot, used in self._used_grippers.items():
            used.update(sample.engaged(robot))
        for check in self.protections:
            if check.get("after", 0) <= self._next_stage < check.get("until", math.inf) and not self._passes(check, sample):
                self._violations.setdefault(check["id"], sim.time)
        if self._next_stage < len(self.milestones):
            stage = self.milestones[self._next_stage]
            if self._passes(stage, sample):
                if self._stage_since is None:
                    self._stage_since = sim.time
                if sim.time - self._stage_since >= stage.get("settleS", 0):
                    self._next_stage += 1
                    self._stage_since = None
            else:
                self._stage_since = None
        self._terminal = {check["id"]: self._passes(check, sample) for check in self.outcomes}
        if all(self._terminal.values()) and self._next_stage == len(self.milestones) and not self._violations:
            if self._settled_since is None:
                self._settled_since = sim.time
        else:
            self._settled_since = None

    def report(self) -> dict:
        """Return live progress. Violations persist until the episode resets."""
        self.sample()
        checks = []
        violations = self._violations
        for check in self.protections + [{"id": "unedited-world"}]:
            key = check["id"]
            checks.append({"id": key, "role": "constraint", "status": "violated", "time": violations[key]} if key in violations
                          else {"id": key, "role": "constraint", "status": "met" if self._next_stage >= check.get("after", 0) else "pending"})
        checks.extend({"id": check["id"], "role": "milestone", "status": "met" if i < self._next_stage else "pending"}
                      for i, check in enumerate(self.milestones))
        checks.extend({"id": check["id"], "role": "outcome", "status": "met" if self._terminal.get(check["id"]) else "pending"}
                      for check in self.outcomes)
        since = self._settled_since
        complete = not violations and since is not None and self.sim.time - since >= self.goal["settleS"]
        return {"kind": KIND, "complete": complete, "failed": bool(violations), "checks": checks,
                "satisfied": sum(check["status"] == "met" for check in checks), "total": len(checks)}
