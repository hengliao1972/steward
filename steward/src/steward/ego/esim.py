"""ESim (Phase 0): consequence prediction over the Ego-State, producing Prediction Receipts.

Phase 0 ESim is geometric and probabilistic rather than a physics rollout: it plans the exact
motion the skill would execute, checks the robot footprint and path against ES obstacles, and
converts ES uncertainty into a risk score (for example the probability that the gripper misses
a target whose position is uncertain). The receipt carries that plan; running a receipt executes
the predicted plan, not a fresh one. Physics rollouts with belief sampling arrive in Phase 2.
"""

from __future__ import annotations

from steward.assembly_profile import enabled as _assembly_enabled


import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from steward.ego.arm import Arm, slide_arm
from steward.math3d import quat_from_yaw, wrap_angle, matrix_from_quat
from steward.ego.planner import (
    FLOOR_LYING_M,
    Box2D,
    astar,
    build_grid,
    entity_box,
    floor_obstacles,
    path_clearance,
    front_box,
    path_length,
    room_centre,
    protrusion,
    rects_overlap,
    escape_prefix,
)
from steward.math3d import yaw_from_quat
from steward.scene.schema import Entity, SceneState


FIXED_HEADING_TURN = ("this robot's base is fixed in place and cannot turn: each arm works only along the line it "
                      "stands with; choose the arm whose line passes through the target")


@dataclass
class EsimConfig:
    capture_radius: float = 0.05
    hole_fit_tolerance_m: float = 0.003  # sensor-fit tolerance, not a task acceptance criterion
    hole_assignment_limit: int = 4096  # bound work; ask for explicit feature selection above it
    # Where the drawer skill closes the gripper again when the planned handle point held nothing:
    # reach offsets along the arm, then base steps across it (m). A swollen drawer front puts the
    # estimate past or short of the real handle, and a miss only costs the next closing.
    handle_probes_along_m: tuple[float, ...] = (0.04, 0.08, 0.12, -0.05, -0.09)
    handle_probes_side_m: tuple[float, ...] = (0.06, -0.06)
    # The grasp point passes this far above the rim of what it reaches into (a drawer's front, a
    # bowl's wall), and what it carries out clears the rim by as much: the arm comes in over the wall
    # and goes straight down, instead of sweeping through it.
    rim_clearance: float = 0.05
    edge_grasp_min_m: float = 0.25  # an object this large may be taken by an edge when its centre is out of reach
    # How far inside its extent an edge grasp closes. Fingers close on an edge that lies between
    # them: from a gripper's width (3 cm) inside it to a finger's thickness (1.5 cm) outside. The
    # grasp aims at the middle of that window, where an estimate off by as much either way still
    # takes the edge (aimed deeper, a box was missed or a piece beside its wall was taken instead).
    edge_grasp_inset: float = 0.008
    # How far below its top an edge grasp of a container closes: on the rim, not halfway down the
    # wall beside what lies in it (there the fingers meet a piece by the wall before the wall).
    edge_grasp_depth: float = 0.008
    # Take a large object by its edge even when its centre is in reach: held so, it hangs ahead of
    # the gripper and can be set down (or poured) deeper on a surface than an arm of short reach gets.
    edge_grasp_first: bool = False
    # Turned over (place with ``flip``), what a gripper pinches from above ends with the tool
    # pointing up. An arm whose tool cannot point up at the surface turns it over above the spot,
    # its tool tilted forward so that it points up only so far, and lowers it as far as it reaches
    # turned over (Arm.turn_over), the rest of the way it drops flat. It needs the object taken
    # tilted at least ``flip_pitch_min`` (pick with ``flip``), turns it ``flip_turn_above`` above
    # where it is set down and lets it drop at most ``flip_drop_max``.
    flip_in_air: bool = False
    flip_pitch_min: float = 1.0
    flip_turn_above: float = 0.2
    flip_drop_max: float = 0.2
    # Below this TCP height a deep dock has no tool-down IK under the USD mounts; grasps raise into
    # it, and docks that must tilt stretch until ``pitch_for`` returns at least ``min_require_tilt``.
    elevated_grasp_floor: float = 0.72
    # Least wrist pitch ``require_tilt`` accepts: a shallower ridge (≈0.12 rad) often has a nearby
    # mink posture the servo holds instead, so the virtual pitch never settles on the plan.
    min_require_tilt: float = 0.35
    drawer_entry_pitch: float = 0.0  # positive enables tilted entry for contents under a cabinet top
    drawer_entry_lift: float = 0.85  # resolved from the body's working-height workspace
    # TCP height offset and distances toward the drawer opening, in metres.
    drawer_grasp_raise: float = 0.035
    drawer_grasp_backoff: float = 0.035
    drawer_entry_backoff: float = 0.05  # TCP clearance outside the cabinet front before descent
    # Carrying or placing a most-tilted grasp below this height sits in the short-reach USD hole.
    tilted_carry_floor: float = 0.95
    receipt_ttl: float = 60.0
    dock_gap: float = 0.07
    floor_obstacle_height: float = 0.35
    """What reaches below this height blocks the base (``planner.floor_obstacles``): the kitchen robot's base top
    (0.30 m) plus ``standing_clearance``. A generated body sets it from the parts standing on its base."""
    standing_clearance: float = 0.05
    predock_backoff: float = 0.35
    dock_backoff_step: float = 0.05  # how much farther back to try when a dock pose collides
    reach_min: float = 0.08
    reach_max: float = 0.65
    lift_min: float = 0.0  # the gripper reaches down to the floor
    lift_max: float = 1.28
    place_edge_margin: float = 0.10
    place_clearance: float = 0.18
    spot_shift_max: float = 0.3  # an occupied requested spot moves to the nearest free one at most this far
    spot_shift_step: float = 0.01
    nav_margin: float = 0.03
    # A body whose root never moves (a table-mounted arm): the base heading is the arm's plane turning about the
    # pivot, the base never drives. Every arm skill works from where the robot stands; a goal elsewhere is refused.
    fixed_root: bool = False
    fixed_root_tol: float = 0.02  # a navigate goal this near the standing point is a turn in place
    # A fixed root pulls a drawer with the arm along its own line: the drawer axis may be this far (rad) off it.
    fixed_root_pull_tol: float = 0.35
    # A fixed root that cannot turn either (no joint turns its arms' plane): the heading it stands with is the only
    # arm line; a target off that line by more than ``capture_radius`` is refused, and so is any turn.
    fixed_heading: bool = False
    fixed_heading_tol: float = 0.04  # rad: a navigate yaw this near the standing heading is no turn
    floor_furniture_height: float = 0.35
    handle_reach: float = 0.18
    drawer_pull: float = 0.30
    drawer_pull_max: float = 0.33
    # The head camera looks 30° down and its lower edge is 60° down. At 0.25 m the open
    # drawer's floor is below that edge, so a flat pistol has no pixels. 0.55 m puts the floor
    # near 45° down, inside the frame.
    drawer_viewing_backoff: float = 0.55
    nest_fit: float = 0.92
    floor_carry_lift: float = 0.05
    floor_lift_max_m: float = 0.3  # an object off the floor no larger than this is lifted clear of the base to carry
    floor_release_gap: float = 0.015
    carry_retreat_max: float = 1.2
    park_keep_clear: float = 0.9
    park_spacing: float = 0.5
    # Belief-based risks: a pick is attempted rather than refused when the estimator's picture is
    # incomplete, and the mission layer's risk limit (0.35) decides whether to look closer first.
    blind_support_risk: float = 0.15  # no known surface under the target; the gripper checks the grasp
    phantom_pick_cost: float = 0.5  # share of a target's non-existence that counts as pick risk
    # A target (or a place's support) the estimator doubts this much is refused outright and must
    # be re-observed: acting on a phantom costs a dock, a retreat and a wrong belief.
    min_target_existence: float = 0.4
    # Tighten: a screw within this distance of a part's screw hole counts as seated in it; the
    # driver stands this far above the screw head; this many full turns drive it in.
    tighten_seat_radius: float = 0.03
    tighten_clearance: float = 0.02
    tighten_turns: int = 2
    nesting_risk_each: float = 0.15  # pick risk per thing the estimator reads as inside the target
    nesting_risk_cap: float = 0.35
    graspable_max_m: float = 0.35  # a raised thing this small is tableware whatever the classifier says
    miscategorised_risk: float = 0.15
    wrist_yaw_max: float = 3.1
    wrist_roll_max: float = math.pi  # a half turn for flip; slide_arm also enforces the model's joint stops
    pour_roll: float = 1.9
    # Tipped less, the contents stay in the container: its walls hold them until it is past upright
    # (measured with the puzzle box: at 1.5 rad nothing came out, at 1.75 everything did).
    pour_roll_min: float = 1.7  # minimum container tilt from world upright, not wrist rotation
    pour_check_step: float = 0.1  # roll step at which the whole tip is checked for a continuous motion
    wrist_check_step: float = 0.1  # angular step for a held object's approach, including yaw and roll
    lift_check_step: float = 0.05  # height step at which a grasp's way down and up is checked likewise
    dock_reach_margin: float = 0.04  # a dock lands this far off its pose, and the reach with it
    retract_floor: float = 0.10  # the nearest a tilted tool is checked to come back to (a slide retracts to 0.10)
    retract_step: float = 0.05
    pour_clearance: float = 0.02
    # Poured contents slide up to this many times their largest side beyond the container (measured:
    # 5.75 cm puzzle pieces poured from a box at the rim of a table slid 0.11 m beyond it); the spot
    # keeps that from every edge.
    pour_spill_sizes: float = 2.0
    pour_hold_s: float = 1.5
    # Tipped out, the container rises this far before it turns upright again: the contents pile up
    # under its lower edge, and the last pieces rest on that pile against its wall, where the wall
    # turning back would scoop them in again.
    pour_rise: float = 0.06
    # drive_screw: stand the driver (bit down), hover this far above the screw head, then press to
    # this gap and hold so the driver can tighten; the screwdriver stays in the gripper.
    if not _assembly_enabled():
        drive_approach_clearance: float = 0.10
        drive_press_clearance: float = 0.015
        drive_hold_s: float = 1.5
        # Magnitude; drive_screw uses the negative sign so bit tips down after yawing onto +lateral.
        drive_stand_roll: float = math.pi / 2
        drive_max_tilt: float = math.radians(20)
        drive_roll_candidates: tuple[float, ...] = (1.35, 1.25)
        drive_yaw_offsets: tuple[float, ...] = (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2, 3*math.pi/4, -3*math.pi/4)
        # insert_screw_into_hole: place tip-down, verify seated upright, re-pick and retry this many times.
        insert_max_attempts: int = 3


class PredictionError(ValueError):
    pass


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Esim:
    def __init__(self, robot_model: dict, config: EsimConfig | None = None, arm: Arm | None = None):
        """``arm`` is the body's planar arm (:mod:`steward.ego.arm`); without one the model is the
        mobile kitchen robot's. Reach and lift use ``config``; wrist caps also respect the model's
        declared joint stops."""
        self.config = config or EsimConfig()
        tree = robot_model["body"]
        base = next(link for link in tree["links"] if link["id"] == "base")
        base_geom = base["geometry"]["collision"][0]
        # Footprint centre in the odometry frame (the point the base reports and turns about). A body
        # declares an off-centre base by posing its base box (``ego.bodies.with_base_footprint``).
        self.foot_dx = self.foot_dy = 0.0
        if base_geom["kind"] == "primitive" and base_geom["shape"] == "box":
            bx, by, bz = base_geom["size"]
            self.half_x, self.half_y = bx / 2, by / 2
            self.foot_dx, self.foot_dy = float(base_geom["pose"]["p"][0]), float(base_geom["pose"]["p"][1])
            self.ground_clearance = base_geom["pose"]["p"][2] - bz / 2
        else:
            from steward.scene.mjcf import build_mjcf
            from steward.scene.extent import entity_obb
            import mujoco

            entity = Entity.from_dict(robot_model)
            entity.pose.value = {"p": [0, 0, 0], "q": [1, 0, 0, 0]}
            build = build_mjcf(SceneState(mode="world", entities=[entity]))
            model = build.compile()
            data = mujoco.MjData(model)
            build.apply_initial(model, data)
            bounds = entity_obb(model, data, build.names[entity.id], ["base"])
            self.half_x = abs(bounds.center[0]) + bounds.size[0] / 2
            self.half_y = abs(bounds.center[1]) + bounds.size[1] / 2
            self.ground_clearance = bounds.center[2] - bounds.size[2] / 2
        # The base's front face ahead of the pivot, and the circle it sweeps turning about the pivot.
        self.front = self.foot_dx + self.half_x
        self.radius = math.hypot(abs(self.foot_dx) + self.half_x, abs(self.foot_dy) + self.half_y)
        cfg = self.config
        self.arm = arm or slide_arm(robot_model, (cfg.reach_min, cfg.reach_max), (cfg.lift_min, cfg.lift_max),
                                    cfg.wrist_yaw_max, cfg.wrist_roll_max)
        self.reach_min, self.reach_max = self.arm.geometry.reach_min, self.arm.geometry.reach_max
        self.lift_min, self.lift_max = self.arm.geometry.lift_min, self.arm.geometry.lift_max
        self.tool_offset, self.lateral = self.arm.geometry.tool_offset, self.arm.geometry.lateral
        self._ids = itertools.count(1)
        self._blockers: set[str] = set()

    # ---------------------------------------------------------------- helpers
    def _self(self, es: SceneState) -> Entity:
        return es.entity(es.self_id)

    def _arm_joints(self, es: SceneState) -> dict:
        """The planar arm's joints (lift, reach, wrist yaw and roll) for the self entity's encoders."""
        me = self._self(es)
        joints = {j.id: j.q.value[0] for j in me.rigid.joints if j.q.value}
        x, y, yaw = self._robot_xy_yaw(es)
        return self.arm.joints_of(joints, {"x": x, "y": y, "yaw": yaw})

    def _robot_xy_yaw(self, es: SceneState) -> tuple[float, float, float]:
        me = self._self(es)
        p = me.pose.value
        return p["p"][0], p["p"][1], yaw_from_quat(p["q"])

    def _held(self, es: SceneState) -> Entity | None:
        for rel in es.relations:
            if (rel.type == "attached" and rel.b.get("entity") == es.self_id
                    and rel.b.get("link", "gripper") in (self.arm.geometry.gripper, "gripper")):
                return es.find(rel.a["entity"])
        return None

    @staticmethod
    def _sigma_xy(ent: Entity) -> float:
        cov = (ent.pose.unc or {}).get("cov")
        if not cov:
            return 0.0
        return math.sqrt((cov[0] + cov[7]) / 2)

    @staticmethod
    def _affords(ent: Entity, name: str) -> bool:
        return any(a.value == name for a in ent.rigid.links[0].affordances)

    @staticmethod
    def _screw_holes(ent: Entity) -> list[dict]:
        """``{id, p, n?, through?}`` screw-hole markers on ``ent``'s first link, from affordances."""
        out = []
        if _assembly_enabled():
            for aff in ent.rigid.links[0].affordances:
                value = aff.value
                if isinstance(value, dict) and "screw-hole" in value:
                    hole = value["screw-hole"]
                    out.append({**hole, "id": str(hole["id"]), "p": [float(v) for v in hole["p"][:3]],
                                "source": aff.src or "unknown",
                                "frame": hole.get("frame", "entity" if aff.src == "observed" else "unregistered")})
        else:
            for aff in ent.rigid.links[0].affordances:
                value = aff.value
                if isinstance(value, dict) and "screw-hole" in value:
                    hole = value["screw-hole"]
                    item = {**hole, "id": str(hole["id"]), "p": [float(v) for v in hole["p"][:3]],
                            "source": aff.src or "unknown",
                            "frame": hole.get("frame", "entity" if aff.src == "observed" else "unregistered")}
                    if hole.get("n") is not None:
                        item["n"] = [float(v) for v in hole["n"][:3]]
                    else:
                        item.pop("n", None)
                    if hole.get("through"):
                        item["through"] = True
                    else:
                        item.pop("through", None)
                    out.append(item)
        return out

    @staticmethod
    def _hole_flat_xy(ent: Entity, hole: dict) -> list[float]:
        """Hole centre projected into the entity's horizontal (yaw) frame using its full orientation.

        Body-frame ``p.xy`` is wrong once a part is tipped (a side mount's local y becomes world
        up); rotating ``p`` by the pose quaternion and un-yawing keeps a lying part's mounts at
        their true planar coordinates, and equals ``p.xy`` for an upright part."""
        from steward.math3d import quat_rotate, yaw_from_quat
        q = ent.pose.value["q"]
        w = quat_rotate(q, [float(hole["p"][0]), float(hole["p"][1]), float(hole["p"][2])])
        yaw = yaw_from_quat(q)
        c, s = math.cos(-yaw), math.sin(-yaw)
        return [c * w[0] - s * w[1], s * w[0] + c * w[1]]

    if not _assembly_enabled():
        @staticmethod
        def _hole_up_dot(ent: Entity, hole: dict) -> float:
            """World-up component of a hole's outward normal (1 = faces straight up)."""
            from steward.math3d import quat_rotate
            n = hole.get("n") or [0.0, 0.0, 1.0]
            return float(quat_rotate(ent.pose.value["q"], n)[2])

        @staticmethod
        def _hole_access_up_dot(ent: Entity, hole: dict) -> float:
            """How insertable the hole is from above: signed upDot, or |upDot| when ``through``."""
            d = Esim._hole_up_dot(ent, hole)
            return abs(d) if hole.get("through") else d

        @staticmethod
        def _side_mounted_holes(holes: list[dict]) -> list[dict]:
            """Holes whose body normals are mostly horizontal (side mounts, not top/bottom)."""
            out = []
            for hole in holes:
                n = hole.get("n") or [0.0, 0.0, 1.0]
                if abs(float(n[2])) < 0.5:
                    out.append(hole)
            return out

        @staticmethod
        def _entity_tip_roll(ent: Entity) -> float:
            """Tip about body +x encoded in ``ent``'s pose (0 = upright)."""
            from steward.math3d import tip_roll_from_quat
            return tip_roll_from_quat(ent.pose.value["q"])

        @staticmethod
        def _hole_up_dot_at_tip(ent: Entity, hole: dict, tip_roll: float) -> float:
            """World-up component of ``hole``'s normal if ``ent`` kept its yaw but used ``tip_roll``."""
            from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul, quat_rotate, yaw_from_quat
            yaw = yaw_from_quat(ent.pose.value["q"])
            q = quat_from_yaw(yaw)
            if abs(tip_roll) > 0.05:
                q = quat_mul(q, quat_from_axis_angle([1.0, 0.0, 0.0], tip_roll))
            n = hole.get("n") or [0.0, 0.0, 1.0]
            return float(quat_rotate(q, n)[2])

        @staticmethod
        def _hole_access_up_dot_at_tip(ent: Entity, hole: dict, tip_roll: float) -> float:
            """Insertability from above after ``tip_roll``; |upDot| when the hole is through."""
            d = Esim._hole_up_dot_at_tip(ent, hole, tip_roll)
            return abs(d) if hole.get("through") else d

        def _ensure_side_holes_face_up_on_place(self, held: Entity, params: dict,
                                               place_roll: float | None) -> tuple[float | None, list[str]]:
            """For parts with side-mounted screw holes, require (or auto-apply) a tip so holes face up.

            Placing a car body flat leaves wheel mounts on the sides; top-down assembly needs a side up.
            If ``roll`` is omitted, chooses ±π/2 that maximises upward facing. If ``roll`` is set but
            still leaves holes facing sideways, raises :class:`PredictionError`.

            :returns: ``(place_roll, issues)`` — possibly an auto-chosen roll and a note for the receipt.
            """
            side = self._side_mounted_holes(self._screw_holes(held))
            if not side:
                return place_roll, []
            tip = float(place_roll) if place_roll is not None else self._entity_tip_roll(held)
            if params.get("flip"):
                tip = tip + math.pi  # upside-down place also flips which face is up
            best = max(self._hole_access_up_dot_at_tip(held, h, tip) for h in side)
            if best >= 0.5:
                return place_roll, []
            if params.get("roll") is not None or params.get("flip"):
                raise PredictionError(
                    f"{held.id} side screw holes would still face sideways after this place "
                    f"(best upDot={best:.2f}); use place roll=±π/2 so a wheel mount faces up, "
                    "then call ego_screw_holes to confirm holesFaceUp")
            # Auto-tip: pick the sign that faces a mount straightest up.
            choice = max((math.pi / 2, -math.pi / 2),
                         key=lambda r: max(self._hole_access_up_dot_at_tip(held, h, r) for h in side))
            return choice, [f"auto roll={choice:.3f} so {held.id} side screw holes face up"]

        def _mate_with_holes_face_up(self, es: SceneState, category: str) -> Entity | None:
            """A part of ``category`` that already has at least one screw hole facing up, or None."""
            for ent in es.entities:
                if ent.role == "self" or ent.category.value != category:
                    continue
                holes = self._screw_holes(ent)
                if holes and max(self._hole_access_up_dot(ent, h) for h in holes) >= 0.5:
                    return ent
            return None

        def _screw_head_in_gripper(self, es: SceneState, held: Entity) -> list[float]:
            """Unit body +z (head axis) of ``held`` in the current gripper frame."""
            from steward.math3d import quat_conj, quat_mul, quat_rotate
            held_q = quat_mul(quat_conj(self._gripper_quat(es)), held.pose.value["q"])
            return quat_rotate(held_q, [0.0, 0.0, 1.0])

        def _ensure_screw_tip_down_into_hole(self, es: SceneState, held: Entity, support: Entity, params: dict,
                                            place_roll: float | None) -> tuple[float | None, list[str]]:
            """Inserting a ``toy_screw`` into a hub or ``screw_board`` needs tip-down (head up).

            Explicit ``flip`` is refused. Allowed rolls: ±π/2 (stand a sideways screw whose shaft
            crosses the gripper) and ±π (invert a head-down screw). If ``roll`` is omitted, chooses
            the wrist roll from the head axis in the gripper frame — tipRoll alone is not enough,
            because roll about the reach only tips gripper ±y.

            ``car_wheel`` hubs are through-holes: either face works when the axis is vertical.
            """
            if held.category.value != "toy_screw" or support.category.value not in ("car_wheel", "screw_board"):
                return place_roll, []
            if params.get("flip"):
                raise PredictionError(
                    f"do not flip the screw into {support.id}: insert tip-down with the axis vertical "
                    "(use roll=π only when the held screw is already head-down)")
            holes = self._screw_holes(support)
            if holes and max(self._hole_access_up_dot(support, h) for h in holes) < 0.5:
                if support.category.value == "car_wheel":
                    raise PredictionError(
                        f"wheel hub axis on {support.id} is not vertical; lay the wheel flat "
                        "(through-hole — either face is fine), then insert the screw tip-down")
                raise PredictionError(
                    f"screw holes on {support.id} do not face up; keep the board flat, then insert tip-down")
            head_up = self._screw_head_up_dot(held)
            if place_roll is not None:
                mag = abs(place_roll)
                if mag <= 0.35:
                    return place_roll, []
                if abs(mag - math.pi) <= 0.35:
                    return place_roll, []
                if abs(mag - math.pi / 2) <= 0.35:
                    hx, hy, _hz = self._screw_head_in_gripper(es, held)
                    if abs(hy) < 0.5 or abs(hy) < abs(hx) - 1e-9:
                        raise PredictionError(
                            f"{held.id} shaft lies along the gripper reach (headGrip=[{hx:.2f}, {hy:.2f}]); "
                            "roll=±π/2 only spins it. Place and pick the screw upright, or pick so the "
                            "shaft crosses the fingers, then insert again")
                    return place_roll, []
                raise PredictionError(
                    f"screw must seat tip-down (head up); use roll=±π/2 to stand a sideways screw, "
                    f"roll=±π to invert a head-down one, or omit roll (got {place_roll:.2f})")
            # Already tip-down / head up.
            if head_up >= 0.7:
                return None, []
            # Head down / tip up: half turn about the arm so the tip points into the hole.
            if head_up <= -0.7:
                return math.pi, ["auto roll=π so head-down screw inverts tip-down into the hole"]
            # Sideways: wrist roll tips gripper ±y toward ±Z. Head along ±y → choose sign so head → +Z.
            hx, hy, _hz = self._screw_head_in_gripper(es, held)
            if abs(hy) >= 0.5 and abs(hy) >= abs(hx) - 1e-9:
                correction = math.copysign(math.pi / 2, hy if abs(hy) > 1e-9 else 1.0)
                return correction, [
                    f"auto roll={correction:.3f} so screw head (along gripper y) points up tip-down "
                    f"into the hole"]
            raise PredictionError(
                f"{held.id} is sideways with its shaft along the gripper reach "
                f"(headGrip=[{hx:.2f}, {hy:.2f}]); wrist roll cannot stand it tip-down. Place it and "
                "pick upright (or pick so the shaft crosses the fingers), then insert_screw_into_hole")

    def _anchor(self, es: SceneState, support: Entity) -> Entity:
        """The floor-standing furniture to dock at for a support: a bowl on a sideboard docks at the
        sideboard; a drawer (raised, held by no surface) docks at its own front."""
        seen, cur = set(), support
        while cur.id not in seen:
            seen.add(cur.id)
            _, bottom, _ = entity_box(cur)
            below = self._support_of(es, cur)
            if bottom < self.config.floor_furniture_height or below is None:
                return cur
            cur = below
        return support

    def _contents(self, es: SceneState, holder: Entity, exclude: str | None = None) -> list[Entity]:
        out = []
        for rel in es.relations:
            if rel.type == "supported-by" and rel.b.get("entity") == holder.id and rel.a["entity"] != exclude:
                ent = es.find(rel.a["entity"])
                if ent is not None:
                    out.append(ent)
        return out

    @staticmethod
    def _relation_confidence(es: SceneState, inner: str, holder: str) -> float:
        """How sure the estimator is that ``inner`` rests in or on ``holder`` (1.0 when unstated)."""
        for rel in es.relations:
            if rel.type == "supported-by" and rel.a.get("entity") == inner and rel.b.get("entity") == holder:
                return float(rel.confidence if rel.confidence is not None else 1.0)
        return 1.0

    def _covering(self, es: SceneState, target: Entity) -> list[str]:
        """Objects closing ``target`` from above (a lid on a box), judged by geometry: their base is
        level with its top and their footprint, overlapping it, is at least half as large (smaller
        objects seen near the rim lie in it)."""
        tbox, _, top = entity_box(target)
        out = []
        for ent in es.entities:
            if ent.id in (target.id, es.self_id) or ent.role == "environment":
                continue
            box, bottom, _ = entity_box(ent)
            if top - 0.015 <= bottom <= top + 0.03 and rects_overlap(box, tbox) \
                    and box.hx * box.hy >= 0.5 * tbox.hx * tbox.hy:
                out.append(ent.id)
        return out

    def _front(self, es: SceneState, ent: Entity) -> Box2D:
        """The entity's footprint with +x pointing out of its front (the face looking into the room)."""
        boxes = [entity_box(e)[0] for e in es.entities if e.id != es.self_id]
        return front_box(entity_box(ent)[0], room_centre(boxes))

    def _drawer_furniture(self, es: SceneState, drawer: Entity) -> Entity | None:
        """The sideboard or cabinet the drawer sits in, or None when it is still an orphan box."""
        centre = entity_box(drawer)[0]
        found, best = None, math.inf
        for ent in es.entities:
            if ent.category.value not in ("sideboard", "cabinet"):
                continue
            box = entity_box(ent)[0]
            if not box.contains(centre.cx, centre.cy, inflate=0.20):
                continue
            gap = math.hypot(box.cx - centre.cx, box.cy - centre.cy)
            if gap < best:
                found, best = ent, gap
        return found

    def _drawer_mouth_clear(self, es: SceneState, drawer: Entity) -> set[str]:
        """Ids whose floor footprint may cover an open drawer mouth.

        Place docks at the pulled-out front as the working edge. The host sideboard or cabinet box
        often still covers that mouth in the estimate, so the dock footprint ignores it while
        navigation keeps routing around it.
        """
        clear = {drawer.id}
        host = self._drawer_furniture(es, drawer)
        if host is not None:
            clear.add(host.id)
        return clear

    def _opening(self, es: SceneState, drawer: Entity) -> float:
        """How far ``drawer`` sticks out of its host, for place/open planning.

        Geometric protrusion alone reads 0 cm when the host box is missing or mis-seated. A drawer
        the robot pulled open carries ``state_vars.pulledOpen`` from the estimator; floor the
        opening to :attr:`EsimConfig.drawer_pull` until a push clears that flag.
        """
        furniture = [entity_box(e)[0] for e in es.entities
                     if e.id not in (drawer.id, es.self_id) and self._affords(e, "support-surface")]
        geometric = protrusion(self._front(es, drawer), furniture)
        flag = drawer.state_vars.get("pulledOpen")
        if flag is not None and flag.value:
            return max(geometric, self.config.drawer_pull)
        return geometric

    def _support_of(self, es: SceneState, ent: Entity) -> Entity | None:
        for rel in es.relations:
            if rel.type == "supported-by" and rel.a.get("entity") == ent.id:
                return es.find(rel.b["entity"])
        return None

    def _receipt(self, es: SceneState, skill: str, params: dict, risk: float, issues: list[str], plan: dict,
                 feasible: bool = True) -> dict:
        warnings = list(plan.get('targetEvidence', {}).get('warnings', []))
        requested = {params.get(k) for k in ('target', 'body', 'part', 'on')}
        for entity in es.entities:
            orientation = entity.state_vars.get('orientation')
            info = (orientation.value or {}) if orientation else {}
            registration = info.get('holeRegistration') or {}
            warnings.extend(dict(w, entity=entity.id) for w in registration.get('warnings', []))
            holes = self._screw_holes(entity)
            if any(h.get('frame') != 'entity' for h in holes):
                warnings.append(dict(reason='unregistered_interface', entity=entity.id, featureCount=len(holes)))
            if info.get('posture', {}).get('status') == 'inconsistent':
                warnings.append(dict(reason='suspect_posture', entity=entity.id,
                    posture=info['posture'], extentXM=entity_box(entity)[0].hx*2))
            if entity.id in requested and entity.pose.t is not None and es.stamp-entity.pose.t > 20:
                warnings.append(dict(reason='stale_pose_estimate', entity=entity.id, ageS=es.stamp-entity.pose.t))
            if entity.id in requested and not (entity.pose.t is not None and es.stamp - entity.pose.t > 20):
                from steward.ego import observation_meta as _om
                _ok, _why = _om.gate(_om.entity_meta(entity), es.stamp, max_age_s=20.)
                if not _ok:
                    warnings.append(dict(reason='observation_rejected', entity=entity.id, detail=_why))
        return {
            "id": f"rcpt-{next(self._ids)}",
            "skill": skill,
            "params": params,
            "esVersion": es.version,
            "createdAt": es.stamp,
            "expiresAt": es.stamp + self.config.receipt_ttl,
            "risk": round(float(min(1.0, max(0.0, risk))), 4),
            "feasible": feasible,
            "issues": issues,
            "warnings": warnings,
            "plan": plan,
        }

    # -------------------------------------------------------------- approach
    def _approach(self, es: SceneState, support: Entity,
                  target_xy: tuple[float, float] | Callable[[float], tuple[float, float]], height: float,
                  exclude: set[str], load: Entity | None = None,
                  heading_issue: Callable[[float], str | None] | None = None,
                  heading_cost: Callable[[float], float] | None = None,
                  pitches: Sequence[float | None] = (0.0,), lifts: Sequence[float] | None = None,
                  wrist: Callable[[float], tuple[float, float]] | None = None,
                  approach_path: Callable[[float, float, float, float], bool] | None = None,
                  require_tilt: bool = False,
                  dock_clear: set[str] | None = None,
                  mouth_only: bool = False, oblique: bool = False) -> dict:
        """Choose the support side to dock at; return path, dock pose and reach, or raise.

        ``target_xy`` is where the gripper goes, or a function of the docked base heading giving it
        (a held object taken off-centre hangs off the gripper in a direction that turns with the
        base). With ``load`` (a floor-standing object about to be picked) a side is only accepted
        when the robot can still turn at the pre-dock pose while carrying the load in front of it,
        so a pick never leaves the robot boxed in. ``heading_issue`` rejects a side by the base
        heading docked there (a wrist turn beyond its travel), with the reason it returns.
        ``heading_cost`` soft-ranks otherwise feasible sides (lower is better; added as metres to
        path length). The arm must hold its gripper there at one of ``pitches`` (tried in order;
        None: the least tilt the arm needs there), moving it through the heights ``lifts`` in turn
        (default: ``height`` alone) without turning over; a pitch other than 0 is returned as
        ``wristPitch``. ``wrist`` supplies tool yaw and roll for each dock heading.
        ``approach_path`` checks the motion to that heading and reach via a candidate retracted
        reach, from the held posture. ``dock_clear`` are extra ids ignored only for dock and
        pre-dock footprint and turning (navigation still routes around them). ``mouth_only`` docks
        only at the room-facing face of ``support`` (an open drawer mouth), using that face as the
        working edge. ``oblique`` also tries headings turned off each side normal by the wrist-yaw
        slack, docking where that heading meets the support edge.
        """
        if self.config.fixed_root:
            return self._approach_in_place(es, target_xy, height, heading_issue, pitches, lifts, wrist,
                                           approach_path, require_tilt)
        if mouth_only:
            sbox = self._front(es, support)
            side_normals = ((1.0, 0.0),)
        else:
            sbox, _, _ = entity_box(support)
            side_normals = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        rx, ry, _ = self._robot_xy_yaw(es)
        c, s = math.cos(sbox.yaw), math.sin(sbox.yaw)
        candidates = []
        normals = list(side_normals)
        if oblique:
            # Spend a small part of the joint travel in the base heading, while
            # preserving the object's exact target yaw and position.
            slack = max(math.pi-self.arm.geometry.wrist_yaw_max, self.config.wrist_check_step)
            normals += [(math.cos(math.atan2(n[1],n[0])+d), math.sin(math.atan2(n[1],n[0])+d))
                        for n in list(normals) for d in (-slack, slack)]
        for normal in normals:
            heading = math.atan2(-(s * normal[0] + c * normal[1]), -(c * normal[0] - s * normal[1]))
            txy = target_xy(heading) if callable(target_xy) else target_xy
            dx, dy = txy[0] - sbox.cx, txy[1] - sbox.cy
            tx, ty = c * dx + s * dy, -s * dx + c * dy
            if not oblique:
                if normal[0]:
                    candidates.append(((normal[0] * sbox.hx, ty), normal, sbox.hx - normal[0] * tx, txy))
                else:
                    candidates.append(((tx, normal[1] * sbox.hy), normal, sbox.hy - normal[1] * ty, txy))
                continue
            distances = [(math.copysign(h,n)-v)/n for h,n,v in
                         zip((sbox.hx,sbox.hy),normal,(tx,ty)) if abs(n)>1e-9]
            depth = min(distances)
            edge = (tx+normal[0]*depth,ty+normal[1]*depth)
            candidates.append((edge,normal,depth,txy))
        target_xy = candidates[0][3]
        cfg = self.config
        clear = exclude | (dock_clear or set())
        obstacles_nav = self._floor_obstacles(es, exclude)
        obstacles_dock = self._floor_obstacles(es, clear)
        # A floor-standing load stays an obstacle for the path to it (only its own back-out ignores it).
        loaded = self._floor_obstacles(es, exclude - {load.id}) if load is not None else None
        if loaded is not None:
            obstacles_nav, load_free = loaded, obstacles_nav
            obstacles_dock = self._floor_obstacles(es, (exclude - {load.id}) | (dock_clear or set()))
        carry = self._carry(es)
        grid = build_grid(obstacles_nav, self._sweep(carry) + cfg.nav_margin, [(rx, ry), target_xy])
        best, reasons = None, []
        if not (self.lift_min <= height <= self.lift_max):
            raise PredictionError(f"height {height:.2f} m is outside the lift range [{self.lift_min}, {self.lift_max}]")
        for edge, normal, depth, _ in candidates:
            # A target nearer the edge than the arm's shortest reach is worked from farther back.
            standoff = max(self.front + cfg.dock_gap, self.reach_min + self.tool_offset - depth)
            reach = standoff + depth - self.tool_offset
            if not (self.reach_min <= reach <= self.reach_max):
                reasons.append(f"side {normal}: reach {reach:.2f} m out of range")
                continue
            nx, ny = c * normal[0] - s * normal[1], s * normal[0] + c * normal[1]
            yaw = math.atan2(-ny, -nx)
            # The arm works on its own line, ``lateral`` left of the base centre: the base stands
            # that far to the right of the target.
            ex = sbox.cx + c * edge[0] - s * edge[1] + math.sin(yaw) * self.lateral
            ey = sbox.cy + s * edge[0] + c * edge[1] - math.cos(yaw) * self.lateral
            issue = heading_issue(yaw) if heading_issue is not None else None
            if issue:
                reasons.append(f"side {normal}: {issue}")
                continue
            # Where the nearest dock pose collides, stand farther back and reach further.
            while True:
                dock = (ex + nx * standoff, ey + ny * standoff)
                blocked = self._footprint_blocked(obstacles_dock, dock, yaw, carry)
                farther = standoff + cfg.dock_backoff_step
                if not blocked or farther + depth - self.tool_offset > self.reach_max:
                    break
                standoff, reach = farther, farther + depth - self.tool_offset
            predock = (dock[0] + nx * cfg.predock_backoff, dock[1] + ny * cfg.predock_backoff)
            if blocked:
                reasons.append(f"side {normal}: dock pose collides with {blocked}")
                continue
            wrist_yaw, wrist_roll = wrist(yaw) if wrist is not None else (0.0, 0.0)
            # Deep-drawer docks must leave the tool-down envelope with enough tilt: stretch until
            # pitch_for ≥ min_tilt and ``reachable`` accepts the posture (pitch_for alone can land
            # on a limit-packed joint2 that the servo never holds).
            if require_tilt and any(p is None or (p is not None and p > 0.0) for p in pitches):
                min_tilt = cfg.min_require_tilt
                # Cap near 0.50 m: deeper docks often cannot close at the object height.
                tilt_reach_cap = min(self.reach_max, 0.50)
                while reach < tilt_reach_cap:
                    trial = self.arm.pitch_for(height, reach, wrist_yaw, wrist_roll)
                    if (trial is not None and trial >= min_tilt
                            and self.arm.reachable(height, reach, wrist_yaw, wrist_roll, trial)):
                        break
                    farther = standoff + cfg.dock_backoff_step
                    new_reach = farther + depth - self.tool_offset
                    if new_reach > tilt_reach_cap:
                        break
                    new_trial = self.arm.pitch_for(height, new_reach, wrist_yaw, wrist_roll)
                    if (new_trial is None
                            or not self.arm.reachable(height, new_reach, wrist_yaw, wrist_roll, new_trial)):
                        break
                    standoff, reach = farther, new_reach
                    dock = (ex + nx * standoff, ey + ny * standoff)
                    if self._footprint_blocked(obstacles_dock, dock, yaw, carry):
                        break
                    predock = (dock[0] + nx * cfg.predock_backoff, dock[1] + ny * cfg.predock_backoff)
            pitch = self._grasp_pitch(reach, height, lifts or [height], pitches, wrist_yaw, wrist_roll)
            # ``_grasp_pitch`` may still pick the shallow least tilt; bump to a decisive one the
            # stretched dock was sized for, otherwise the servo parks on a neighbouring posture.
            if require_tilt and pitch is not None and pitch < cfg.min_require_tilt:
                lifts_here = lifts or [height]
                for candidate in (cfg.min_require_tilt, 0.45, 0.55, self.arm.geometry.wrist_pitch_max):
                    if candidate > pitch and self._holds_there(
                            reach, height, lifts_here, candidate, cfg.dock_reach_margin, wrist_yaw, wrist_roll):
                        pitch = candidate
                        break
            if pitch is None:
                reasons.append(f"side {normal}: the arm cannot hold its gripper {reach:.2f} m out at {height:.2f} m "
                               f"(yaw {wrist_yaw:.2f}, roll {wrist_roll:.2f})")
                continue
            accept = (lambda near: approach_path(yaw, reach, near, pitch)) if approach_path is not None else None
            retract = (self._retract_reach(reach, (lifts or [height])[-1], pitch, wrist_yaw, wrist_roll, accept)
                       if pitch or approach_path is not None else None)
            if (pitch or approach_path is not None) and retract is None:
                reasons.append(f"side {normal}: no continuous arm approach and retraction at yaw {wrist_yaw:.2f}, "
                               f"roll {wrist_roll:.2f}, pitch {pitch:.2f}; try another placement or heading")
                continue
            ryaw = self._robot_xy_yaw(es)[2]
            reuse_dock = (abs(wrap_angle(ryaw-yaw)) < .02
                and math.hypot(dock[0]-rx, dock[1]-ry) <= cfg.predock_backoff
                and all(self._footprint_blocked(obstacles_dock,
                    (rx+(dock[0]-rx)*t, ry+(dock[1]-ry)*t), yaw, carry) is None
                    for t in np.linspace(0., 1., max(2, math.ceil(math.hypot(dock[0]-rx,dock[1]-ry)/.01)+1))))
            blocked = None if reuse_dock else self._turn_blocked(obstacles_dock, predock, self._sweep(carry))
            if blocked:
                reasons.append(f"side {normal}: no room to turn at the pre-dock pose ({blocked})")
                continue
            retreat = None
            if load is not None:
                lbox, _, _ = entity_box(load)
                # The load already stands where it is: check the back-out with its physical size (the ES
                # box carries a 2-sigma margin) less a small tolerance for sliding past a neighbour.
                sigma = self._sigma_xy(load)
                # Sliding past a neighbour may use a small tolerance; the turning room must be judged
                # with the same box the carry predictions will use after the grasp.
                slide = (self.tool_offset + reach, self.lateral, lbox.yaw - yaw, max(lbox.hx - sigma - 0.02, 0.05),
                         max(lbox.hy - sigma - 0.02, 0.05))
                turn = (self.tool_offset + reach, self.lateral, lbox.yaw - yaw, max(lbox.hx - sigma, 0.05),
                        max(lbox.hy - sigma, 0.05))
                retreat = self._retreat(load_free, dock, (nx, ny), yaw, slide, cfg.predock_backoff, turn)
                if retreat is None:
                    reasons.append(f"side {normal}: carrying {load.id} from here the robot could not back out to "
                                   "a spot with room to turn")
                    continue
            path = [[rx,ry]] if reuse_dock else self._navigation_path(es, obstacles_nav, predock, carry, grid)
            if path is None:
                reasons.append(f"side {normal}: no collision-free path to the pre-dock pose")
                continue
            length = path_length(path)
            # Soft heading preference (e.g. screwdriver broadside) — never rejects a sole feasible side.
            # ``heading_cost`` is already scaled in metres of equivalent path (screwdriver end-on ≈ 10 m).
            rank = length + (float(heading_cost(yaw)) if heading_cost is not None else 0.0)
            if best is None or rank < best["rank"]:
                best = {"path": [list(p) for p in path], "predock": list(predock), "dock": list(dock), "yaw": yaw,
                        "reach": reach, "pathLength": length, "rank": rank}
                if pitch:
                    best["wristPitch"] = pitch
                if retract is not None:
                    best["retractReach"] = retract
                if len(path) > 1:
                    # Standing at the pre-dock pose already, there is no path to keep clear.
                    best["clearance"] = path_clearance(path, obstacles_nav)
                if retreat is not None:
                    best["retreat"] = list(retreat)
        if best is None:
            hint = self._boxed_in(es, obstacles_nav, carry)
            raise PredictionError("no feasible approach: " + "; ".join(reasons) + (f"; {hint}" if hint else ""))
        return best

    def _approach_in_place(self, es: SceneState, target_xy, height: float, heading_issue, pitches, lifts, wrist,
                           approach_path, require_tilt: bool, carry_floor: float | None = None) -> dict:
        """``_approach`` for a fixed root: the dock is where the robot stands, the heading puts the arm's line
        through the gripper's target, and the reach is the distance along that line. No path, pre-dock or retreat."""
        cfg = self.config
        rx, ry, ryaw = self._robot_xy_yaw(es)
        if cfg.fixed_heading:
            return self._approach_on_line(es, target_xy, height, heading_issue, pitches, lifts, wrist,
                                          approach_path, require_tilt, carry_floor)
        heading = ryaw
        for _ in range(4):  # a held load off-centre moves its target with the heading
            txy = target_xy(heading) if callable(target_xy) else target_xy
            dx, dy = txy[0] - rx, txy[1] - ry
            dist = math.hypot(dx, dy)
            if dist <= abs(self.lateral):
                raise PredictionError(f"the target is {dist:.2f} m from the robot's turning axis, nearer than the "
                                      f"arm's line ({abs(self.lateral):.2f} m aside)")
            heading = wrap_angle(math.atan2(dy, dx) - math.asin(self.lateral / dist))
        return self._approach_from_here(es, heading, math.sqrt(dist * dist - self.lateral * self.lateral)
                                        - self.tool_offset, height, heading_issue, pitches, lifts, wrist,
                                        approach_path, require_tilt, carry_floor)

    def _approach_on_line(self, es: SceneState, target_xy, height: float, heading_issue, pitches, lifts, wrist,
                          approach_path, require_tilt: bool, carry_floor: float | None = None) -> dict:
        """``_approach_in_place`` for a root that cannot turn either (``fixed_heading``): the arm's line is the one
        the robot stands with, so the target must lie on it (within ``capture_radius``); the reach is the distance
        along it."""
        rx, ry, ryaw = self._robot_xy_yaw(es)
        txy = target_xy(ryaw) if callable(target_xy) else target_xy
        dx, dy = txy[0] - rx, txy[1] - ry
        ahead = dx * math.cos(ryaw) + dy * math.sin(ryaw)
        off = -dx * math.sin(ryaw) + dy * math.cos(ryaw) - self.lateral
        if abs(off) > self.config.capture_radius:
            side = "left" if off > 0 else "right"
            raise PredictionError(f"this robot cannot move or turn its base, and the target is {abs(off):.2f} m "
                                  f"{side} of this arm's line (the gripper captures {self.config.capture_radius:.2f} m); "
                                  "try the other arm, or report it out of reach")
        return self._approach_from_here(es, ryaw, ahead - self.tool_offset, height, heading_issue, pitches, lifts,
                                        wrist, approach_path, require_tilt, carry_floor)

    def _approach_from_here(self, es: SceneState, yaw: float, reach: float, height: float, heading_issue, pitches,
                            lifts, wrist, approach_path, require_tilt: bool, carry_floor: float | None) -> dict:
        """The in-place approach at heading ``yaw`` and arm ``reach``: checks, grasp pitch, retraction, plan."""
        cfg = self.config
        rx, ry, _ = self._robot_xy_yaw(es)
        if not (self.lift_min <= height <= self.lift_max):
            raise PredictionError(f"height {height:.2f} m is outside the lift range [{self.lift_min}, {self.lift_max}]")
        if not (self.reach_min <= reach <= self.reach_max):
            raise PredictionError(f"the robot does not move its base, and the target is {reach:.2f} m out along "
                                  f"the arm, outside its reach [{self.reach_min:.2f}, {self.reach_max:.2f}] m")
        issue = heading_issue(yaw) if heading_issue is not None else None
        if issue:
            raise PredictionError(f"the robot does not move its base, and from here {issue}")
        wrist_yaw, wrist_roll = wrist(yaw) if wrist is not None else (0.0, 0.0)
        here = lifts or [height]
        pitch = self._grasp_pitch(reach, height, here, pitches, wrist_yaw, wrist_roll)
        if require_tilt and pitch is not None and pitch < cfg.min_require_tilt:
            for candidate in (cfg.min_require_tilt, 0.45, 0.55, self.arm.geometry.wrist_pitch_max):
                if candidate > pitch and self._holds_there(
                        reach, height, here, candidate, cfg.dock_reach_margin, wrist_yaw, wrist_roll):
                    pitch = candidate
                    break
        if pitch is None:
            raise PredictionError(f"the robot does not move its base, and the arm cannot hold its gripper "
                                  f"{reach:.2f} m out at {height:.2f} m (yaw {wrist_yaw:.2f}, roll {wrist_roll:.2f})")
        accept = (lambda near: approach_path(yaw, reach, near, pitch)) if approach_path is not None else None
        retract = (self._retract_reach(reach, here[-1], pitch, wrist_yaw, wrist_roll, accept)
                   if pitch or approach_path is not None else None)
        if (pitch or approach_path is not None) and retract is None:
            raise PredictionError(f"no continuous arm approach and retraction at yaw {wrist_yaw:.2f}, roll "
                                  f"{wrist_roll:.2f}, pitch {pitch:.2f}")
        best = {"path": [[rx, ry]], "predock": [rx, ry], "dock": [rx, ry], "yaw": yaw, "reach": reach,
                "pathLength": 0.0, "rank": 0.0}
        if pitch:
            best["wristPitch"] = pitch
        if retract is not None:
            best["retractReach"] = retract
        return best

    def _retract_reach(self, reach: float, lift: float, pitch: float, yaw: float = 0.0, roll: float = 0.0,
                       accept: Callable[[float], bool] | None = None) -> float | None:
        """The nearest checked retracted reach at ``lift`` and tool yaw, roll and pitch. The search
        stops at ``retract_floor`` or the arm's minimum reach, and may keep ``reach`` unchanged;
        None when no continuous retraction and optional approach ``accept`` are feasible."""
        cfg = self.config
        near = min(reach, max(cfg.retract_floor, self.reach_min))
        while near <= reach:
            steps = max(1, math.ceil((reach - near) / cfg.lift_check_step))
            if self.arm.reachable_path([{"lift": lift, "reach": reach - (reach - near) * k / steps,
                                         "wrist_yaw": yaw, "wrist_roll": roll, "wrist_pitch": pitch}
                                        for k in range(steps + 1)]) and (accept is None or accept(near)):
                return near
            if near == reach:
                break
            near = min(reach, near + cfg.retract_step)
        return None

    def _grasp_pitch(self, reach: float, height: float, lifts: Sequence[float],
                     candidates: Sequence[float | None], yaw: float = 0.0, roll: float = 0.0) -> float | None:
        """The first tool tilt of ``candidates`` (None: the least the arm needs there) at which
        :meth:`_holds_there`; best one that also holds the gripper as far off as a dock lands."""
        for margin in (self.config.dock_reach_margin, 0.0):
            for wanted in candidates:
                if wanted is None:
                    # Cover a dock that lands short or long: take the most tilt needed across the
                    # margin band so a centimetre of base error does not outrun the planned pitch.
                    needed = [self.arm.pitch_for(height, reach + d, yaw, roll)
                              for d in (-margin, 0.0, margin, margin + 0.02) if reach + d > 0]
                    usable = [p for p in needed if p is not None]
                    pitch = max(usable) if usable else None
                else:
                    pitch = wanted
                if pitch is not None and self._holds_there(reach, height, lifts, pitch, margin, yaw, roll):
                    return pitch
        return None

    def _holds_there(self, reach: float, height: float, lifts: Sequence[float], pitch: float, margin: float,
                     yaw: float = 0.0, roll: float = 0.0) -> bool:
        """Whether the arm, its tool tilted ``pitch``, moves its gripper through ``lifts`` at ``reach``
        without turning over, and holds it at ``height`` ``margin`` nearer and farther too."""
        # Include the exact reach: ±margin alone can accept a posture whose centre sits in an IK hole.
        return (all(self.arm.reachable(height, r, yaw, roll, pitch)
                    for r in {reach - margin, reach, reach + margin} if r > 0)
                and self.arm.reachable_path([{"lift": h, "reach": reach, "wrist_pitch": pitch,
                                             "wrist_yaw": yaw, "wrist_roll": roll} for h in self._lift_steps(lifts)]))

    def _lift_steps(self, lifts: Sequence[float]) -> list[float]:
        """The heights ``lifts`` in turn, with steps of at most ``lift_check_step`` between them."""
        out = [lifts[0]]
        for h in lifts[1:]:
            n = max(1, math.ceil(abs(h - out[-1]) / self.config.lift_check_step))
            out += [out[-1] + (h - out[-1]) * k / n for k in range(1, n + 1)]
        return out

    @staticmethod
    def _edge_facing(offset: tuple[float, float]) -> Callable[[float], str | None] | None:
        """For an edge grasp (``offset`` from the object's centre), a ``heading_issue`` refusing the
        sides that edge does not face: taken by the edge nearest it, the object hangs ahead of the
        gripper and can be set down or poured deeper than the arm reaches, while one taken by a
        side edge hangs beside it. Used with ``edge_grasp_first`` (an arm of short reach)."""
        if not any(offset):
            return None
        length = math.hypot(*offset)

        def issue(heading: float) -> str | None:
            facing = -(math.cos(heading) * offset[0] + math.sin(heading) * offset[1]) / length
            return None if facing > math.cos(math.pi / 4) else "the edge taken does not face this side"
        return issue

    def _grasp_points(self, es: SceneState, target: Entity, tp: list[float]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Where a pick may close on ``target``: ``(xy, offset from its centre)``, its centre first,
        then -- for an object ``edge_grasp_min_m`` or larger -- the middle of each side,
        ``edge_grasp_inset`` inside its extent, the side nearest the robot first; with
        ``edge_grasp_first`` the sides come before the centre. A pourable container (an open box,
        carried with what lies in it) is taken by its rim only, whatever its size: closing over its
        middle the fingers meet its contents."""
        cfg = self.config
        points = [((tp[0], tp[1]), (0.0, 0.0))]
        box, _, _ = entity_box(target)
        pourable = self._affords(target, "pourable")
        if 2 * max(box.hx, box.hy) < cfg.edge_grasp_min_m and not pourable:
            return points
        rx, ry, _ = self._robot_xy_yaw(es)
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        edges = []
        for lx, ly in ((box.hx, 0.0), (-box.hx, 0.0), (0.0, box.hy), (0.0, -box.hy)):
            scale = max(math.hypot(lx, ly) - cfg.edge_grasp_inset, 0.0) / math.hypot(lx, ly)
            dx, dy = (c * lx - s * ly) * scale, (s * lx + c * ly) * scale
            edges.append(((tp[0] + dx, tp[1] + dy), (dx, dy)))
        edges.sort(key=lambda e: math.hypot(e[0][0] - rx, e[0][1] - ry))
        if pourable:
            return edges
        return edges + points if cfg.edge_grasp_first else points + edges

    def _turn_blocked(self, obstacles: list[Box2D], xy: tuple[float, float], radius: float | None = None) -> str | None:
        """The robot turns in place at the pre-dock pose, sweeping its circumscribed circle (or the
        larger circle swept by an object it carries low)."""
        r = self.radius if radius is None else radius
        for box in obstacles:
            if box.distance(xy[0], xy[1]) < r + self.config.nav_margin:
                self._blockers.add(box.id)
                return box.id
        return None

    def _footprint_blocked(self, obstacles: list[Box2D], xy: tuple[float, float], yaw: float,
                           carry: tuple | None = None) -> str | None:
        c, s = math.cos(yaw), math.sin(yaw)
        me = Box2D("robot", xy[0] + c * self.foot_dx - s * self.foot_dy, xy[1] + s * self.foot_dx + c * self.foot_dy,
                   yaw, self.half_x + 0.01, self.half_y + 0.01)
        held = self._carried_box(carry, xy, yaw) if carry is not None else None
        for box in obstacles:
            if rects_overlap(me, box) or (held is not None and rects_overlap(held, box)):
                self._blockers.add(box.id)
                return box.id
        return None

    # ---------------------------------------------------------------- blockers
    def _describe_blockers(self, es: SceneState) -> list[dict]:
        """Entities that made the prediction infeasible. Floor-standing graspable ones (a chair) are
        movable and come with parking spots out of everyone's way; other things lying on the floor
        are reported as blockers only (a flat thing there may be a mat read as tableware)."""
        held = self._held(es)
        out = []
        for eid in sorted(self._blockers):
            ent = es.find(eid)
            if ent is None or ent.role == "environment" or ent.id == es.self_id:
                continue
            _, bottom, _ = entity_box(ent)
            movable = (self._affords(ent, "graspable") and self._affords(ent, "floor-standing") and bottom < FLOOR_LYING_M
                       and (held is None or held.id != ent.id))
            out.append({"id": ent.id, "category": ent.category.value, "movable": movable,
                        "parkAt": self._parking_spots(es, ent) if movable else []})
        return out

    def _parking_spots(self, es: SceneState, obj: Entity, count: int = 4) -> list[list[float]]:
        """Free floor spots for a movable object: inside the room, at least ``park_keep_clear`` from
        furniture (the robot needs that room to work there), preferring spots along a wall."""
        cfg = self.config
        walls = [entity_box(e)[0] for e in es.entities if e.role == "environment"]
        if not walls:
            return []
        x_lo, x_hi = min(w.cx for w in walls) + 0.06, max(w.cx for w in walls) - 0.06
        y_lo, y_hi = min(w.cy for w in walls) + 0.06, max(w.cy for w in walls) - 0.06
        box, _, _ = entity_box(obj)
        shrink = self._sigma_xy(obj)
        hx, hy = max(box.hx - shrink, 0.05), max(box.hy - shrink, 0.05)
        reach = math.hypot(hx, hy)
        others = []
        for ent in es.entities:
            if ent.id in (obj.id, es.self_id) or ent.role == "environment" or ent.existence < 0.3:
                continue
            ebox, bottom, _ = entity_box(ent)
            if bottom < cfg.floor_furniture_height:
                furniture = self._affords(ent, "support-surface") or self._affords(ent, "pullable")
                others.append((ebox, cfg.park_keep_clear if furniture else 0.3))
        candidates = []
        for x in np.arange(x_lo + reach + 0.05, x_hi - reach - 0.05 + 1e-9, 0.1):
            for y in np.arange(y_lo + reach + 0.05, y_hi - reach - 0.05 + 1e-9, 0.1):
                if all(o.distance(x, y) - reach >= clear for o, clear in others):
                    wall = min(x - x_lo, x_hi - x, y - y_lo, y_hi - y) - reach
                    near = math.hypot(x - box.cx, y - box.cy)
                    candidates.append((wall + 0.1 * near, float(x), float(y)))
        spots: list[list[float]] = []
        for _, x, y in sorted(candidates):
            if all(math.hypot(x - sx, y - sy) >= cfg.park_spacing for sx, sy in spots):
                spots.append([round(x, 2), round(y, 2)])
            if len(spots) == count:
                break
        return spots

    # ---------------------------------------------------------------- carrying
    def _held_relative(self, es: SceneState) -> tuple | None:
        """Held object's footprint in the robot frame: (x, y, yaw, half x, half y)."""
        held = self._held(es)
        if held is None:
            return None
        box, _, _ = entity_box(held)
        rx, ry, ryaw = self._robot_xy_yaw(es)
        dx, dy = box.cx - rx, box.cy - ry
        c, s = math.cos(-ryaw), math.sin(-ryaw)
        return (c * dx - s * dy, s * dx + c * dy, box.yaw - ryaw, box.hx, box.hy)

    def _hold_dz(self, es: SceneState, held: Entity) -> float:
        """How far above the held object's centre the gripper holds it (a box taken by its rim): the
        gripper goes that much higher for the object to land where it is set down."""
        lift = self._arm_joints(es).get("lift")
        return 0.0 if lift is None else float(lift) - float(held.pose.value["p"][2])

    def _carry(self, es: SceneState) -> tuple | None:
        """The held object's footprint when it is carried low enough to hit floor obstacles (a chair
        lifted a few centimetres); objects carried above furniture height are ignored."""
        held = self._held(es)
        if held is None or entity_box(held)[1] >= self.config.floor_furniture_height:
            return None
        return self._held_relative(es)

    def _retreat(self, obstacles: list[Box2D], start: tuple[float, float], direction: tuple[float, float],
                 yaw: float, carry: tuple | None, min_d: float, turn_carry: tuple | None = None) -> tuple[float, float] | None:
        """Nearest point at least ``min_d`` along ``direction`` (heading unchanged) that the robot can
        reach in a straight line with its load and where it has room to turn with it (judged with
        ``turn_carry`` when given)."""
        sweep = self._sweep(turn_carry or carry)
        d = 0.0
        while d <= self.config.carry_retreat_max + 1e-9:
            xy = (start[0] + direction[0] * d, start[1] + direction[1] * d)
            if self._footprint_blocked(obstacles, xy, yaw, carry):
                return None
            if d >= min_d and self._turn_blocked(obstacles, xy, sweep) is None:
                return xy
            d += 0.05
        return None

    def _navigation_path(self, es, obstacles, goal, carry=None, grid=None):
        rx, ry, yaw = self._robot_xy_yaw(es)
        radius = self._sweep(carry)
        if grid is None:
            grid = build_grid(obstacles, radius+self.config.nav_margin, [(rx, ry), goal])
        if self._turn_blocked(obstacles, (rx, ry), radius) is None:
            return astar(grid, (rx, ry), goal, start_clear=0.)
        if _assembly_enabled():
            from steward.ego import navigation_escape
            exit_point = escape_prefix(obstacles, (rx, ry), yaw,
                (self.half_x+.01, self.half_y+.01), offset=(self.foot_dx, self.foot_dy),
                carry_box=(lambda xy: self._carried_box(carry, xy, yaw)) if carry is not None else None,
                turn_radius=radius, margin=self.config.nav_margin+grid.res,
                max_distance=self.config.carry_retreat_max,
                max_overlap=float('inf') if navigation_escape.ENABLED else .05)
        else:
            exit_point = escape_prefix(obstacles, (rx, ry), yaw,
                (self.half_x+.01, self.half_y+.01), offset=(self.foot_dx, self.foot_dy),
                carry_box=(lambda xy: self._carried_box(carry, xy, yaw)) if carry is not None else None,
                turn_radius=radius, margin=self.config.nav_margin+grid.res,
                max_distance=self.config.carry_retreat_max)
        tail = astar(grid, tuple(exit_point[:2]), goal, start_clear=0.) if exit_point is not None else None
        if tail is None:
            # No fixed-heading escape, e.g. the carried load still overhangs the table it was lifted
            # from by more than the shallow-overlap bound. Plan as before: free the cells at the start.
            return astar(grid, (rx, ry), goal)
        # A third value specifies fixed yaw for this translation only. It survives
        # receipt serialization; the executor must not turn before this waypoint.
        return [[rx, ry], exit_point] + tail[1:]

    def _boxed_in(self, es: SceneState, obstacles: list[Box2D], carry: tuple | None) -> str | None:
        """When a carried load leaves no room to turn where the robot stands, say how to get out:
        put the load down where it is, or, where it would then trap the base, on a surface."""
        if carry is None:
            return None
        rx, ry, ryaw = self._robot_xy_yaw(es)
        blocked = self._turn_blocked(obstacles, (rx, ry), self._sweep(carry))
        if blocked is None:
            return None
        held = self._held(es)
        box, _, _ = entity_box(held)
        _, trapped = self._put_down_here(es, held, obstacles)
        if trapped:
            return (f"carrying {held.id} the robot has no room to turn here ({blocked}), and putting it down here "
                    f"would trap the base ({trapped}); set it on a surface within reach with place on=<surface id>")
        return (f"carrying {held.id} the robot has no room to turn here ({blocked}); put it down where it is with "
                f"place at=[{box.cx:.2f}, {box.cy:.2f}] yaw={box.yaw:.2f}, then move without it")

    def _release_reach(self, es: SceneState, held: Entity, rel: tuple) -> tuple[tuple, float | None]:
        """The held footprint (robot frame) and wrist reach for setting ``held`` down on the floor.
        An object that overhangs the base while carried would land on it, so the arm extends until
        the object clears the front of the base, within its travel; the reach is None when the arm
        stays as it is (the object already clears the base, the base drives over it, or the arm
        cannot extend that far, which the release check then reports)."""
        lx, ly, dyaw, hx, hy = rel
        _, bottom, top = entity_box(held)
        along = abs(math.cos(dyaw)) * hx + abs(math.sin(dyaw)) * hy
        extend = self.front + 0.02 + along - lx
        now = self._arm_joints(es).get("reach")
        if top - bottom <= self.ground_clearance or extend <= 0 or now is None or now + extend > self.reach_max:
            return rel, None
        return (lx + extend, ly, dyaw, hx, hy), now + extend

    def _put_down_here(self, es: SceneState, held: Entity, obstacles: list[Box2D]) -> tuple[dict, str | None]:
        """Plan setting ``held`` down on the floor where it is now: the base backs off straight by
        as much as the arm extends (see ``_release_reach``), so the object lands below where it is
        held. Returns the plan's dock, pre-dock (the retreat after release) and reach, or the
        reason it cannot be done."""
        rel = self._held_relative(es)
        rx, ry, ryaw = self._robot_xy_yaw(es)
        box, _, _ = entity_box(held)
        extended, reach = self._release_reach(es, held, rel)
        back = (-math.cos(ryaw), -math.sin(ryaw))
        shift = extended[0] - rel[0]
        dock = (rx + back[0] * shift, ry + back[1] * shift)
        placed = Box2D(held.id, box.cx, box.cy, box.yaw, box.hx, box.hy)
        landing = next((o.id for o in obstacles if rects_overlap(placed, o)), None)
        if landing:
            return {}, f"{held.id} would land against {landing}"
        hit = self._footprint_blocked(obstacles, dock, ryaw, rel) if shift > 0 else None
        if hit:
            return {}, f"backing off {shift:.2f} m to extend the arm would hit {hit}"
        trapped = self._release_blocked(obstacles, held, (box.cx, box.cy), box.yaw, dock, ryaw)
        if trapped:
            return {}, trapped
        retreat = self._retreat(obstacles + [placed], dock, back, ryaw, None, self.config.predock_backoff)
        here = {"dock": list(dock), "predock": list(retreat)}
        return (here | {"reach": reach}) if reach is not None else here, None

    def _release_blocked(self, obstacles: list[Box2D], held: Entity, xy: tuple[float, float], yaw: float,
                         dock: tuple[float, float], dock_yaw: float) -> str | None:
        """Why the robot, standing at ``dock``, could not drive away after setting ``held`` down on
        the floor at ``xy`` and heading ``yaw``, or None. A carried object may overhang the base; on
        the floor it must lie clear of the base, and the robot must back out to room to turn."""
        box, bottom, top = entity_box(held)
        if top - bottom <= self.ground_clearance:
            return None
        placed = Box2D(held.id, xy[0], xy[1], yaw, box.hx, box.hy)
        if self._footprint_blocked([placed], dock, dock_yaw):
            return f"{held.id} would lie under the robot's base"
        back = (-math.cos(dock_yaw), -math.sin(dock_yaw))
        if self._retreat(obstacles + [placed], dock, back, dock_yaw, None, self.config.predock_backoff) is None:
            return f"with {held.id} down there the robot could not back out to room to turn"
        return None

    @staticmethod
    def _carried_box(carry: tuple, xy: tuple[float, float], yaw: float) -> Box2D:
        lx, ly, dyaw, hx, hy = carry
        c, s = math.cos(yaw), math.sin(yaw)
        return Box2D("carried", xy[0] + c * lx - s * ly, xy[1] + s * lx + c * ly, yaw + dyaw, hx, hy)

    def _sweep(self, carry: tuple | None) -> float:
        """Radius of the circle the robot sweeps when turning in place, including a carried object."""
        if carry is None:
            return self.radius
        lx, ly, dyaw, hx, hy = carry
        c, s = math.cos(dyaw), math.sin(dyaw)
        far = max(math.hypot(lx + c * sx * hx - s * sy * hy, ly + s * sx * hx + c * sy * hy)
                  for sx in (-1, 1) for sy in (-1, 1))
        return max(self.radius, far)

    # ----------------------------------------------------------------- skills
    def predict(self, es: SceneState, skill: str, params: dict) -> dict:
        self._blockers = set()
        if _assembly_enabled():
            try:
                from steward.ego import placement_support_margin
                protected = placement_support_margin.guard(placement_support_margin.scene_records(es), skill, params)
                if protected and skill != 'flip_assembly':
                    receipt = self._receipt(es, skill, params, 0., [protected['guidance']], {}, feasible=False)
                    receipt.update(protected)
                    return receipt
                if skill == '_assembly_observe':
                    from steward.ego.assembly_session import current
                    if current() is None or es.find(params.get('body')) is None:
                        raise PredictionError('assembly observation needs an active bound session')
                    return self._receipt(es, skill, params, 0., [], dict(params))
                if skill == '_inhand_view':
                    from steward.ego.inhand import predict
                    return predict(self, es, params)
                if skill == '_pivot_align':
                    from steward.ego.fasten_align import push_plan
                    return push_plan(self, es, params)
                if skill == '_simple_driver':
                    from steward.ego.fasten_simple import driver_stroke
                    return driver_stroke(self, es, params)
                if skill in ('seat_screw', 'drive_screw', 'fasten_onto', 'flip_assembly', 'regrasp_upright', '_fastener_contact', '_fastener_reset', '_stage_screw', '_upright_tool'):
                    from steward.ego.fasten_plan import predict, contact, reset_tool
                    if skill == '_fastener_reset':
                        return reset_tool(self, es, params)
                    return contact(self, es, params) if skill in ('_fastener_contact', '_stage_screw', '_upright_tool') else predict(self, es, skill, params)
                if skill == "assemble_onto":
                    return self._predict_assemble_onto(es, params)
                if skill == "navigate":
                    return self._predict_navigate(es, params)
                if skill == "pick":
                    return self._predict_pick(es, params)
                if skill == "place":
                    return self._predict_place(es, params)
                if skill in ("open", "close"):
                    return self._predict_drawer(es, skill, params)
                if skill == "pour":
                    return self._predict_pour(es, params)
                if skill == "wipe":
                    from steward.ego.wiping import predict

                    return predict(self, es, params)
                from steward.ego.skill_catalog import ESIM_SKILLS
                raise PredictionError(f"unknown skill {skill!r}; known: {', '.join(ESIM_SKILLS)}")
            except PredictionError as exc:
                blockers = self._describe_blockers(es)
                issues = [str(exc)] + [
                    f"{b['id']} ({b['category']}) is in the way and can be moved: pick it, put it down out of the way "
                    f"(for example place at={b['parkAt'][0]}), then predict again"
                    for b in blockers if b["movable"] and b["parkAt"]]
                receipt = self._receipt(es, skill, params, 1.0, issues, {}, feasible=False)
                receipt["blockers"] = blockers
                return receipt
        else:
            try:
                if skill == '_simple_driver':
                    from steward.ego.fasten_simple import driver_stroke
                    return driver_stroke(self, es, params)
                if skill == "drive_screw" and self._is_held_driver_drive(es, params):
                    return self._predict_drive_screw(es, params)
                if skill in ('seat_screw', 'drive_screw', 'fasten_onto', 'flip_assembly', 'regrasp_upright', '_fastener_contact', '_fastener_reset', '_stage_screw', '_upright_tool'):
                    from steward.ego.fasten_plan import predict, contact, reset_tool
                    if skill == '_fastener_reset':
                        return reset_tool(self, es, params)
                    return contact(self, es, params) if skill in ('_fastener_contact', '_stage_screw', '_upright_tool') else predict(self, es, skill, params)
                if skill == "assemble_onto":
                    return self._predict_assemble_onto(es, params)
                if skill == "navigate":
                    return self._predict_navigate(es, params)
                if skill == "pick":
                    return self._predict_pick(es, params)
                if skill == "place":
                    return self._predict_place(es, params)
                if skill in ("open", "close"):
                    return self._predict_drawer(es, skill, params)
                if skill == "pour":
                    return self._predict_pour(es, params)
                if skill == "wipe":
                    from steward.ego.wiping import predict

                    return predict(self, es, params)
                if skill == "tighten":
                    return self._predict_tighten(es, params)
                if skill == "insert_screw_into_hole":
                    return self._predict_insert_screw_into_hole(es, params)
                from steward.ego.skill_catalog import ESIM_SKILLS
                raise PredictionError(f"unknown skill {skill!r}; known: {', '.join(ESIM_SKILLS)}")
            except PredictionError as exc:
                blockers = self._describe_blockers(es)
                issues = [str(exc)] + [
                    f"{b['id']} ({b['category']}) is in the way and can be moved: pick it, put it down out of the way "
                    f"(for example place at={b['parkAt'][0]}), then predict again"
                    for b in blockers if b["movable"] and b["parkAt"]]
                receipt = self._receipt(es, skill, params, 1.0, issues, {}, feasible=False)
                receipt["blockers"] = blockers
                return receipt

    def _predict_assemble_onto(self, es: SceneState, params: dict) -> dict:
        part, body = es.find(str(params.get('part', ''))), es.find(str(params.get('body', '')))
        if part is None or body is None or part is body:
            raise PredictionError(f'assemble_onto needs distinct perceived part and body ids: '
                                  f'part={params.get("part")!r} present={part is not None}; '
                                  f'body={params.get("body")!r} present={body is not None}')
        if self._held(es) is not None:
            raise PredictionError('assemble_onto starts with an empty hand; park the held part first')
        admission_warnings = []
        for obj in (part, body):
            if not self._screw_holes(obj):
                raise PredictionError(f'{obj.id} has no known interface; observe/name it before assembly')
            info = obj.state_vars.get('orientation')
            frozen = (info.value or {}).get('stationaryAssembly', {}) if info else {}
            if frozen.get('status') == 'invalidated':
                admission_warnings.append(dict(reason='stationary_reference_estimated', entity=obj.id))
            if obj is part and frozen:
                raise PredictionError('the loose part cannot be a frozen assembly body')
        body_info = body.state_vars.get('orientation')
        ledger = (body_info.value or {}).get('stationaryAssembly', {}) if body_info else {}
        for installed in ledger.get('parts', []):
            if installed['entity'] == part.id or (installed.get('category') == part.category.value
                    and np.linalg.norm(np.asarray(installed['position'])[:2]-part.pose.value['p'][:2]) < .08):
                raise PredictionError('part is already released at this body; inspect instead of assembling it again')
        anchor = self._anchor(es, body)
        if anchor is body or not self._affords(anchor, 'support-surface'):
            from steward.ego.fasten_plan import support_anchor
            anchor = support_anchor(self, es, body, admission_warnings)
        for obj, selector in ((body, params.get('hole')), (part, params.get('heldHole'))):
            holes = self._screw_holes(obj)
            chosen = self._select_holes(holes, selector, obj.id)
            groups = {h.get('group') for h in chosen if h.get('group')}
            if any(h.get('group') in groups and h not in chosen for h in holes):
                raise PredictionError('assemble_onto requires a complete interface prefix, not one hole of a group')
        source = lambda o: {'id': o.id, 'category': o.category.value, 'position': list(o.pose.value['p'])}
        if _assembly_enabled():
            plan = {'part': part.id, 'body': body.id, 'support': anchor.id,
                    'partSource': source(part), 'bodySource': source(body),
                    **{k: params[k] for k in ('hole', 'heldHole', 'deferVerify', 'closeRelease', 'lowerSeatPlacement') if params.get(k) is not None},
                    'stages': ['observe_multiview', 'freeze', 'pick', 'fit_and_place', 'retreat_verify'],
                    'stagedPrediction': True}
            from steward.ego.fasten_plan import mating_holes
            from steward.ego.assembly_status import require_interface_access
            selected = mating_holes(self, es, plan)
            access = require_interface_access(self, body, {h['id'] for h in selected})
            plan['interfaceAccess'] = access
            if access['status'] != 'estimated_accessible':
                admission_warnings.append(dict(access, reason='interface_face_unresolved'))
        else:
            plan = {'part': part.id, 'body': body.id, 'support': anchor.id,
                    'partSource': source(part), 'bodySource': source(body),
                    **{k: params[k] for k in ('hole', 'heldHole', 'deferVerify', 'closeRelease') if params.get(k) is not None},
                    'stages': ['observe_multiview', 'freeze', 'pick', 'fit_and_place', 'retreat_verify'],
                    'stagedPrediction': True}
        receipt = self._receipt(es, 'assemble_onto', params, .02,
                             ['Staged controller: every motion is freshly predicted and risk-gated before execution; '
                              'later stages may fail. Frozen geometry is a stationary assumption, not fresh verification.'], plan)
        receipt['warnings'].extend(admission_warnings)
        return receipt

    def _predict_navigate(self, es: SceneState, params: dict) -> dict:
        rx, ry, ryaw = self._robot_xy_yaw(es)
        goal = (float(params["x"]), float(params["y"]))
        yaw = float(params.get("yaw", ryaw))
        if self.config.fixed_root:
            if math.hypot(goal[0] - rx, goal[1] - ry) > self.config.fixed_root_tol:
                raise PredictionError("this robot's base is fixed in place: it cannot drive; it only turns its arm "
                                      "about where it stands, and arm skills work from here")
            if self.config.fixed_heading:
                if abs(wrap_angle(yaw - ryaw)) > self.config.fixed_heading_tol:
                    raise PredictionError(FIXED_HEADING_TURN)
                yaw = ryaw
            return self._receipt(es, "navigate", params, 0.02, [],
                                 {"path": [[rx, ry]], "yaw": yaw, "pathLength": 0.0})
        held = self._held(es)
        obstacles = self._floor_obstacles(es, {held.id} if held is not None else set())
        carry = self._carry(es)
        grid = build_grid(obstacles, self._sweep(carry) + self.config.nav_margin, [(rx, ry), goal])
        blocked = self._footprint_blocked(obstacles, goal, yaw, carry)
        if blocked:
            raise PredictionError(f"goal pose collides with {blocked}")
        path = self._navigation_path(es, obstacles, goal, carry, grid)
        if path is None:
            hint = self._boxed_in(es, obstacles, carry)
            raise PredictionError("no collision-free path to the goal" + (f"; {hint}" if hint else ""))
        clearance = path_clearance(path, obstacles) if len(path) > 1 else math.inf
        issues, risk = [], 0.02
        if clearance < self._sweep(carry) + 0.05:
            issues.append(f"path passes within {clearance:.2f} m of an obstacle")
            risk = 0.2
        plan = {"path": [list(p) for p in path], "yaw": yaw, "pathLength": path_length(path)}
        if held is not None and self._affords(held, "pourable"):
            plan["gentle"] = True  # a container with its contents: driven fast, they slide out
        if _assembly_enabled():
            receipt = self._receipt(es, "navigate", params, risk, issues, plan)
            from steward.ego.navigation_escape import goal_evidence
            evidence = goal_evidence(es, goal, self._sweep(carry)+self.config.nav_margin)
            if evidence:
                plan['navigationEvidence'] = evidence
                if evidence['status'] == 'unknown':
                    receipt['warnings'].append(evidence)
            return receipt
        else:
            return self._receipt(es, "navigate", params, risk, issues, plan)

    def _floor_obstacles(self, es: SceneState, exclude: set[str]) -> list[Box2D]:
        return floor_obstacles(es, exclude, floor_obstacle_height=self.config.floor_obstacle_height,
                               ground_clearance=self.ground_clearance)

    def _predict_pick(self, es: SceneState, params: dict) -> dict:
        target = es.find(params.get("target", ""))
        if target is None:
            raise PredictionError(f"unknown target {params.get('target')!r}")
        if self._held(es) is not None:
            raise PredictionError("the gripper is already holding an object")
        # Parts that seat onto side-mounted holes must wait until a mate lies with holes facing up.
        if not _assembly_enabled():
            mate_of = {"car_wheel": "car_body"}.get(target.category.value)
            if mate_of is not None and self._mate_with_holes_face_up(es, mate_of) is None:
                raise PredictionError(
                    f"do not pick {target.id} yet: no {mate_of} has screw holes facing up; "
                    f"place the {mate_of} with roll=±π/2 (or let place auto-tip it), call ego_screw_holes "
                    f"until holesFaceUp, then pick the wheel")
        assembly_grip = None
        if params.get('assemblyGrip'):
            from copy import deepcopy
            info = target.state_vars.get('orientation')
            ledger = (info.value or {}).get('stationaryAssembly', {}) if info else {}
            ref = ledger.get('reference')
            if ref:
                assembly_grip = ref
                target = deepcopy(target)
                target.pose.value = dict(p=list(ref['position']), q=quat_from_yaw(ref['yaw']))
                if 'graspHeightM' in ref:
                    target.pose.value['p'][2] = ref['graspHeightM']
                target.rigid.links[0].geometry['collision'][0]['size'] = list(ref['size'])
        tbox, target_bottom, _ = entity_box(target)
        tableware_sized = max(tbox.hx, tbox.hy) * 2 < self.config.graspable_max_m and target_bottom > 0.3
        miscategorised = not self._affords(target, "graspable")
        if miscategorised and not tableware_sized:
            raise PredictionError(f"{target.id} ({target.category.value}) is not graspable")
        if target.existence < self.config.min_target_existence:
            # A grasp verifies its position, not its existence: closing on a phantom costs a dock,
            # a retreat and a belief that is now wrong about holding something. Re-observe first.
            raise PredictionError(f"{target.existence:.2f} existence probability is too low to pick {target.id} "
                                  f"(under {self.config.min_target_existence:.2f}); observe it again first, "
                                  "then predict the pick anew")
        support = self._support_of(es, target)
        # Upstream's floor rules: a small object off the floor is lifted clear of the base and
        # carried like one off a table; a large one (a chair) stays low in front of the robot.
        # The fork's rule stands on top of them: with no known support the pick is weighed, not
        # refused -- refusing kept the robot circling the table for hours.
        target_box, target_bottom, target_top = entity_box(target)
        on_floor = support is None and target_bottom < FLOOR_LYING_M
        blind = support is None and not on_floor
        carried_low = on_floor and 2 * max(target_box.hx, target_box.hy) > self.config.floor_lift_max_m
        tp = list(target.pose.value["p"])
        if on_floor:
            # Resting on the floor, its base is at floor level whatever the noisy height estimate says.
            tp[2] = max((target_top - target_bottom) / 2, self.lift_min)
        elif support is not None and self._affords(support, "support-surface") and not (assembly_grip and 'graspHeightM' in assembly_grip):
            # Resting on a surface, its centre is near the top plus half its height: a grasp closed
            # below that presses into the surface; a noisy ES centre well above it closes in air.
            surface_lift = entity_box(support)[2] + (target_top - target_bottom) / 2
            tp[2] = min(max(tp[2], surface_lift), surface_lift + 0.03)
        if _assembly_enabled():
            from steward.ego import axial_release
            axial_grip = axial_release.pinch(target, es.stamp) if params.get('axialFastener') else None
            if axial_grip:
                tp = axial_grip['point']
        contents = self._contents(es, target)
        if self._affords(target, "pourable"):
            covering = self._covering(es, target)
            if covering:
                raise PredictionError(f"{', '.join(covering)} lies on top of {target.id}; take it off first")
        elif contents and self._affords(target, "receptacle"):
            raise PredictionError(f"{target.id} holds {', '.join(e.id for e in contents)}; take those out first")
        if carried_low:
            carry_lift = tp[2] + self.config.floor_carry_lift
        elif on_floor:
            carry_lift = self.config.floor_furniture_height + 0.10
        else:
            carry_lift = tp[2] + 0.10
        over = None
        if support is not None and not on_floor:
            rim = entity_box(support)[2]
            if rim > tp[2]:  # it lies inside its support, below the walls
                over = min(self.lift_max, rim + self.config.rim_clearance)
                carry_lift = max(carry_lift, rim + (target_top - target_bottom) / 2 + self.config.rim_clearance)
        carry_lift = min(self.lift_max, carry_lift)
        if params.get("flip") and self.config.flip_in_air:
            # Carrying a most-tilted grasp below the tilted-carry floor with a short reach has no USD IK.
            carry_lift = min(self.lift_max, max(carry_lift, self.config.tilted_carry_floor))
        anchor = target if (on_floor or blind) else self._anchor(es, support)
        # Tilted most, the wrist tips a container farthest; anything else is taken with the least tilt,
        # or tilted most where the least does not also hold a dock that lands short or long.
        # Taken to be turned over (``flip``) by an arm that does so in the air, it is tilted most.
        most = self.arm.geometry.wrist_pitch_max
        if params.get("flip") and self.config.flip_in_air:
            pitches = [most]
        elif self._affords(target, "pourable"):
            pitches = [most, None]
        else:
            # Drawer picks use ``require_tilt`` so the least pitch is still positive; most-tilt at the
            # low close height is often outside the USD envelope (needs ~0.70 m+ at 0.50 m reach).
            pitches = [None, most] if most > 0 else [None]
        driver_heading = None
        if params.get('prepareDriver') or params.get('prepareUpright'):
            from steward.ego.fasten_plan import driver_grasp_heading
            driver_heading = driver_grasp_heading(self, es, target, most)
            pitches = [most]
        if params.get('topGrasp'):
            pitches = [0.]
        grasp_wrist = None
        if _assembly_enabled():
            if axial_grip:
                angle = axial_release.grasp_heading(self.arm, axial_grip['axis'])
                if angle is not None:
                    axial_grip['worldHeading'] = angle
                    def grasp_wrist(heading):
                        return min((wrap_angle(angle-heading+k*math.pi) for k in (-1,0,1)), key=abs), 0.
                    def driver_heading(heading):
                        return None if abs(grasp_wrist(heading)[0]) <= self.arm.geometry.wrist_yaw_max else 'axial pinch wrist yaw unreachable'
                    pitches = [0.]
            if params.get('preparePowered'):
                from steward.ego.fasten_driver import grasp_wrist as powered_wrist
                grasp_wrist, driver_heading = powered_wrist(self, es, target, most)
                pitches = [most]
        assembly_points = None
        if _assembly_enabled():
            local_sections = []
            if assembly_grip:
                opening = self.arm.geometry.jaw_opening
                if opening is not None and 2*min(target_box.hx,target_box.hy) >= opening:
                    sections = assembly_grip.get('localGraspSections') or {}
                    if (sections.get('source') == 'pregrasp_rgbd_sections'
                            and sections.get('envelopeSizeM') == list(assembly_grip['size'])
                            and sections.get('referencePositionM') == list(assembly_grip['position'])
                            and sections.get('referenceYawRad') == assembly_grip['yaw']
                            and sections.get('openingM') == opening
                            and abs(sections.get('graspHeightM', -math.inf)-tp[2]) < .003):
                        local_sections = [c for c in sections.get('candidates', [])
                            if 0 <= es.stamp-c['observedAt'] <= 20
                            and c['observedAt'] > assembly_grip.get('ownReleaseAt', -math.inf)
                            and c['widthM']+.006 < opening]
                    # The ideal clamp uses default pinch points without a width refusal.
                angle = assembly_grip['yaw'] + (math.pi/2 if target_box.hy > target_box.hx else 0.)
                def grasp_wrist(heading):
                    candidates = [wrap_angle(angle-heading+k*math.pi) for k in (-1,0,1)]
                    return min(candidates, key=abs), 0.
                def driver_heading(heading):
                    return None if abs(grasp_wrist(heading)[0]) <= self.arm.geometry.wrist_yaw_max else 'body pinch wrist yaw unreachable'
                # A middle-quarter pinch clears an overlaid transverse component's root;
                # the short body width, not the merged wing span, goes between the jaws.
                from steward.ego.fasten_release import body_grip_points, loose_components
                assembly_points = ([(c['xy'], c['offset']) for c in local_sections] if local_sections else
                    body_grip_points(assembly_grip, loose_components(es, target.id)))
                from steward.ego.grasp_binding import enabled as binding_enabled
                if binding_enabled() and params.get('excludedGraspPoints'):
                    radius = min(2*min(target_box.hx,target_box.hy), opening or math.inf)/4
                    assembly_points = [(xy,off) for xy,off in assembly_points if not any(
                        np.linalg.norm(np.asarray(xy)-old) <= radius for old in params['excludedGraspPoints'])]
                if not assembly_points:
                    raise PredictionError('no exposed body pinch outside loose component volumes')
                rx,ry,_ = self._robot_xy_yaw(es)
                quarter = max(target_box.hx, target_box.hy)*.5
                from steward.ego.edge_geometry import enabled as contact_window_enabled
                outward = assembly_grip.get('edgeGraspOutward') if contact_window_enabled() else None
                assembly_points.sort(key=lambda v:((float(np.asarray(v[1]) @ np.asarray(outward)[:2]) if outward is not None else 0.),
                    round(abs(math.hypot(*v[1])-quarter), 6), math.hypot(v[0][0]-rx,v[0][1]-ry)))
        else:
            if assembly_grip:
                opening = self.arm.geometry.jaw_opening
                if opening is not None and 2*min(target_box.hx,target_box.hy) >= opening:
                    raise PredictionError('body middle is wider than the gripper opening')
                angle = assembly_grip['yaw'] + (math.pi/2 if target_box.hy > target_box.hx else 0.)
                def grasp_wrist(heading):
                    candidates = [wrap_angle(angle-heading+k*math.pi) for k in (-1,0,1)]
                    return min(candidates, key=abs), 0.
                def driver_heading(heading):
                    return None if abs(grasp_wrist(heading)[0]) <= self.arm.geometry.wrist_yaw_max else 'body pinch wrist yaw unreachable'
                # A middle-quarter pinch clears an overlaid transverse component's root;
                # the short body width, not the merged wing span, goes between the jaws.
                from steward.ego.fasten_release import body_grip_points, loose_components
                assembly_points = body_grip_points(assembly_grip, loose_components(es, target.id))
                if not assembly_points:
                    raise PredictionError('no exposed body pinch outside loose component volumes')
                rx,ry,_ = self._robot_xy_yaw(es)
                quarter = max(target_box.hx, target_box.hy)*.5
                assembly_points.sort(key=lambda v:(round(abs(math.hypot(*v[1])-quarter), 6),
                                                   math.hypot(v[0][0]-rx,v[0][1]-ry)))
        approach, grasp_offset, grasp_z = None, None, tp[2]
        first: PredictionError | None = None
        rim_z = max(tp[2], target_top - self.config.edge_grasp_depth) if self._affords(target, "container") else tp[2]
        # Under the USD mounts a grasp near 0.60 m only reaches ~0.35 m tool-down. Drawer contents
        # close near their true height (raising the close into the elevated floor grasps air) but
        # come in over ``elevated_grasp_floor`` and dock past the tool-down envelope so they tilt.
        floor = self.config.elevated_grasp_floor
        in_drawer = support is not None and support.category.value == "drawer"
        approach_over = None
        if _assembly_enabled():
            from steward.ego import seating_geometry
            stock_clearance = (seating_geometry.pick_clearance(self, es, target, support, tp[2])
                               if params.get('axialFastener') else None)
            for xy, offset in (assembly_points or ([(tp[:2], (0.,0.))] if axial_grip else self._grasp_points(es, target, tp))):
                base_z = rim_z if any(offset) else tp[2]
                if in_drawer and most > 0:
                    # Prefer the object's true height so a short bottle is not grasped in air; raise only
                    # when the chosen dock reach has no close IK (see post-approach bump below).
                    raise_steps = (0.0, 0.03, 0.06, 0.09, 0.12, 0.16)
                    close_floor = base_z
                else:
                    low = base_z < floor + 0.04 and most > 0
                    raise_steps = ((0.12, 0.16, 0.20, 0.24) if low
                                   else ((0.0, 0.04, 0.08, 0.12) if most > 0 else (0.0,)))
                    close_floor = floor if low else 0.0
                if params.get('topGrasp') or assembly_grip or axial_grip:
                    raise_steps = (0.,)
                    close_floor = 0.
                for raise_z in raise_steps:
                    z = min(self.lift_max, max(base_z + raise_z, close_floor))
                    if in_drawer and most > 0:
                        # Stretch/tilt at an elevated approach height: a deep dock at the raw object
                        # height (≈0.63 m) has no USD IK at 0.50 m. Lower to ``z`` after untilting.
                        high = min(self.lift_max, max(z, floor, over or 0.0, 0.70))
                        high = min(high, max(floor + 0.20, z + 0.25, 0.70))
                        carry_for = min(carry_lift, max(floor + 0.20, z + 0.20, high))
                        path_lifts = [high, max(carry_for, high)]
                        dock_h = high
                    else:
                        high = min(self.lift_max, max(over or z, z))
                        if stock_clearance is not None:
                            high = max(high, stock_clearance)
                        carry_for = carry_lift
                        path_lifts = [high, z, max(carry_for, high)]
                        dock_h = z
                    try:
                        approach = self._approach(es, anchor, xy, dock_h,
                                                  {target.id}, load=target if carried_low else None,
                                                  heading_issue=driver_heading or (self._edge_facing(offset) if self.config.edge_grasp_first else None),
                                                  pitches=pitches, wrist=grasp_wrist,
                                                  lifts=path_lifts,
                                                  require_tilt=in_drawer and most > 0)
                    except PredictionError as exc:
                        first = first or exc
                        continue
                    if in_drawer and most > 0:
                        reach_m = float(approach["reach"])
                        # Prefer tool-down at the object's true height: raising the close into air
                        # grasps nothing, and a mild tilt at the dock reach often packs joint2.
                        # Execution creeps in after untilting when closePitch is ~0.
                        close_z = base_z
                        td_close = None
                        for r in (0.40, 0.36, 0.34, 0.32, 0.30, 0.28):
                            if r > reach_m + 1e-9:
                                continue
                            if self.arm.reachable(close_z, r, wrist_pitch=0.0):
                                td_close = r
                                break
                        if td_close is not None:
                            z = close_z
                            approach["closePitch"] = 0.0
                            # Tell execution how far tool-down can go at this close height.
                            approach["closeReach"] = float(td_close)
                            carry_lift = max(carry_for, high)
                        else:
                            close_pf = self.arm.pitch_for(z, reach_m)
                            # Raise the close until this dock reach has a fresh IK solve (pitch_for alone
                            # can land on a limit-packed posture ``reachable`` rejects).
                            while z + 0.02 <= high + 1e-9:
                                if (close_pf is not None
                                        and self.arm.reachable(z, reach_m, wrist_pitch=float(close_pf))):
                                    break
                                z = min(high, z + 0.02)
                                close_pf = self.arm.pitch_for(z, reach_m)
                            if (close_pf is None
                                    or not self.arm.reachable(z, reach_m, wrist_pitch=float(close_pf))):
                                first = first or PredictionError(
                                    f"close cannot hold dock reach {reach_m:.2f} m up to approach {high:.2f} m")
                                approach = None
                                continue
                            approach["closePitch"] = float(close_pf)
                            approach["wristPitch"] = max(float(approach.get("wristPitch") or 0.0),
                                                         float(close_pf))
                            carry_lift = max(carry_for, high)
                    # Drawer closes always keep the elevated approachLift, even when close height rises
                    # near ``high``: execution needs the untilt/creep path for tool-down closes.
                    if in_drawer and most > 0:
                        grasp_offset, grasp_z, approach_over = offset, z, high
                    else:
                        grasp_offset, grasp_z, approach_over = offset, z, (high if high > z + 1e-9 else over)
                    break
                if approach is not None:
                    break
        else:
            for xy, offset in (assembly_points or self._grasp_points(es, target, tp)):
                furniture = (self._drawer_furniture(es, support)
                             if in_drawer and most > 0 and self.config.drawer_entry_pitch > 0 else None)
                covered = furniture is not None and entity_box(furniture)[0].contains(*xy)
                candidate_pitches = [self.config.drawer_entry_pitch] if covered else pitches
                base_z = rim_z if any(offset) else tp[2]
                if in_drawer and most > 0:
                    # Prefer the object's true height so a short bottle is not grasped in air; raise only
                    # when the chosen dock reach has no close IK (see post-approach bump below).
                    raise_steps = (0.0, 0.03, 0.06, 0.09, 0.12, 0.16)
                    close_floor = base_z
                else:
                    low = base_z < floor + 0.04 and most > 0
                    raise_steps = ((0.12, 0.16, 0.20, 0.24) if low
                                   else ((0.0, 0.04, 0.08, 0.12) if most > 0 else (0.0,)))
                    close_floor = floor if low else 0.0
                if params.get('topGrasp') or assembly_grip:
                    raise_steps = (0.,)
                    close_floor = 0.
                for raise_z in raise_steps:
                    z = min(self.lift_max, max(base_z + raise_z, close_floor))
                    if in_drawer and most > 0:
                        # Stretch/tilt at an elevated approach height: a deep dock at the raw object
                        # height (≈0.63 m) has no USD IK at 0.50 m. Lower to ``z`` after untilting.
                        high = min(self.lift_max, max(z, floor, over or 0.0, 0.70))
                        high = min(high, max(floor + 0.20, z + 0.25, 0.70))
                        if covered:
                            high = max(high, self.config.drawer_entry_lift)
                        carry_for = min(carry_lift, max(floor + 0.20, z + 0.20, high))
                        path_lifts = [high, max(carry_for, high)]
                        dock_h = high
                    else:
                        high = min(self.lift_max, max(over or z, z))
                        carry_for = carry_lift
                        path_lifts = [high, z, max(carry_for, high)]
                        dock_h = z
                    try:
                        heading_issue = driver_heading or (self._edge_facing(offset) if self.config.edge_grasp_first else None)
                        if covered:
                            front_heading = self._front(es, furniture).yaw + math.pi
                            base_heading_issue = heading_issue

                            def heading_issue(yaw):
                                reason = base_heading_issue(yaw) if base_heading_issue is not None else None
                                if reason is not None:
                                    return reason
                                return (None if math.cos(yaw - front_heading) >= math.sqrt(.5)
                                        else "drawer entry requires the open front")
                        screw = self._affords(target, "screwdriver") and driver_heading is None
                        heading_cost = self._screwdriver_side_cost(target) if screw else None
                        # Screwdriver: refuse clear end-on docks first so a longer broadside wins; only if
                        # every side is end-on / blocked fall back to soft ranking (drive_screw may still
                        # refuse that grasp — place the shaft across a reachable table edge and re-pick).
                        if screw:
                            prefer_side = self._screwdriver_broadside_issue(target, heading_issue)
                            try:
                                approach = self._approach(
                                    es, anchor, xy, dock_h, {target.id},
                                    load=target if carried_low else None,
                                    heading_issue=prefer_side, heading_cost=heading_cost,
                                    pitches=candidate_pitches, wrist=grasp_wrist, lifts=path_lifts,
                                    require_tilt=in_drawer and most > 0)
                            except PredictionError:
                                approach = self._approach(
                                    es, anchor, xy, dock_h, {target.id},
                                    load=target if carried_low else None,
                                    heading_issue=heading_issue, heading_cost=heading_cost,
                                    pitches=candidate_pitches, wrist=grasp_wrist, lifts=path_lifts,
                                    require_tilt=in_drawer and most > 0)
                        else:
                            approach = self._approach(
                                es, anchor, xy, dock_h, {target.id},
                                load=target if carried_low else None,
                                heading_issue=heading_issue, heading_cost=heading_cost,
                                pitches=candidate_pitches, wrist=grasp_wrist, lifts=path_lifts,
                                require_tilt=in_drawer and most > 0)
                    except PredictionError as exc:
                        first = first or exc
                        continue
                    if in_drawer and most > 0:
                        reach_m = float(approach["reach"])
                        if covered:
                            c, s = math.cos(approach["yaw"]), math.sin(approach["yaw"])
                            heading = np.array([c, s])
                            face = float(np.min(entity_box(furniture)[0].corners() @ heading))
                            depth = float(np.dot(xy, heading)) - face
                            back = max(self.config.drawer_grasp_backoff, depth)
                            close_reach = reach_m - back
                            pitch = self.config.drawer_entry_pitch
                            ceiling = target_top + self.config.edge_grasp_depth
                            entry_floor = self.arm.min_lift_for(close_reach, pitch, lo=base_z, hi=ceiling)
                            if entry_floor is None or not self.arm.reachable(high, close_reach, wrist_pitch=pitch):
                                first = first or PredictionError("the tilted drawer entry is outside the arm workspace")
                                approach = None
                                continue
                            z = max(entry_floor, min(base_z + self.config.drawer_grasp_raise, ceiling))
                            offset = (-back * c, -back * s)
                            entry = max(0.0, self.config.drawer_entry_backoff + depth - back)
                            side = float(np.dot(np.array(support.pose.value["p"][:2]) - np.array(xy), [-s, c]))
                            approach.update(closePitch=pitch, closeReach=close_reach, wristPitch=pitch,
                                            drawerEntry=entry, drawerEntrySide=side,
                                            drawerExit=max(entry, depth + max(target_box.hx, target_box.hy)
                                                           + self.config.edge_grasp_depth))
                            carry_lift = max(carry_for, high)
                            grasp_offset, grasp_z, approach_over = offset, z, high
                            break
                        # Prefer tool-down at the object's true height: raising the close into air
                        # grasps nothing, and a mild tilt at the dock reach often packs joint2.
                        # Execution creeps in after untilting when closePitch is ~0.
                        close_z = base_z
                        td_close = None
                        for r in (0.40, 0.36, 0.34, 0.32, 0.30, 0.28):
                            if r > reach_m + 1e-9:
                                continue
                            if self.arm.reachable(close_z, r, wrist_pitch=0.0):
                                td_close = r
                                break
                        if td_close is not None:
                            z = close_z
                            approach["closePitch"] = 0.0
                            # Tell execution how far tool-down can go at this close height.
                            approach["closeReach"] = float(td_close)
                            carry_lift = max(carry_for, high)
                        else:
                            close_pf = self.arm.pitch_for(z, reach_m)
                            # Raise the close until this dock reach has a fresh IK solve (pitch_for alone
                            # can land on a limit-packed posture ``reachable`` rejects).
                            while z + 0.02 <= high + 1e-9:
                                if (close_pf is not None
                                        and self.arm.reachable(z, reach_m, wrist_pitch=float(close_pf))):
                                    break
                                z = min(high, z + 0.02)
                                close_pf = self.arm.pitch_for(z, reach_m)
                            if (close_pf is None
                                    or not self.arm.reachable(z, reach_m, wrist_pitch=float(close_pf))):
                                first = first or PredictionError(
                                    f"close cannot hold dock reach {reach_m:.2f} m up to approach {high:.2f} m")
                                approach = None
                                continue
                            approach["closePitch"] = float(close_pf)
                            approach["wristPitch"] = max(float(approach.get("wristPitch") or 0.0),
                                                         float(close_pf))
                            carry_lift = max(carry_for, high)
                    # Drawer closes always keep the elevated approachLift, even when close height rises
                    # near ``high``: execution needs the untilt/creep path for tool-down closes.
                    if in_drawer and most > 0:
                        grasp_offset, grasp_z, approach_over = offset, z, high
                    else:
                        grasp_offset, grasp_z, approach_over = offset, z, (high if high > z + 1e-9 else over)
                    break
                if approach is not None:
                    break
        if approach is None:
            raise first
        sigma = math.hypot(self._sigma_xy(target), self._sigma_xy(self._self(es)))
        # Default capture covers Cobot TCP settle noise. Inside a receptacle, a wide close lets
        # the pinch sit on the container wall: ideal grasp then attaches the pourable box instead
        # of the piece (flip picks spilled the whole dog puzzle onto the table).
        r = self.config.capture_radius
        if (support is not None and self._affords(support, "receptacle")
                and not self._affords(target, "pourable")):
            r = min(r, 0.05)
        p_miss = math.exp(-(r * r) / (2 * sigma * sigma)) if sigma > 0 else 0.0
        issues = []
        if p_miss > 0.05:
            issues.append(f"target position uncertainty {sigma * 100:.1f} cm gives {p_miss:.0%} miss probability; "
                          "observe the target more closely first")
        # A grasp verifies its position: closing on nothing costs one retreat, nothing is damaged,
        # and the miss is reported. Existence under ``min_target_existence`` was refused above;
        # what remains of a doubtful target is only half the risk its doubt suggests.
        existence_risk = self.config.phantom_pick_cost * (1.0 - target.existence)
        if 1.0 - target.existence > 0.2:
            issues.append(f"target existence probability is only {target.existence:.2f}")
        blind_risk = 0.0
        if blind:
            blind_risk = self.config.blind_support_risk
            issues.append(f"no support surface is known under {target.id}; lowering to its position blind")
        category_risk = 0.0
        if miscategorised:
            category_risk = self.config.miscategorised_risk
            issues.append(f"{target.id} is read as {target.category.value}, which is not graspable, but is "
                          "tableware-sized and raised; trying the grasp anyway")
        nest_risk = 0.0
        if contents:
            # Something read as inside the target is, with a real segmenter, usually a neighbour
            # whose box overlaps it (three bowls "inside" one bowl is a row of bowls). Lifting a
            # bowl that really holds another spills the inner one, so each claimed content adds
            # risk in proportion to how sure the estimator is -- but it never forbids the pick.
            confidence = max(self._relation_confidence(es, c.id, target.id) for c in contents)
            nest_risk = min(self.config.nesting_risk_cap, self.config.nesting_risk_each * len(contents)) * confidence
            issues.append(f"{target.id} may hold {', '.join(e.id for e in contents)} (confidence {confidence:.2f})")
        risk = 1.0 - (1.0 - p_miss) * (1.0 - existence_risk) * (1.0 - blind_risk) * (1.0 - nest_risk) \
            * (1.0 - category_risk)
        if _assembly_enabled():
            plan = {**approach, "target": target.id, "lift": grasp_z, "targetP": [float(v) for v in tp],
                    "support": "floor" if on_floor else ("unknown" if blind else support.id),
                    "carryLift": carry_lift, "keepReach": carried_low,
                    "captureRadius": r, "inspectHand": bool(params.get("inspectHand")),
                    "gentle": self._affords(target, "pourable")}
            if axial_grip:
                plan.update(axialGrip=axial_grip, protectGraspFrame=True)
                if 'worldHeading' in axial_grip:
                    plan.update(wristYaw=grasp_wrist(approach['yaw'])[0], wristPitch=0.)
            if stock_clearance is not None:
                plan.update(seatingGeometryPickClearance=stock_clearance, protectGraspFrame=True)
                plan['carryLift'] = max(plan['carryLift'], stock_clearance)
        else:
            plan = {**approach, "target": target.id, "lift": grasp_z, "targetP": [float(v) for v in tp],
                    "support": "floor" if on_floor else ("unknown" if blind else support.id),
                    "carryLift": carry_lift, "keepReach": carried_low,
                    "captureRadius": r,
                    "gentle": self._affords(target, "pourable")}
        if params.get('stayNear'):
            plan['stayNear'] = True
        if _assembly_enabled():
            if params.get('preparePowered'):
                plan.update(wristYaw=grasp_wrist(approach['yaw'])[0], wristPitch=most,
                            protectGraspFrame=True, poweredGrip=True, graspSource='shaft_with_wrist_yaw')
            if assembly_grip:
                plan.update(assemblyGrip=True, wristYaw=grasp_wrist(approach['yaw'])[0], protectGraspFrame=True,
                            graspWidthM=2*min(target_box.hx,target_box.hy), graspSource='frozen_body_middle')
                if local_sections:
                    section = next(c for c in local_sections if c['offset'] == grasp_offset)
                    plan.update(graspWidthM=section['widthM'], graspSource='pregrasp_rgbd_section',
                        graspSection=deepcopy(section), graspEnvelopeSizeM=list(assembly_grip['size']),
                        graspIdentityVerified=False)
        else:
            if assembly_grip:
                plan.update(assemblyGrip=True, wristYaw=grasp_wrist(approach['yaw'])[0], protectGraspFrame=True,
                            graspWidthM=2*min(target_box.hx,target_box.hy), graspSource='frozen_body_middle')
        holes = self._screw_holes(target)
        if holes and all(h.get("frame") == "entity" for h in holes):
            plan["protectGraspFrame"] = True
        if approach_over is not None:
            plan["approachLift"] = approach_over
        # Furniture-top picks: skill clamps live lift to this so a high ES centre does not close
        # in air. Always use denser XY/Z probes on a support surface — staged pistols / bottles are
        # often estimated taller than 0.12 m and otherwise keep the sparse probe set (seed2d: first
        # stage pick missed with 7 probes, only later heads used 13).
        if (support is not None and not on_floor and self._affords(support, "support-surface")
                and approach_over is None):
            # +5 cm lets denser downward probes reach below a soft/tall centre (teddy) without
            # letting a wild live estimate climb far above the planned grasp.
            plan["liftMax"] = float(grasp_z) + 0.05
            plan["topGraspProbes"] = True
        if grasp_z > tp[2]:
            plan["graspDz"] = grasp_z - tp[2]  # an edge grasp closes on the rim, above the centre
        if grasp_offset is not None and any(grasp_offset):
            plan["graspOffset"] = list(grasp_offset)
            issues.append(f"{target.id} is taken by its edge, {math.hypot(*grasp_offset):.2f} m from its centre")
        if (params.get("flip") and self.config.flip_in_air) or params.get("prepareDriver"):
            plan["wristPitch"] = self.arm.geometry.wrist_pitch_max
        receipt = self._receipt(es, "pick", params, risk, issues, plan)
        if params.get('prepareDriver'):
            from steward.ego.fasten_plan import tool_estimate
            receipt['warnings'].extend(tool_estimate(target, es.stamp).get('warnings', []))
        return receipt

    def _predict_place(self, es: SceneState, params: dict) -> dict:
        held = self._held(es)
        if held is None:
            raise PredictionError("the gripper is not holding anything")
        support = es.find(params.get("on", "")) if "on" in params else None
        if support is not None and support.category.value == "box":
            if (params.get("hole") is not None or params.get("alignTo") is not None
                    or params.get("alignHoles") is True):
                # A hole-targeted call must never degrade into a silent box placement: say why
                # the target cannot mate instead of seat-and-forget.
                raise PredictionError(
                    f"hole target unavailable: {support.id} is categorized as a box, and box "
                    "placement has no screw-hole mating; re-identify the support (a wheel mount "
                    "lives on a car_body) or drop hole/alignTo for an ordinary box placement")
            from steward.ego.box_placement import predict
            return predict(self, es, params, held, support)
        seat_entry = None
        if _assembly_enabled():
            lower_surface = None
            contact_surface = None
            if params.get('seatBody') and params.get('seatHole'):
                from steward.ego.fasten_plan import seat_target
                from steward.ego.fasten_release import component_support
                seat_entry = seat_target(self, es, dict(body=params['seatBody'],
                    part=params['on'], hole=params['seatHole']))
                if params.get('controlledSeat'):
                    from steward.ego.fasten_seat import surface_target
                    seat_entry = surface_target(es, params['on'], seat_entry)
                elif params.get('lowerSeatSurface'):
                    from steward.ego.fasten_lower import entry_surface
                    seat_entry = entry_surface(es, params['on'], seat_entry)
                if seat_entry.get('componentFrame'):
                    support = component_support(es, seat_entry['componentFrame'])
        else:
            if params.get('seatBody') and params.get('seatHole'):
                from steward.ego.fasten_plan import seat_target
                from steward.ego.fasten_release import component_support
                seat_entry = seat_target(self, es, dict(body=params['seatBody'],
                    part=params['on'], hole=params['seatHole']))
                if seat_entry.get('componentFrame'):
                    support = component_support(es, seat_entry['componentFrame'])
        if support is None and "on" in params:
            raise PredictionError(f"unknown support {params.get('on')!r}")
        if params.get("flip") and params.get("roll") is not None:
            raise PredictionError("place cannot flip and roll at once; flip turns it upside down, roll tips it on its side")
        assembly_placement = None
        if _assembly_enabled():
            assembly_release = None
            from steward.ego import assembly_release_height
            edge_placement = None
        assembly_ignore = set()
        if _assembly_enabled():
            if params.get('assemblyBody') == held.id:
                from copy import deepcopy
                from steward.ego.assembly_motion import local_bounds
                info = held.state_vars.get('orientation')
                ledger = (info.value or {}).get('stationaryAssembly', {}) if info else {}
                if ledger.get('reference'):
                    from steward.ego import placement_body_frame
                    if placement_body_frame.enabled() and params.get('assemblyEdgeNeighbours'):
                        ledger = deepcopy(ledger)
                        ledger['edgeNeighbourSearch'] = True
                    low, high = local_bounds(ledger)
                    from steward.ego.assembly_edge import motion_bounds
                    low, high = motion_bounds(ledger, low, high)
                    assembly_placement = (low, high)
                    if params.get('assemblyEdge'):
                        from steward.ego.assembly_edge import validate
                        from steward.ego.edge_result import final_contact
                        requested_offset = params.get('offset')
                        edge_sigma = self._sigma_xy(support)
                        from steward.ego import placement_support_margin
                        if placement_support_margin.enabled():
                            edge_sigma += self._sigma_xy(self._self(es))
                        if final_contact(ledger.get('edgeGeometry')) and params.get('assemblyEdgeSide') is not None:
                            # Refresh the discrete edge intention in THIS prediction's
                            # scene, so covariance/registration updates cannot stale a grid point.
                            from steward.ego.assembly_edge import candidates
                            side = params['assemblyEdgeSide']
                            rows = [c for c in candidates(ledger, support, edge_sigma)
                                    if [c['edgeAxis'], c['edgeSign']] == side]
                            if not rows:
                                raise PredictionError('no supported edge overhang for the registered protrusions')
                            from steward.ego import placement_body_frame
                            if placement_body_frame.enabled() and ledger.get('edgeCorrectionTarget'):
                                # A recovery may share the centre but have a different yaw.
                                requested_yaw = params.get('yaw', ledger['reference']['yaw'])
                                rows.sort(key=lambda c:abs((c['yaw']-requested_yaw+math.pi)%(2*math.pi)-math.pi))
                                rows = [c for c in rows if abs((c['yaw']-rows[0]['yaw']+math.pi)%(2*math.pi)-math.pi)<1e-6]
                            target = min(rows, key=lambda c:np.linalg.norm(np.asarray(c['offset'])-requested_offset))
                            params = dict(params, offset=target['offset'], yaw=target['yaw'])
                        edge_placement = validate(ledger, support, params.get('offset'), edge_sigma, params.get('yaw'))
                        if edge_placement is not None and final_contact(ledger.get('edgeGeometry')):
                            edge_placement['planningFrame'] = 'current_scene'
                            edge_placement['targetRefreshM'] = float(np.linalg.norm(np.asarray(edge_placement['offset'])-requested_offset))
                        if edge_placement is None:
                            raise PredictionError('no supported edge overhang for the registered protrusions')
                        if self.config.flip_in_air and params.get('flip'):
                            raise PredictionError('edge placement requires a controlled assembly half turn')
                    from steward.ego import placement_body_frame
                    if placement_body_frame.enabled():
                        assembly_ignore.update(placement_body_frame.own_records(es, ledger))
                    assembly_ignore.update(ledger.get('aliases', []))
                    assembly_ignore.update(p['entity'] for p in ledger.get('parts', []))
                    held = deepcopy(held)
                    size = 2*np.maximum(abs(low),abs(high))
                    size[:2] = max(size[:2])  # covers base/wrist yaw changes while docking
                    held.rigid.links[0].geometry['collision'][0]['size'] = size.tolist()
        else:
            if params.get('assemblyBody') == held.id:
                from copy import deepcopy
                from steward.ego.assembly_motion import local_bounds
                info = held.state_vars.get('orientation')
                ledger = (info.value or {}).get('stationaryAssembly', {}) if info else {}
                if ledger.get('reference'):
                    low, high = local_bounds(ledger)
                    assembly_placement = (low, high)
                    assembly_ignore.update(ledger.get('aliases', []))
                    assembly_ignore.update(p['entity'] for p in ledger.get('parts', []))
                    held = deepcopy(held)
                    size = 2*np.maximum(abs(low),abs(high))
                    size[:2] = max(size[:2])  # covers base/wrist yaw changes while docking
                    held.rigid.links[0].geometry['collision'][0]['size'] = size.tolist()
        held_box, hb, ht = entity_box(held)
        held_h = ht - hb
        held_half = max(held_box.hx, held_box.hy)
        place_roll = self._place_roll(params)
        flip_roll = math.pi
        if assembly_placement is not None and params.get('flip') and not self.config.flip_in_air:
            from steward.ego.assembly_motion import half_turn_roll
            try:
                flip_roll = half_turn_roll(self._arm_joints(es).get('wrist_roll', 0.),
                                           self.arm.geometry.wrist_roll_max)
            except ValueError as exc:
                raise PredictionError(str(exc)) from exc
        if not _assembly_enabled():
            tip_issues: list[str] = []
            # Side-mounted hole parts (car body) must end with a mount facing up on a table/floor.
            if support is None or self._affords(support, "support-surface"):
                place_roll, tip_issues = self._ensure_side_holes_face_up_on_place(held, params, place_roll)
                if place_roll is not None and params.get("roll") is None:
                    params = {**params, "roll": place_roll}
        if place_roll is not None and abs(abs(place_roll) - math.pi / 2) <= 0.2:
            # A quarter turn about the arm stands the former horizontal extent up.
            held_h, held_half = 2.0 * held_half, held_h / 2.0
        if support is None and "at" in params:
            if params.get("alignHoles") is not False and (params.get("alignHoles") is True
                    or params.get("alignTo") is not None or params.get("hole") is not None):
                raise PredictionError("[RSI_ALIGN_REQUIRED] floor placement does not support hole alignment; "
                                      "specify an observed support and mate, or use alignHoles=false for ordinary placement")
            return self._predict_floor_place(es, held, params)
        if support is None:
            raise PredictionError(f"unknown support {params.get('on')!r}")
        if support.existence < self.config.min_target_existence:
            # Releasing onto a phantom support drops the load somewhere unplanned; re-observe first.
            raise PredictionError(f"{support.existence:.2f} existence probability is too low to place on {support.id} "
                                  f"(under {self.config.min_target_existence:.2f}); observe it again first, "
                                  "then predict the place anew")
        support_orientation = getattr(support, "state_vars", {}).get("orientation")
        support_posture = ((support_orientation.value or {}).get("posture", {})
                           if support_orientation is not None else {})
        if not _assembly_enabled():
            place_roll, screw_tip_issues = self._ensure_screw_tip_down_into_hole(
                es, held, support, params, place_roll)
            if place_roll is not None and params.get("roll") is None:
                params = {**params, "roll": place_roll}
                if abs(abs(place_roll) - math.pi / 2) <= 0.2:
                    # Quarter-turn stands the screw: extents swap like other tipped places.
                    held_h, held_half = 2.0 * held_half, held_h / 2.0
        mate, aligned_offset, aligned_yaw, align_issues = self._place_hole_align(es, held, support, params)
        if (params.get("alignHoles") is not False
                and (params.get("hole") is not None or params.get("alignTo") is not None
                     or params.get("alignHoles") is True) and aligned_offset is None):
            # A hole-targeted place must either seat the declared interface or say loudly why it
            # cannot: a silent free-place fallback hides the unmet target from the caller.
            raise PredictionError(
                f"[RSI_ALIGN_REQUIRED] hole-targeted place on {support.id} produced no mating fit "
                "(the support carries no usable screw-hole interface); refusing to free-place. "
                "Re-identify the support and observe its holes, or drop hole/alignTo for an "
                "ordinary placement")
        place_params = dict(params)
        # Transport yaw keeps interface parts oriented for later mating on a surface. A receptacle
        # (open drawer, bowl) only needs the object inside; restoring graspWorldYawRad there often
        # demands a near-π wrist turn at the single mouth dock and fails past wrist_yaw_max.
        if (aligned_offset is None and params.get("yaw") is None and self._screw_holes(held)
                and not params.get("flip") and place_roll is None
                and not self._affords(support, "receptacle")):
            orientation = getattr(held, "state_vars", {}).get("orientation")
            before = (orientation.value or {}).get("graspWorldYawRad") if orientation is not None else None
            if before is not None:
                place_params["yaw"] = float(before)
                align_issues.append("[RSI_TRANSPORT_YAW] ordinary placement of an interface part restores "
                                    "its pre-transport estimated heading; this is not hole alignment or "
                                    "observed directed yaw. Explicit yaw overrides this default")
        mating_on = False
        if _assembly_enabled():
            structural = held.category.value != "toy_screw"
            if aligned_offset is not None:
                place_params["offset"] = list(aligned_offset)
                place_params["clearance"] = 0.0
                if aligned_yaw is not None and (structural or place_params.get("yaw") is None or
                        any(issue.startswith("[LEVEL_ALIGNMENT_COMPONENT_HOLES]") for issue in align_issues)):
                    place_params["yaw"] = aligned_yaw
            if self._affords(support, "receptacle"):
                if self._affords(support, "pullable"):
                    spot, area, bottom, issues = self._drawer_spot(es, support, held, held_half)
                else:
                    spot, area, bottom, issues = self._nest_spot(es, support, held, held_half)
                issues = align_issues + issues
                hold_dz = self._hold_dz(es, held)
                surface = bottom
                height = bottom + 0.012 + held_h / 2 + 0.02 + hold_dz
                rim = entity_box(support)[2]
                over = (min(self.lift_max, rim + held_h / 2 + self.config.rim_clearance + hold_dz)
                        if rim > height - hold_dz - held_h / 2 else None)
                sigma = math.hypot(self._sigma_xy(support), self._sigma_xy(self._self(es)))
                clearance = min(area.hx, area.hy) - held_half
                risk = 0.03 if clearance >= 2 * sigma + 0.003 else 0.4
                if risk > 0.1:
                    issues.append(f"only {clearance * 100:.1f} cm of clearance with {sigma * 100:.1f} cm uncertainty")
            elif self._affords(support, "support-surface") or self._screw_holes(support):
                over = None
                # Screw-hole parts that are not furniture: the held piece may hang past them (wing on
                # fuselage). Mark the plan so release only checks the centre, not footprint containment.
                mating_on = bool(self._screw_holes(support) and (
                    not self._affords(support, "support-surface") or self._screw_holes(held)))
                sbox, _, top = entity_box(support)
                assembly = (support_orientation.value or {}).get('assembly') if support_orientation else None
                from steward.ego.assembly_landing import same_destination
                if same_destination(mate, support) and assembly:
                    ref = assembly['reference']
                    top = ref.get('landingTopM', ref['position'][2] + ref['size'][2]/2)
                if params.get('seatBody') and params.get('seatHole'):
                    # The mating crossbar can lie below the part's legs. Use the
                    # selected interface surface, not the global top of its box.
                    from steward.ego.fasten_plan import seat_target
                    entry = seat_entry
                    top = float(entry['point'][2])
                    # Resolve a world target in THIS receipt's support frame. An
                    # offset computed before a perception update can move with a mask.
                    from steward.ego.fasten_simple import offset_on
                    place_params['offset'] = offset_on(support, entry['point'][:2])
                final_yaw = float(place_params["yaw"]) if place_params.get("yaw") is not None else held_box.yaw
                # Mating onto a part that is not furniture: keep the load on its footprint, not inset.
                edge_keep = 0.0 if mating_on or edge_placement is not None else None
                # Flip-in-air releases from higher with a drop: keep ``place_clearance`` from neighbours
                # so the piece does not land on another piece already on the table.
                flip_place = bool(params.get("flip")) and self.config.flip_in_air
                clear = float(place_params.get("clearance",
                                             self.config.place_clearance if flip_place else 0.015))
                spot, issues = self._choose_spot(es, support, sbox, held, held_box, place_params.get("offset"),
                                                 final_yaw, clear, edge_keep=edge_keep,
                                                 ignore_ids=assembly_ignore, flat_ok=assembly_placement is not None)
                if any(issue.startswith('[LEVEL_ALIGNMENT_COMPONENT_HOLES]') for issue in align_issues):
                    from steward.ego.component_registration import planning_registration
                    registered = planning_registration(es, held, support)
                    if registered and np.linalg.norm(np.asarray(spot)-registered['position']) > self.config.hole_fit_tolerance_m:
                        raise PredictionError('obstacle displaced registered component target')
                if edge_placement is not None and not np.allclose(spot, edge_placement['spot'], atol=1e-6):
                    from steward.ego import directed_orientation
                    from steward.ego import placement_body_frame
                    if placement_body_frame.enabled() or not directed_orientation.enabled():
                        raise PredictionError('obstacle moved edge target; overhang must be replanned')
                    # The edge pose is the only pose that lies flat: a neighbour-clearance shift (often
                    # the load's own stale record at the release spot) must not cancel it or its correction.
                    issues = list(issues) + ['edge target kept despite neighbour clearance (unconfirmed)']
                    spot = (float(edge_placement['spot'][0]), float(edge_placement['spot'][1]))
                issues = align_issues + issues
                area = sbox
                if (params.get('closeRelease') or params.get('lowerSeatPlacement')) and seat_entry is None:
                    from steward.ego.fasten_plan import fresh_view
                    from steward.ego.fasten_geometry import surface_patch
                    view = fresh_view(support, es.stamp)
                    patch = (surface_patch(view['points'], spot, max_tilt_deg=25) if view and
                             es.stamp-view['stamp'] <= 20 and not view['truncated'] and
                             view['invalidDepthFraction'] <= .05 else None)
                    if params.get('lowerSeatPlacement'):
                        lower_surface = dict(nominalTopM=float(top), source='registered_top_fallback',
                                             observed=False, releaseGapM=.002)
                        if patch and (view.get('source') != 'rgbd_segment' or
                                not 0 <= es.stamp-view['stamp'] <= 20 or
                                view['stamp'] <= (assembly or {}).get('reference', {}).get('ownReleaseAt', -1)
                                or abs(patch['point'][2]-top) > .04):
                            patch = None
                    if patch:
                        # Clear the higher edge of the footprint over a sloping
                        # support; do not drive the crossbar into its high end.
                        normal = np.asarray(patch['normal'])
                        slope = -normal[:2]/normal[2]
                        c,s=math.cos(final_yaw),math.sin(final_yaw)
                        local_slope=np.array([[c,s],[-s,c]]) @ slope
                        top = patch['point'][2]+float(abs(local_slope) @ [held_box.hx,held_box.hy])
                        if lower_surface is not None:
                            lower_surface.update(source='rgbd_local_bearing_surface', observed=True,
                                                 patch=patch, observedAt=view['stamp'])
                    if lower_surface is not None:
                        lower_surface['releaseTopM'] = float(top)
                surface = top
                from steward.ego.fasten_landing import ENABLED as landing_enabled
                release_gap = .001 if params.get('controlledSeat') and seat_entry is not None else (
                    .002 if params.get('closeRelease') or params.get('lowerSeatPlacement')
                    or landing_enabled and params.get('boundedSeatRelease') and seat_entry is not None else .02)
                from steward.ego.place_surface import placement_envelope, valid, fallback_margin, ENABLED
                evidence = ((seat_entry or {}).get('entrySurface') or
                            (assembly or {}).get('reference', {}).get('placementSurface'))
                reference = (assembly or {}).get('reference', {})
                if ENABLED and evidence and not params.get('flip') and place_roll is None and assembly_placement is None:
                    # Stale evidence cannot lower the target. Execution refreshes it
                    # at the destination before consuming the final motion plan.
                    if seat_entry is None and not valid(evidence, reference, es.stamp):
                        evidence = dict(evidence, observed=False, source='assumed', normal=None,
                            tiltDeg=None, levelFirst=None,
                            observedMinusAssumedM=None, reason='surface_reference_changed',
                            referenceAt=reference['registeredAt'],
                            uncertaintyM=max(evidence['uncertaintyM'], fallback_margin(assembly)))
                    top, release_gap, contact_surface = placement_envelope(evidence, spot,
                        [held_box.hx, held_box.hy], final_yaw, top, release_gap,
                        2*self._sigma_xy(held)+.01, advisory=seat_entry is None)
                    surface = top
                height = top + held_h / 2 + release_gap + self._hold_dz(es, held)
                from steward.ego.fasten_delivery import ENABLED as delivery_enabled, planned_height, RELEASE_HEIGHT_M
                if delivery_enabled and seat_entry is not None:
                    release_gap = RELEASE_HEIGHT_M
                    height = planned_height(held, es.stamp, float(seat_entry['point'][2]),
                        float(seat_entry['point'][2])+held_h/2+release_gap+self._hold_dz(es,held))
                if assembly_placement is not None:
                    low, high = assembly_placement
                    bottom = high[2] if params.get('flip') else -low[2]
                    hold_dz = self._hold_dz(es, held) * (-1 if params.get('flip') else 1)
                    height = top + bottom + .02 + hold_dz
                    if edge_placement is not None:
                        height = edge_placement['bodyCentreZM']+.002+hold_dz
                    if assembly_release_height.enabled():
                        assembly_release = assembly_release_height.estimate(ledger, top, bool(params.get('flip')),
                            edge=edge_placement is not None,
                            surface_uncertainty=2*assembly_release_height.sigma_z(support),
                            body_uncertainty=2*assembly_release_height.sigma_z(held))
                        height = assembly_release['targetBodyZM']+hold_dz
                        if edge_placement is not None:
                            edge_placement.update(bodyCentreZM=assembly_release['settledBodyZM'],
                                bodyGraspZM=assembly_release['bodyGraspZM'],
                                bearingZM=-assembly_release['referenceToContactM'])
                ex, ey = self._turned_half(held_box, final_yaw, sbox.yaw)
                edge = self._edge_margin(sbox, spot, ex, ey)
                sigma = self._sigma_xy(support)
                if edge_placement is not None:
                    edge = edge_placement['comMarginM']
                risk = 0.02
                required_edge = (edge_placement["requiredComMarginM"] if edge_placement is not None
                                 else 2 * sigma + 0.03)
                from steward.ego.edge_geometry import enabled as contact_window_enabled
                from steward.ego import capabilities as assembly_capabilities
                intentional_edge = contact_window_enabled() and edge_placement is not None and edge_placement.get("contactWindow")
                margin_check_on = assembly_capabilities.get('STEWARD_ASSEMBLY_SUPPORT_MARGIN_CHECK') != '0'
                if (edge < required_edge and not intentional_edge
                        and self._affords(support, "support-surface") and margin_check_on):
                    issues.append(f"placement is {edge * 100:.0f} cm from the edge with {sigma * 100:.1f} cm support uncertainty")
                    risk = 0.4
            else:
                raise PredictionError(f"{support.id} ({support.category.value}) is neither a surface nor a receptacle")
        else:
            align_issues = tip_issues + screw_tip_issues + align_issues
            if mate is not None and aligned_offset is not None:
                # Top-down mating needs the chosen mate holes facing up; otherwise tip the mate first.
                mate_holes = self._screw_holes(mate)
                hole = params.get("hole")
                if hole is not None:
                    picked = [h for h in mate_holes
                              if h["id"] == hole or h["id"].startswith(f"{hole}_") or str(hole) in h["id"]]
                    if picked:
                        mate_holes = picked
                if mate_holes:
                    best = max(self._hole_access_up_dot(mate, h) for h in mate_holes)
                    if best < 0.5:
                        raise PredictionError(
                            f"screw holes on {mate.id} do not face up (best upDot={best:.2f}); "
                            f"tip {mate.id} onto its side with place roll=±π/2, call ego_screw_holes to "
                            "confirm holesFaceUp, then mate again")
            if aligned_offset is not None:
                place_params["offset"] = list(aligned_offset)
                place_params["clearance"] = 0.0
                if aligned_yaw is not None and place_params.get("yaw") is None:
                    place_params["yaw"] = aligned_yaw
            if self._affords(support, "receptacle"):
                if self._affords(support, "pullable"):
                    spot, area, bottom, issues = self._drawer_spot(es, support, held, held_half)
                else:
                    spot, area, bottom, issues = self._nest_spot(es, support, held, held_half)
                issues = align_issues + issues
                hold_dz = self._hold_dz(es, held)
                surface = bottom
                height = bottom + 0.012 + held_h / 2 + 0.02 + hold_dz
                rim = entity_box(support)[2]
                over = (min(self.lift_max, rim + held_h / 2 + self.config.rim_clearance + hold_dz)
                        if rim > height - hold_dz - held_h / 2 else None)
                sigma = math.hypot(self._sigma_xy(support), self._sigma_xy(self._self(es)))
                clearance = min(area.hx, area.hy) - held_half
                risk = 0.03 if clearance >= 2 * sigma + 0.003 else 0.4
                if risk > 0.1:
                    issues.append(f"only {clearance * 100:.1f} cm of clearance with {sigma * 100:.1f} cm uncertainty")
            elif self._affords(support, "support-surface") or self._screw_holes(support):
                over = None
                # Screw-hole parts that are not furniture: the held piece may hang past them (wing on
                # fuselage). Mark the plan so release only checks the centre, not footprint containment.
                mating_on = bool(self._screw_holes(support) and (
                    not self._affords(support, "support-surface") or self._screw_holes(held)))
                sbox, _, top = entity_box(support)
                assembly = (support_orientation.value or {}).get('assembly') if support_orientation else None
                if mate is support and assembly:
                    ref = assembly['reference']
                    top = ref.get('landingTopM', ref['position'][2] + ref['size'][2]/2)
                if params.get('seatBody') and params.get('seatHole'):
                    # The mating crossbar can lie below the part's legs. Use the
                    # selected interface surface, not the global top of its box.
                    from steward.ego.fasten_plan import seat_target
                    entry = seat_entry
                    top = float(entry['point'][2])
                    # Resolve a world target in THIS receipt's support frame. An
                    # offset computed before a perception update can move with a mask.
                    from steward.ego.fasten_simple import offset_on
                    place_params['offset'] = offset_on(support, entry['point'][:2])
                final_yaw = float(place_params["yaw"]) if place_params.get("yaw") is not None else held_box.yaw
                # Mating onto a part that is not furniture: keep the load on its footprint, not inset.
                edge_keep = 0.0 if mating_on else None
                # Flip-in-air releases from higher with a drop: keep ``place_clearance`` from neighbours
                # so the piece does not land on another piece already on the table.
                flip_place = bool(params.get("flip")) and self.config.flip_in_air
                clear = float(place_params.get("clearance",
                                             self.config.place_clearance if flip_place else 0.015))
                spot, issues = self._choose_spot(es, support, sbox, held, held_box, place_params.get("offset"),
                                                 final_yaw, clear, edge_keep=edge_keep,
                                                 ignore_ids=assembly_ignore, flat_ok=assembly_placement is not None)
                issues = align_issues + issues
                area = sbox
                if params.get('closeRelease') and seat_entry is None:
                    from steward.ego.fasten_plan import fresh_view
                    from steward.ego.fasten_geometry import surface_patch
                    view = fresh_view(support, es.stamp)
                    patch = (surface_patch(view['points'], spot, max_tilt_deg=25) if view and
                             es.stamp-view['stamp'] <= 20 and not view['truncated'] and
                             view['invalidDepthFraction'] <= .05 else None)
                    if patch:
                        # Clear the higher edge of the footprint over a sloping
                        # support; do not drive the crossbar into its high end.
                        normal = np.asarray(patch['normal'])
                        slope = -normal[:2]/normal[2]
                        c,s=math.cos(final_yaw),math.sin(final_yaw)
                        local_slope=np.array([[c,s],[-s,c]]) @ slope
                        top = patch['point'][2]+float(abs(local_slope) @ [held_box.hx,held_box.hy])
                surface = top
                release_gap = .002 if params.get('closeRelease') else .02
                height = top + held_h / 2 + release_gap + self._hold_dz(es, held)
                if assembly_placement is not None:
                    low, high = assembly_placement
                    bottom = high[2] if params.get('flip') else -low[2]
                    hold_dz = self._hold_dz(es, held) * (-1 if params.get('flip') else 1)
                    height = top + bottom + .02 + hold_dz
                ex, ey = self._turned_half(held_box, final_yaw, sbox.yaw)
                edge = self._edge_margin(sbox, spot, ex, ey)
                sigma = self._sigma_xy(support)
                risk = 0.02
                from steward.ego import capabilities as assembly_capabilities
                if (edge < 2 * sigma + 0.03 and self._affords(support, "support-surface")
                        and assembly_capabilities.get('STEWARD_ASSEMBLY_SUPPORT_MARGIN_CHECK') != '0'):
                    issues.append(f"placement is {edge * 100:.0f} cm from the edge with {sigma * 100:.1f} cm support uncertainty")
                    risk = 0.4
            else:
                raise PredictionError(f"{support.id} ({support.category.value}) is neither a surface nor a receptacle")
        yaw_goal = place_params.get("yaw")
        turn = None
        if yaw_goal is not None:
            want, flip = float(yaw_goal), bool(params.get("flip"))

            def turn(dock_yaw: float) -> str | None:
                try:
                    self._wrist_for(es, held, want, dock_yaw, flip)
                except PredictionError as exc:
                    return str(exc)
                return None
        flip = bool(params.get("flip"))
        if flip and self.config.flip_in_air:
            # A piece taken with the tool tilted most needs a higher place: query short docks at the
            # tilted-carry floor instead of a fixed ~0.90 m guess.
            pitch = self.arm.geometry.wrist_pitch_max
            height = max(height, self.config.tilted_carry_floor)
            while height < self.lift_max - 1e-9 and not all(
                    self.arm.reachable(height, r, wrist_pitch=pitch) for r in (0.40, 0.43, 0.45)):
                height = min(self.lift_max, height + 0.02)

        def wrist_turn(dock_yaw: float) -> float:
            if yaw_goal is None:
                return 0.0
            return self._wrist_for(es, held, float(yaw_goal), dock_yaw, flip) - self._arm_joints(es).get("wrist_yaw", 0.0)

        if _assembly_enabled():
            from steward.ego import placement_xy_compensation
            pair_placement = (placement_xy_compensation.enabled() and mate is not None and seat_entry is None
                and not flip and place_roll is None
                and len(self._select_holes(self._screw_holes(held), params.get('heldHole'), held.id)) == 2)
            if pair_placement:
                over = min(self.lift_max, max(over or height, height+max(held_h, self.arm.geometry.jaw_opening)))

        tool_roll = (flip_roll if flip and not self.config.flip_in_air else place_roll)
        # Tip-down screw: tool_roll ±π/2 collapses lateral hold into height (tip under the body
        # centre); keep the reach-axis hold so the tip, not the empty pinch, lands on the hole.
        # An open drawer is the working edge: dock only at its room-facing mouth, and ignore the
        # host furniture footprint there (it often still covers the mouth in the estimate).
        drawer_mouth = self._affords(support, "pullable")
        drawer_clear = self._drawer_mouth_clear(es, support) if drawer_mouth else None
        if _assembly_enabled():
            approach, grip = self._grip_approach(es, self._anchor(es, support), held, spot, height, wrist_turn, flip, turn,
                                                 lifts=[over, height] if over is not None else None, tool_roll=tool_roll,
                                                 exact_rotation=assembly_placement is not None or pair_placement,
                                                 dock_clear=drawer_clear, mouth_only=drawer_mouth)
            release_height_check = None
            from steward.ego.edge_geometry import enabled as contact_window_enabled
            if assembly_release is not None or (contact_window_enabled() and edge_placement is not None and edge_placement.get('contactWindow')):
                # Rotate the complete grasp offset, including pitch, before choosing
                # the low release height. Negating only its vertical component is
                # incorrect for a tilted grasp.
                current = self._arm_joints(es); lx, ly, *_ = self._held_relative(es)
                offset = np.array([lx-self.tool_offset-current.get('reach', 0.),
                                   ly-self.lateral, -self._hold_dz(es, held)])
                r0 = self.arm.tool_rotation(current.get('wrist_yaw', 0.), current.get('wrist_roll', 0.),
                                            current.get('wrist_pitch', 0.))
                release_pitch = approach.get('wristPitch')
                if release_pitch is None:
                    release_pitch = current.get('wrist_pitch', 0.)
                r1 = self.arm.tool_rotation(current.get('wrist_yaw', 0.)+wrist_turn(approach['yaw']),
                    current.get('wrist_roll', 0.) if tool_roll is None else tool_roll,
                    release_pitch)
                moved = r1 @ r0.T @ offset
                target_z = assembly_release['targetBodyZM'] if assembly_release is not None else edge_placement['bodyCentreZM']+.002
                exact_height = float(target_z-moved[2])
                frame = held.state_vars.get('assemblyGraspFrame')
                kinematics = None
                if assembly_release is not None and frame:
                    exact_height, kinematics = assembly_release_height.grasp_lift(self, es, frame.value, r1, target_z)
                if assembly_release is not None:
                    assembly_release.update(commandedLiftM=exact_height, **(kinematics or
                        dict(sourceKinematics='estimated_planar_grasp', executionUnconfirmed=True)))
                release_height_check = dict(targetBodyZM=float(target_z), gripOffsetAfterTurnM=moved.tolist(),
                    previousLiftM=height, commandedLiftM=exact_height, source='registered_grasp_and_wrist_kinematics')
                if abs(exact_height-height) > 1e-9:
                    height = exact_height
                    approach, grip = self._grip_approach(es, self._anchor(es, support), held, spot, height,
                        wrist_turn, flip, turn, lifts=[over, height] if over is not None else None,
                        tool_roll=tool_roll, exact_rotation=True, dock_clear=drawer_clear, mouth_only=drawer_mouth)
        else:
            approach, grip = self._grip_approach(
                es, self._anchor(es, support), held, spot, height, wrist_turn, flip, turn,
                lifts=[over, height] if over is not None else None, tool_roll=tool_roll,
                exact_rotation=assembly_placement is not None,
                dock_clear=drawer_clear, mouth_only=drawer_mouth)
        assembly_turn = None
        if assembly_placement is not None and flip and not self.config.flip_in_air:
            low, high = assembly_placement
            lx,ly,*_ = self._held_relative(es)
            joints = self._arm_joints(es)
            offset = [lx-self.tool_offset-joints.get('reach',0.), ly-self.lateral, self._hold_dz(es,held)]
            radius = float(np.linalg.norm(np.maximum(abs(low), abs(high)))+np.linalg.norm(offset))
            assembly_turn = max(height, surface+radius+abs(self._hold_dz(es,held))+.02)
            pitch = float(approach.get('wristPitch') or 0.)
            wy = approach.get('wristYaw', self._arm_joints(es).get('wrist_yaw', 0.))
            rr = self._arm_joints(es).get('wrist_roll', 0.)
            # Rigid combination rotates clear of the table before lowering.
            path = [dict(lift=assembly_turn, reach=approach['reach'], wrist_yaw=wy,
                         wrist_roll=float(r), wrist_pitch=pitch) for r in np.linspace(rr, flip_roll, 19)]
            path += [dict(lift=float(z), reach=approach['reach'], wrist_yaw=wy,
                          wrist_roll=flip_roll, wrist_pitch=pitch) for z in np.linspace(assembly_turn,height,8)]
            if not self.arm.reachable_path(path):
                raise PredictionError('assembly half-turn or lowering path physically unreachable')
        fragility = (held.rigid.links[0].material.value or {}).get("fragility", 0.0) if held.rigid.links[0].material else 0.0
        risk = 1.0 - (1.0 - risk) * (1.0 - 0.05 * fragility)
        plan = {**approach, "object": held.id, "support": support.id, "spot": list(spot), "gripSpot": list(grip),
                "lift": height, "supportBox": {"cx": area.cx, "cy": area.cy, "yaw": area.yaw, "hx": area.hx, "hy": area.hy},
                "heldHalf": held_half}
        if _assembly_enabled():
            if release_height_check is not None:
                plan['edgeReleaseHeight'] = release_height_check
            if assembly_release is not None:
                plan['assemblyReleaseHeight'] = assembly_release
                opening = self.arm.geometry.jaw_opening or min(held_half*2, held_h)
                plan.update(assemblyVerticalRelease=True, edgeLowRelease=True,
                    edgeDescentM=opening*.25,
                    edgeVerticalClearanceM=min(opening, max(0., self.lift_max-height)))
            if contact_surface is not None:
                plan['placementSurface'] = contact_surface
            if edge_placement is not None:
                plan['edgePlacement'] = edge_placement
                from steward.ego.edge_geometry import enabled as contact_window_enabled
                if contact_window_enabled() and edge_placement.get('contactWindow'):
                    opening = self.arm.geometry.jaw_opening or min(held_half*2, held_h)
                    plan.update(edgeLowRelease=True, refineReleaseXY=True,
                        edgeDescentM=opening*.25,
                        edgeVerticalClearanceM=min(opening, max(0., self.lift_max-height)))
                    # Vertical descent and withdrawal keep fingers from sweeping
                    # the near edge. Report the actual gripper clearance.
                    normal = matrix_from_quat(quat_from_yaw(sbox.yaw))[:2, :2][:, edge_placement['edgeAxis']]*edge_placement['edgeSign']
                    plan['edgeGripperClearanceM'] = float([sbox.hx,sbox.hy][edge_placement['edgeAxis']]-
                        normal @ (np.asarray(grip)-[sbox.cx,sbox.cy]))
                    jaw_reserve = opening*.25
                    if plan['edgeGripperClearanceM'] < jaw_reserve:
                        raise PredictionError('gripper would cross the support edge during descent')
                    plan['gentle'] = True
            if seat_entry is not None:
                plan['seatTarget'] = seat_entry
                plan['releaseGapM'] = release_gap
            if params.get('lowerSeatPlacement') and lower_surface is not None:
                plan['lowerSeatPlacement'] = lower_surface
            # Refine the opposed lower interface only; the first/top interface keeps
            # its existing release path and admission tolerance.
            from steward.ego.fasten_plan import lower_interface, interface_holes
            precision_body = mate or (es.find(params.get('seatBody')) if params.get('seatBody') else None)
            if precision_body is not None:
                try:
                    selected = self._select_holes(interface_holes(self, precision_body),
                                                 params.get('seatHole', params.get('hole')), precision_body.id)
                except PredictionError:
                    selected = []  # Refinement is optional when a saved target outlives its catalogue.
                if lower_interface(self, precision_body, {h['id'] for h in selected}):
                    plan['refineReleaseXY'] = True
        else:
            if seat_entry is not None:
                plan['seatTarget'] = seat_entry
        if assembly_turn is not None:
            plan["assemblyTurnLift"] = assembly_turn
        if mate is not None:
            plan["alignTo"] = mate.id
            # These are actuator/estimated-geometry bounds, not a declaration that
            # the holes or the final pose have been observed to coincide.
            plan["placementToleranceM"] = 0.02
            if not mating_on:
                plan["releaseHalfXY"] = list(self._turned_half(held_box, float(aligned_yaw), area.yaw))
        if mating_on:
            plan["mate"] = True
        if over is not None:
            plan["approachLift"] = over
        if yaw_goal is not None:
            plan["wristYaw"] = self._wrist_for(es, held, float(yaw_goal), approach["yaw"], bool(params.get("flip")))
            plan["placementTarget"] = {
                "yawRad": float(yaw_goal), "sizeM": [2 * held_box.hx, 2 * held_box.hy, ht - hb],
                "support": support.id, "planar": not params.get("flip") and place_roll is None,
                "partCategory": held.category.value,
            }
        if (_assembly_enabled() and self._side_screw_holes(self._screw_holes(held))
                and not params.get("flip")
                and (support is None or self._affords(support, "support-surface"))):
            plan = self._plan_side_lying_place(es, held, approach, plan, place_roll, yaw_goal, params)
        if _assembly_enabled():
            if contact_surface is not None and 'placementTarget' in plan:
                plan['placementTarget']['placementSurface'] = contact_surface
            if mate is not None and 'placementTarget' in plan:
                orientation = mate.state_vars.get('orientation')
                info = orientation.value if orientation else {}
                saved = info.get('assembly', {}).get('reference')
                category = (info.get('holeRegistration') or {}).get('templateCategory', mate.category.value)
                box, bottom, top = entity_box(mate)
                plan['placementTarget']['mateReference'] = saved or {
                    'entity': mate.id, 'category': category,
                    'family': 'toy_airplane' if category == 'airplane_fuselage' else category,
                    'position': list(mate.pose.value['p']), 'yaw': box.yaw,
                    'size': [2*box.hx, 2*box.hy, top-bottom],
                    'holes': self._screw_holes(mate),
                    'holeSource': 'observed' if all(h.get('source') == 'observed' for h in self._screw_holes(mate)) else 'prior',
                    'registration': info.get('holeRegistration'),
                    'support': self._anchor(es, mate).id, 'registeredAt': mate.pose.t,
                }
                from steward.ego.fasten_release import placement_pairs
                plan['placementTarget']['holePairs'] = placement_pairs(
                    self, held, mate, spot, float(yaw_goal), params)
                from steward.ego.component_registration import planning_registration, planner_fit
                measured = planning_registration(es, held, mate)
                if measured and planner_fit(self, es, held, mate, params) is not None:
                    plan['placementTarget']['holePairs'] = measured['holePairs']
                    plan['placementTarget']['componentHoleRegistration'] = measured
        else:
            if mate is not None and 'placementTarget' in plan:
                orientation = mate.state_vars.get('orientation')
                info = orientation.value if orientation else {}
                saved = info.get('assembly', {}).get('reference')
                category = (info.get('holeRegistration') or {}).get('templateCategory', mate.category.value)
                box, bottom, top = entity_box(mate)
                plan['placementTarget']['mateReference'] = saved or {
                    'entity': mate.id, 'category': category,
                    'family': 'toy_airplane' if category == 'airplane_fuselage' else category,
                    'position': list(mate.pose.value['p']), 'yaw': box.yaw,
                    'size': [2*box.hx, 2*box.hy, top-bottom],
                    'holes': self._screw_holes(mate),
                    'holeSource': 'observed' if all(h.get('source') == 'observed' for h in self._screw_holes(mate)) else 'prior',
                    'registration': info.get('holeRegistration'),
                    'support': self._anchor(es, mate).id, 'registeredAt': mate.pose.t,
                }
                from steward.ego.fasten_release import placement_pairs
                plan['placementTarget']['holePairs'] = placement_pairs(
                    self, held, mate, spot, float(yaw_goal), params)
        if mate is not None and 'placementTarget' in plan and plan['placementTarget']['planar']:
            holes = self._screw_holes(held)
            orientation = held.state_vars.get('orientation')
            info = orientation.value if orientation else {}
            if holes and all(h.get('frame') == 'entity' for h in holes):
                # Transported registered geometry, never a new visual observation.
                plan['placementTarget']['releasedFrame'] = {
                    'holes': holes, 'registration': info.get('holeRegistration'),
                    'settledCentreZM': surface + held_h/2,
                    'sourceObservedAt': (info.get('graspObservedAt') if info.get('graspObservedAt') is not None else held.pose.t),
                }
        if params.get("flip"):
            plan["wristRoll"] = flip_roll
            if assembly_placement is not None:
                plan['relativeTurn'] = dict(fromRoll=self._arm_joints(es).get('wrist_roll', 0.),
                                            toRoll=flip_roll)
            if self.config.flip_in_air:
                plan.update(self._turn_over_plan(es, held, plan, height, surface, area))
        elif place_roll is not None:
            plan["wristRoll"] = place_roll  # tipped about the arm (e.g. π/2 to set it down on its side)
        if _assembly_enabled():
            from steward.ego import directed_orientation
            if directed_orientation.enabled():
                directed_orientation.plan_report(self, es, held, plan, bool(params.get('flip')))
            force_body = es.find(params.get('seatBody')) if params.get('seatBody') else mate
            if contact_window_enabled() and force_body is not None:
                from steward.ego.fasten_plan import value
                from steward.ego.edge_geometry import active, force_report
                ledger = value(force_body, 'orientation', {}).get('stationaryAssembly', {})
                if active(ledger.get('edgeGeometry')):
                    plan['supportForce'] = force_report(ledger, [[*spot, surface]])
                    opening = self.arm.geometry.jaw_opening or min(held_half*2, held_h)
                    plan.update(edgeLowRelease=True, edgeDescentM=opening*.25,
                        edgeVerticalClearanceM=min(opening, max(0., self.lift_max-height)))
            plan["gentle"] = bool(plan.get("edgeLowRelease")) or self._affords(held, "pourable")
        else:
            plan["gentle"] = self._affords(held, "pourable")
        plan['stayNear'] = bool(params.get('stayNear', False))
        if _assembly_enabled():
            if params.get('controlledSeat') and seat_entry is not None:
                from steward.ego.fasten_seat import refine_plan
                plan['controlledSeat'] = True
                refine_plan(self, es, params, plan)
                if plan.get('seatEndpoint'):
                    risk = max(risk, .03)
                    if plan['seatEndpoint'].get('placementSurface'):
                        plan['placementSurface'] = plan['seatEndpoint']['placementSurface']
            from steward.ego.assembly_destination import ENABLED as destination_enabled, assess
            from steward.ego.assembly_landing import same_destination
            if destination_enabled and mate is not None and same_destination(mate, support) and seat_entry is None:
                check = assess(plan, es, mate.id)
                plan['supportTargetCheck'] = check
                if check['passed'] is False:
                    return self._receipt(es, "place", params, 1.,
                        issues+['assembly destination rejected: '+check['reason']], plan, feasible=False)
            if pair_placement and plan.get('placementTarget', {}).get('holePairs'):
                plan.update(placementXYCompensationClearLift=over, stayNear=True)
                placement_xy_compensation.annotate(plan)
            from steward.ego.working_face import placement_plan
            placement_plan(self, es, plan, params)
        return self._receipt(es, "place", params, risk, issues, plan)

    def _place_hole_align(self, es: SceneState, held: Entity, support: Entity,
                          params: dict) -> tuple[Entity | None, list[float] | None, float | None, list[str]]:
        """When the held part and a mate both have screw holes, the offset (and yaw) that seats them.

        ``alignTo`` names the mate; without it, ``on`` is the mate when that part itself has holes.
        ``alignHoles: false`` skips mating. ``hole`` picks a mate hole id (or a shared prefix).
        The offset is always in the ``on`` support's frame so ``_choose_spot`` can use it.

        :returns: ``(mate, offset_xy, yaw, issues)``; offset/yaw are None when not aligning.
        """
        if params.get("alignHoles") is False:
            return None, None, None, []
        if _assembly_enabled():
            from steward.ego.component_registration import planner_fit
            measured_fit = planner_fit(self, es, held, support, params)
            if measured_fit is not None:
                return measured_fit
        requested = (params.get("alignHoles") is True or params.get("alignTo") is not None
                     or params.get("hole") is not None)
        held_holes = self._screw_holes(held)
        if not held_holes:
            if requested:
                raise PredictionError(f"[RSI_ALIGN_REQUIRED] {held.id} has no screw holes; "
                                      "requested alignment cannot be planned. Verify the held object's identity "
                                      "and features; ordinary placement requires alignHoles=false.")
            return None, None, None, []
        mate_id = params.get("alignTo")
        if mate_id is not None:
            mate = es.find(mate_id)
            if mate is None:
                raise PredictionError(f"unknown alignTo {mate_id!r}")
        elif self._screw_holes(support) and (requested or params.get("offset") is None):
            mate = support
        else:
            if requested:
                raise PredictionError(f"[RSI_ALIGN_REQUIRED] {support.id} has no screw holes to align to; "
                                      "observe the intended mate or specify alignTo. "
                                      "Ordinary placement requires alignHoles=false.")
            return None, None, None, []
        mate_holes = self._screw_holes(mate)
        if not mate_holes:
            raise PredictionError(f"{mate.id} has no screw holes to align to")
        if not _assembly_enabled():
            if ((held.category.value == "toy_screw" and mate.category.value in ("car_wheel", "screw_board"))
                    or self._side_mounted_holes(mate_holes)):
                return self._planar_hole_align(held, held_holes, mate, mate_holes, support, params)
        rolled = abs(float(params.get("roll") or 0)) > 1e-6
        if params.get("flip") or rolled:
            selected = self._select_holes(held_holes, params.get("heldHole"), held.id)
            # A half-turn release mirrors the part across the arm axis. A single concentric
            # interface hole (the wheel hub) lands on the same offset either way, so an explicit
            # flip can right an upside-down part; any other interface stays refused.
            concentric = (bool(params.get("flip")) and not rolled and len(selected) == 1
                          and math.hypot(selected[0]["p"][0], selected[0]["p"][1]) <= 0.005)
            if not concentric:
                raise PredictionError("[RSI_ASSEMBLY_POSTURE] planar hole fitting cannot validate a flipped/rolled release; "
                                      "recover posture separately on a clear stable support, reobserve, then mate")
        posture_warnings = []
        for obj in (held, mate):
            orient = getattr(obj, 'state_vars', {}).get('orientation')
            posture = (orient.value or {}).get('posture', {}) if orient else {}
            if posture.get('status') == 'inconsistent' or posture.get('upright') is False:
                posture_warnings.append(f"[RSI_ASSEMBLY_POSTURE] {obj.id}: {posture}; best estimate used, verify after release")
        # Only observed features or outline-registered priors can enter the fitter.
        unregistered = [obj.id for obj, holes in ((held, held_holes), (mate, mate_holes))
                        if any(h.get("frame") != "entity" or not (
                            h.get("source") == "observed" or
                            (h.get("source") == "prior" and h.get("registration") == "outline_axes"
                             and len(h.get("positionsByRegistration", [])) == 2)) for h in holes)]
        if unregistered:
            posture_warnings.append(f"[RSI_HOLE_FRAME] assumed entity coordinates for {unregistered}; count={len(unregistered)}; verify after release")
        held_holes = self._select_holes(held_holes, params.get("heldHole"), held.id)
        mate_holes = self._select_holes(mate_holes, params.get("hole"), mate.id)
        registered = any(h.get("registration") == "outline_axes" for h in held_holes + mate_holes)

        def on_support(offset_mate):
            if mate is support:
                return np.asarray(offset_mate)
            # Express the held centre (mate frame) as an offset on the surface under it.
            mx, my, myaw = mate.pose.value["p"][0], mate.pose.value["p"][1], yaw_from_quat(mate.pose.value["q"])
            wx = mx + math.cos(myaw) * offset_mate[0] - math.sin(myaw) * offset_mate[1]
            wy = my + math.sin(myaw) * offset_mate[0] + math.cos(myaw) * offset_mate[1]
            sbox, _, _ = entity_box(support)
            dx, dy = wx - sbox.cx, wy - sbox.cy
            c, s = math.cos(-sbox.yaw), math.sin(-sbox.yaw)
            return np.array([c * dx - s * dy, s * dx + c * dy])

        use_catalog = params.get("hole") is None and params.get("heldHole") is None
        # An explicitly hole-targeted call declares interface mating: the seat keeps the mate's
        # interface heading (a round hub leaves the carried heading unverified). Casual
        # catalogue fits keep the transport-restore default.
        group_pairs, grouped = self._hole_group_pairs(held_holes, mate_holes, use_catalog)
        candidates = self._hole_fit_candidates(held, held_holes, mate, mate_holes, params.get("yaw"),
                                               use_catalog=use_catalog, prefer_mate_yaw=requested)
        candidates = [(on_support(o), a, pairs) for o, a, pairs in candidates]
        # An explicit offset selects among same-yaw alternatives; it never overrides the fit.
        if params.get("offset") is not None:
            wanted = np.asarray(params["offset"], float)
            if wanted.shape != (2,) or not np.isfinite(wanted).all():
                raise PredictionError("[RSI_HOLE_MATCH] offset must be two finite surface-frame coordinates")
            cfg = getattr(self, "config", None) or EsimConfig()
            candidates = [(o, a, pairs) for o, a, pairs in candidates
                          if np.linalg.norm(o - wanted) <= cfg.hole_fit_tolerance_m]
        issues = posture_warnings + ["[RSI_ASSEMBLY_POSTURE] planar fit does not observe uprightness. Keep the mate stationary; "
                  "check top/side features and support before release, then reobserve both parts. "
                  "Task-required pose changes must be planned separately before registering the new interface frame; "
                  "a merged box is not attachment and a planar fit does not validate a side/underside interface"]
        orientation = getattr(held, "state_vars", {}).get("orientation")
        grasp_yaw = (orientation.value or {}).get("graspWorldYawRad") if orientation is not None else None
        offset, yaw, used = self._choose_hole_fit(
            candidates, "offset", registered=registered,
            preferred_yaw=(grasp_yaw if grasp_yaw is not None else yaw_from_quat(held.pose.value["q"])),
            issues=issues)
        if grasp_yaw is not None and len(candidates) > 1:
            issues.append("[RSI_MATING_FRAME] ambiguous fits ranked against the pre-transport estimated "
                          "heading; transport must not select the opposite half-turn. Directed yaw remains unknown")
        ids = ", ".join(f"{a}->{b}" for a, b in used)
        issues.append(f"[RSI_HOLE_MATCH] aligned screw holes on {mate.id}: {ids}; "
                      "planar fit only; verify pose and seating after release")
        if grouped:
            issues.append(f"[RSI_HOLE_GROUP] catalogue selected {len(group_pairs)} compatible interface pairs; "
                          "hole/heldHole explicitly override catalogue pairing")
        if registered:
            issues.append("[RSI_HOLE_REGISTER] used outline-compatible prior hypotheses, not observed holes; "
                          "half-turn alternatives remain hypotheses; reobserve after release")
        if len(used) == 1:
            issues.append("[RSI_YAW_AMBIGUOUS] [RSI_SINGLE_HOLE_YAW] one hole leaves yaw unconstrained; "
                          + ("using the requested yaw" if params.get("yaw") is not None else
                             "restoring the pre-transport estimated heading when available, otherwise preserving the held heading")
                          + f" ({yaw:.6f} world radians). This cancels estimated transport rotation, not initial yaw uncertainty; "
                          "supply yaw for a repeatable world-frame command. A round or near-square outline cannot "
                          "verify directed orientation; inspect an asymmetric feature and reobserve after release")
        return mate, offset, yaw, issues

    if not _assembly_enabled():
        def _planar_hole_align(self, held: Entity, held_holes: list[dict], mate: Entity, mate_holes: list[dict],
                               support: Entity, params: dict
                               ) -> tuple[Entity, list[float], float, list[str]]:
            """Seat a tip-down ``toy_screw`` on a hub or board hole, or a part on a tipped mate's side mounts.

            Hole centres come from each part's full orientation, so the screw's stand/invert roll and a
            mate tipped onto its side are both accepted.

            ``hole`` picks a mate hole id, an id prefix, or a substring of one.
            """
            hole = params.get("hole")
            if hole is not None:
                picked = [h for h in mate_holes if h["id"] == hole or h["id"].startswith(f"{hole}_")
                          or h["id"].startswith(str(hole))]
                if not picked:
                    picked = [h for h in mate_holes if str(hole) in h["id"]]
                if not picked:
                    raise PredictionError(f"{mate.id} has no screw hole matching {hole!r}")
                mate_holes = picked
            offset_mate, yaw, used = self._planar_mate_offset_yaw(held, held_holes, mate, mate_holes)
            if mate is support:
                offset = offset_mate
            else:
                mx, my, myaw = mate.pose.value["p"][0], mate.pose.value["p"][1], yaw_from_quat(mate.pose.value["q"])
                wx = mx + math.cos(myaw) * offset_mate[0] - math.sin(myaw) * offset_mate[1]
                wy = my + math.sin(myaw) * offset_mate[0] + math.cos(myaw) * offset_mate[1]
                sbox, _, _ = entity_box(support)
                dx, dy = wx - sbox.cx, wy - sbox.cy
                c, s = math.cos(-sbox.yaw), math.sin(-sbox.yaw)
                offset = [c * dx - s * dy, s * dx + c * dy]
            ids = ", ".join(f"{a}->{b}" for a, b in used)
            return mate, offset, yaw, [f"aligned screw holes on {mate.id}: {ids}"]

    @staticmethod
    def _select_holes(holes: list[dict], selector, entity_id: str) -> list[dict]:
        """Explicit identifiers or an identifier prefix; no category/family inference."""
        if selector is None:
            return holes
        if isinstance(selector, (list, tuple)):
            wanted = set(selector)
            picked = [h for h in holes if h['id'] in wanted]
            if len(picked) != len(wanted):
                raise PredictionError(f'{entity_id} is missing selected interface holes')
            return picked
        name = str(selector)
        exact = [h for h in holes if h["id"] == name]
        picked = exact or [h for h in holes if h["id"].startswith(name + "_")]
        if not picked:
            raise PredictionError(f"{entity_id} has no hole matching {name!r}")
        return picked

    if not _assembly_enabled():
        @staticmethod
        def _hole_planar(ent: Entity, hole: dict) -> list[float]:
            """Hole centre in the entity's horizontal frame: full orientation, then un-yaw to xy.

            Body-frame ``p.xy`` is wrong once the part is tipped (a side mount's body y becomes world
            up); projecting the rotated offset into the yaw frame keeps place seats on the top face.
            """
            from steward.math3d import quat_rotate
            w = quat_rotate(ent.pose.value["q"], hole["p"])
            yaw = yaw_from_quat(ent.pose.value["q"])
            c, s = math.cos(-yaw), math.sin(-yaw)
            return [c * w[0] - s * w[1], s * w[0] + c * w[1]]

    def _mate_offset_yaw(self, held: Entity, held_holes: list[dict], mate: Entity,
                         mate_holes: list[dict], yaw: float | None = None
                         ) -> tuple[list[float], float, list[tuple[str, str]]]:
        """Fit selected observed or registered holes, retaining ambiguity instead of polar order.

        Distinct proper rotations/translations within the sensor-fit tolerance are alternatives,
        not evidence that the first permutation is correct. A caller's camera-grounded world
        yaw constrains the fit itself, including translation for off-centre features.
        """
        return self._choose_hole_fit(self._hole_fit_candidates(held, held_holes, mate, mate_holes, yaw),
                                     "offsetInMateM", preferred_yaw=yaw_from_quat(held.pose.value["q"]))

    @staticmethod
    def _hole_frames(holes: list[dict]) -> list[list[dict]]:
        if not any(h.get("registration") == "outline_axes" for h in holes):
            return [holes]
        # One index for the entire rigid object, never independent sign choices per hole.
        return [[{**h, "p": h["positionsByRegistration"][i]} for h in holes] for i in range(2)]

    @staticmethod
    def _hole_group_pairs(held_holes, mate_holes, use_catalog=True):
        """Read interface compatibility from descriptors, never ids or categories.

        Missing metadata keeps the unconstrained geometry path. When both sides
        declare interfaces, each group is indivisible and both declarations must
        permit the pair. Explicit feature selectors bypass catalogue preferences.
        """
        if not use_catalog or not all("group" in h and "mates" in h for h in held_holes + mate_holes):
            return [(held_holes, mate_holes)], False

        def groups(holes):
            out = {}
            for h in holes:
                out.setdefault(h["group"], []).append(h)
            return out

        pairs = [(hh, mh) for hg, hh in sorted(groups(held_holes).items())
                 for mg, mh in sorted(groups(mate_holes).items())
                 if len(hh) == len(mh) and all(mg in h["mates"] for h in hh)
                 and all(hg in h["mates"] for h in mh)]
        return pairs, True

    def _hole_fit_candidates(self, held: Entity, held_holes: list[dict], mate: Entity,
                             mate_holes: list[dict], yaw: float | None = None, *, use_catalog=True,
                             prefer_mate_yaw=False):
        cfg = getattr(self, "config", None) or EsimConfig()
        groups, grouped = self._hole_group_pairs(held_holes, mate_holes, use_catalog)
        if grouped and not groups:
            raise PredictionError("[RSI_HOLE_GROUP] no compatible catalogue interfaces; "
                                  "verify identity or explicitly select hole/heldHole")
        frames = [(self._hole_frames(sorted(hh, key=lambda h: h["id"])),
                   self._hole_frames(sorted(mh, key=lambda h: h["id"]))) for hh, mh in groups]
        assignments = sum(math.perm(len(mf[0]), len(hf[0])) * len(hf) * len(mf) for hf, mf in frames)
        if assignments > cfg.hole_assignment_limit:
            raise PredictionError("[RSI_HOLE_MATCH] too many possible assignments; select heldHole and hole")
        candidates = []
        for held_frames, mate_frames in frames:
            for hh, mh in itertools.product(held_frames, mate_frames):
                for o, a, pairs in self._fit_one_hole_frame(held, hh, mate, mh, yaw, prefer_mate_yaw):
                    if not any(abs(_wrap(a - angle)) < 1e-7 and np.linalg.norm(o - off) < 1e-7
                               for off, angle, _ in candidates):
                        candidates.append((o, a, pairs))
        return candidates

    def _fit_one_hole_frame(self, held, held_holes, mate, mate_holes, yaw, prefer_mate_yaw=False):
        cfg = getattr(self, "config", None) or EsimConfig()
        n, m = len(held_holes), len(mate_holes)
        if not n or n > m:
            raise PredictionError("[RSI_HOLE_MATCH] too few mate holes; observe all required features "
                                  "or explicitly select heldHole and hole; constraints will not be truncated")
        if math.perm(m, n) > cfg.hole_assignment_limit:
            raise PredictionError("[RSI_HOLE_MATCH] too many possible assignments; select heldHole and hole")
        hp = np.asarray([self._hole_flat_xy(held, h) for h in held_holes], float)
        mp = np.asarray([self._hole_flat_xy(mate, h) for h in mate_holes], float)
        if not np.isfinite(hp).all() or not np.isfinite(mp).all() or (yaw is not None and not math.isfinite(float(yaw))):
            raise PredictionError("[RSI_HOLE_MATCH] non-finite feature geometry or yaw")
        myaw = yaw_from_quat(mate.pose.value["q"])
        hc = hp.mean(0)
        ha = hp - hc
        # Coincident points, like a single point, cannot constrain rotation.
        free_yaw = n == 1 or float(np.linalg.norm(ha)) < 1e-9
        if free_yaw and yaw is None:
            if prefer_mate_yaw:
                # A catalogue-mated structural part seats in the mate's interface frame: a round
                # hub leaves the half turn (and any transport wobble) unverifiable, so the seat
                # keeps the mate's heading instead of restoring an arbitrary carried one.
                yaw = myaw
            else:
                orientation = getattr(held, "state_vars", {}).get("orientation")
                before = (orientation.value or {}).get("graspWorldYawRad") if orientation is not None else None
                # A circular outline has an arbitrary frame, but encoders still tell
                # us how much we rotated it since grasping. Undo that transport turn
                # instead of inheriting the heading of the pick's retreat waypoint.
                yaw = float(before) if before is not None else yaw_from_quat(held.pose.value["q"])
        candidates = []
        for indices in itertools.permutations(range(m), n):
            matched = mp[list(indices)]
            mc = matched.mean(0)
            if yaw is None:
                u, _, vt = np.linalg.svd((matched - mc).T @ ha)
                r = u @ vt
                if np.linalg.det(r) < 0:
                    u[:, -1] *= -1
                    r = u @ vt
            else:
                angle = float(yaw) - myaw
                c, sn = math.cos(angle), math.sin(angle)
                r = np.array([[c, -sn], [sn, c]])
            offset = mc - r @ hc
            error = float(np.linalg.norm(hp @ r.T + offset - matched, axis=1).max())
            if error > cfg.hole_fit_tolerance_m:
                continue
            angle = _wrap(myaw + math.atan2(r[1, 0], r[0, 0]))
            # Collapse identical transforms only, not physically different near-symmetric fits.
            if any(abs(_wrap(angle - a)) < 1e-7 and np.linalg.norm(offset - o) < 1e-7
                   for o, a, _ in candidates):
                continue
            used = [(h["id"], mate_holes[j]["id"]) for h, j in zip(held_holes, indices)]
            candidates.append((offset, angle, used))
        return candidates

    @staticmethod
    def _choose_hole_fit(candidates, offset_key, *, registered=False, preferred_yaw=0., issues=None):
        prefix = "[RSI_HOLE_REGISTER] outline-compatible prior; " if registered else ""
        if not candidates:
            raise PredictionError(prefix + "[RSI_HOLE_MATCH] no rigid planar fit within sensor tolerance; "
                                  "reobserve features or correct the requested yaw/offset/selection")
        # Minimise the held object's rotation. Stable ties preserve template frame
        # order (primary before half-turn), then the sorted feature-id traversal.
        # Rounding removes numerical SVD noise from otherwise identical rotations.
        ranked = sorted(candidates, key=lambda c: round(abs(_wrap(c[1] - preferred_yaw)), 10))
        if len(ranked) > 1 and issues is not None:
            alternatives = [{"yaw": a, "yawDeg": math.degrees(a), offset_key: o.tolist(),
                             "pairs": pairs} for o, a, pairs in ranked]
            issues.append(prefix + f"[RSI_YAW_AMBIGUOUS] {len(ranked)} geometric alternatives: {alternatives}; "
                          "using the first candidate by minimum preferred-heading rotation, then stable template/feature order. "
                          "This default is not observed disambiguation. Verify after release: retract and obtain fresh views of both parts. "
                          "Compare relative centres AND visible asymmetric features with the hypotheses. "
                          "Only if independent evidence rejects this fit and supports another, "
                          "re-identify, pick again and re-place using another listed candidate's world yaw "
                          "(radians) and offset in the on-surface frame. hole/heldHole override catalogue pairing. "
                          "An undirected outer axis cannot resolve a half turn. If the features and relative centres "
                          "are identical under both hypotheses, do not blindly re-pick or alternate; directed yaw "
                          "remains unknown. Keep verified parts and their supports undisturbed; unknown evidence is not success")
        offset, angle, used = ranked[0]
        return offset.tolist(), angle, used

    if not _assembly_enabled():
        def _planar_mate_offset_yaw(self, held: Entity, held_holes: list[dict], mate: Entity,
                                    mate_holes: list[dict]) -> tuple[list[float], float, list[tuple[str, str]]]:
            """Held-centre offset in the mate frame and world yaw that overlays ``held_holes`` on ``mate_holes``.

            Uses tipped-pose planar hole centres, so a screw tip seats on a hub or board hole after the
            tip-down roll that the observed-feature fitter refuses.
            """
            held_pts = np.array([self._hole_planar(held, h) for h in held_holes], dtype=float)
            mate_pts = np.array([self._hole_planar(mate, h) for h in mate_holes], dtype=float)
            myaw = yaw_from_quat(mate.pose.value["q"])
            if len(held_holes) == 1 or len(mate_holes) == 1:
                # One hub onto one of several mounts: choose the mate hole nearest the held part today.
                hi = 0 if len(held_holes) == 1 else int(np.argmin(np.linalg.norm(held_pts, axis=1)))
                # toy_screw tip seats on the shaft axis once tip-down; ignore a sideways tip's planar
                # wobble so the hole gets the upright centre, not the tipped tip marker.
                if held.category.value == "toy_screw":
                    held_pts = held_pts.copy()
                    held_pts[hi] = [0.0, 0.0]
                hx, hy = held.pose.value["p"][0], held.pose.value["p"][1]
                mx, my = mate.pose.value["p"][0], mate.pose.value["p"][1]
                dx, dy = hx - mx, hy - my
                lx = math.cos(-myaw) * dx - math.sin(-myaw) * dy
                ly = math.sin(-myaw) * dx + math.cos(-myaw) * dy
                mi = int(np.argmin(np.linalg.norm(mate_pts - np.array([lx, ly]), axis=1)))
                yaw_rel = 0.0
                c, s = math.cos(yaw_rel), math.sin(yaw_rel)
                offset = [float(mate_pts[mi][0] - (c * held_pts[hi][0] - s * held_pts[hi][1])),
                          float(mate_pts[mi][1] - (s * held_pts[hi][0] + c * held_pts[hi][1]))]
                return offset, myaw + yaw_rel, [(held_holes[hi]["id"], mate_holes[mi]["id"])]
            # Multi-hole sets of equal size: order by angle about the centroid, then a planar Kabsch step.
            n = min(len(held_holes), len(mate_holes))
            if len(held_holes) != len(mate_holes):
                # Prefer mate holes that fit this part (wing↔wing, gear↔gear, wheel↔wheel).
                mate_holes = self._compatible_mate_holes(held, held_holes, mate_holes)
                mate_pts = np.array([self._hole_planar(mate, h) for h in mate_holes], dtype=float)
                n = min(len(held_holes), len(mate_holes))
            # Polar order uses the same planar coords (not raw body xy).
            h_xy = [{"id": h["id"], "p": [float(held_pts[i][0]), float(held_pts[i][1]), 0.0]}
                    for i, h in enumerate(held_holes[:n])]
            m_xy = [{"id": h["id"], "p": [float(mate_pts[i][0]), float(mate_pts[i][1]), 0.0]}
                    for i, h in enumerate(mate_holes[:n])]
            h_ord, h_ids = self._holes_polar(h_xy)
            m_ord, m_ids = self._holes_polar(m_xy)
            if len(h_ord) != len(m_ord) or len(h_ord) == 0:
                h_c, m_c = held_pts.mean(0), mate_pts.mean(0)
                offset = [float(m_c[0] - h_c[0]), float(m_c[1] - h_c[1])]
                return offset, myaw, [(held_holes[0]["id"], mate_holes[0]["id"])]
            h_c, m_c = h_ord.mean(0), m_ord.mean(0)
            ha, ma = h_ord - h_c, m_ord - m_c
            cov = ma.T @ ha
            u, _, vt = np.linalg.svd(cov)
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[:, -1] *= -1
                r = u @ vt
            yaw_rel = float(math.atan2(r[1, 0], r[0, 0]))
            c, s = math.cos(yaw_rel), math.sin(yaw_rel)
            offset = [float(m_c[0] - (c * h_c[0] - s * h_c[1])),
                      float(m_c[1] - (s * h_c[0] + c * h_c[1]))]
            return offset, myaw + yaw_rel, list(zip(h_ids, m_ids))
        @staticmethod
        def _compatible_mate_holes(held: Entity, held_holes: list[dict], mate_holes: list[dict]) -> list[dict]:
            """Mate holes that fit the held part: category family first, else a shared id prefix."""
            family = {"airplane_wing": "wing", "airplane_propeller": "wing", "airplane_landing_gear": "gear",
                      "car_wheel": "wheel", "toy_screw": "hole"}.get(held.category.value)
            if family is not None:
                picked = [h for h in mate_holes if h["id"].startswith(family)]
                if picked:
                    return picked
            held_names = " ".join(h["id"] for h in held_holes)
            for prefix in ("wing", "gear", "wheel", "mount", "hub", "hole", "tip"):
                if prefix in held_names:
                    picked = [h for h in mate_holes if h["id"].startswith(prefix)]
                    if picked:
                        return picked
            return mate_holes

        @staticmethod
        def _holes_polar(holes: list[dict]) -> tuple[np.ndarray, list[str]]:
            """Hole XY ordered counter-clockwise about their centroid, with matching ids."""
            pts = np.array([[h["p"][0], h["p"][1]] for h in holes], dtype=float)
            c = pts.mean(0)
            order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
            return pts[order], [holes[i]["id"] for i in order]

    def _place_roll(self, params: dict) -> float | None:
        """Wrist roll for place, or None to leave the tool upright. Mutually exclusive with ``flip``."""
        if params.get("roll") is None:
            return None
        roll = float(params["roll"])
        limit = self.arm.geometry.wrist_roll_max
        if abs(roll) < 0.05:
            raise PredictionError(f"roll {roll:.2f} rad is too small; omit roll to leave the tool upright")
        if abs(roll) > limit:
            raise PredictionError(f"roll {roll:.2f} rad is outside +-{limit:.2f}")
        return roll

    def _turn_over_plan(self, es: SceneState, held: Entity, approach: dict, height: float, surface: float,
                        area: Box2D) -> dict:
        """For ``flip_in_air``: ``turnLift``, where the held object is turned over above its spot
        from the ``approach`` dock, and ``lift``, the lowest height the arm then brings it down to,
        at most ``flip_drop_max`` above ``height`` (where it would be set down on ``surface``, the
        top of footprint ``area``)."""
        cfg = self.config
        reach = approach["reach"]
        heading = np.array([math.cos(approach["yaw"]), math.sin(approach["yaw"])])
        edge = float(min((area.corners() - np.array(approach["dock"][:2])) @ heading))
        # Prefer the plan's carry pitch, then the max: FK of a loaded USD posture can read 0 while
        # the piece was taken tilted most (``flip_in_air``), which would refuse a valid place.
        pitch = float(approach.get("wristPitch") or self._held_pitch(es)[0] or 0.0)
        if self.config.flip_in_air:
            pitch = max(pitch, self.arm.geometry.wrist_pitch_max)
        if pitch < cfg.flip_pitch_min:
            raise PredictionError(f"{held.id} was taken with the tool tilted {pitch:.2f} rad; turning it over needs it "
                                  f"taken tilted at least {cfg.flip_pitch_min:.2f} rad: put it down and pick it again "
                                  "with flip")
        turn = min(self.lift_max, height + cfg.flip_turn_above)
        yaw = approach.get("wristYaw", self._arm_joints(es).get("wrist_yaw", 0.0))
        low = self.arm.turn_over(turn, reach, pitch, height, surface, edge, wrist_yaw=yaw)
        if low is None:
            raise PredictionError(f"the arm cannot turn {held.id} over {reach:.2f} m out")
        if low - height > cfg.flip_drop_max:
            raise PredictionError(f"turned over, {held.id} comes down only to {low - height:.2f} m above where it is "
                                  f"set down; it would drop more than {cfg.flip_drop_max:.2f} m")
        # A dock that lands short (dock_tol is 6 cm) must still hold the lowered pose with the tool
        # tilted; raise the release height into the USD envelope for that short reach.
        short = max(0.10, reach - 0.06)
        while low < turn - 1e-9 and not self.arm.reachable(low, short, wrist_yaw=yaw, wrist_pitch=pitch):
            low = min(turn, low + 0.02)
        # Prefer the lowest release the short-reach envelope allows (a hard 0.92 m floor left a
        # long drop that bounced pieces onto neighbours).
        floor = self.arm.min_lift_for(short, pitch, wrist_yaw=yaw)
        if floor is not None:
            low = max(low, floor + 0.02)
        else:
            low = max(low, self.config.tilted_carry_floor)
        return {"turnLift": turn, "lift": low}

    if _assembly_enabled():
        def _grip_spot(self, es: SceneState, spot: tuple[float, float], dock_yaw: float, wrist_turn: float,
                       flip: bool) -> tuple[float, float]:
            """Where the gripper goes for the held object's centre to land on ``spot`` with the base at
            ``dock_yaw`` and the wrist turned ``wrist_turn`` further: an object taken off-centre (a lid
            by its edge) hangs off the gripper by an offset that turns with the base and the wrist, and
            turning it over (``flip``) mirrors it across the arm."""
            lx, ly, _, _, _ = self._held_relative(es)
            ox, oy = lx - (self.tool_offset + self._arm_joints(es).get("reach", 0.0)), ly - self.lateral
            if flip:
                oy = -oy
            a = dock_yaw + wrist_turn
            return spot[0] - (math.cos(a) * ox - math.sin(a) * oy), spot[1] - (math.sin(a) * ox + math.cos(a) * oy)
    else:
        def _grip_spot(self, es: SceneState, spot: tuple[float, float], dock_yaw: float, wrist_turn: float,
                       flip: bool, *, tool_over_spot: bool = False,
                       tool_roll: float | None = None) -> tuple[float, float]:
            """Where the gripper goes for the held object's centre to land on ``spot`` with the base at
            ``dock_yaw`` and the wrist turned ``wrist_turn`` further: an object taken off-centre (a lid
            by its edge) hangs off the gripper by an offset that turns with the base and the wrist, and
            turning it over (``flip``) mirrors it across the arm.

            ``tool_over_spot`` skips the hold offset and aims the gripper pinch at ``spot``. Prefer
            ``tool_roll`` instead for tip-down drive/insert: after ±π/2 the bit/tip hangs under the
            body centre, so zeroing the whole hold (including reach-axis) leaves the tip beside the
            target whenever the grasp was off-centre along the arm.

            ``tool_roll`` about the reach: ±π/2 collapses the lateral hold into vertical (stand a
            sideways screw / driver); ±π mirrors the lateral hold like ``flip``.
            """
            if tool_over_spot:
                ox = oy = 0.0
            else:
                lx, ly, _, _, _ = self._held_relative(es)
                ox, oy = lx - (self.tool_offset + self._arm_joints(es).get("reach", 0.0)), ly - self.lateral
                if flip:
                    oy = -oy
                if tool_roll is not None:
                    mag = abs(float(tool_roll))
                    if abs(mag - math.pi / 2) <= 0.35:
                        # Lateral offset becomes height once the shaft stands; only reach-axis hold remains.
                        oy = 0.0
                    elif abs(mag - math.pi) <= 0.35:
                        oy = -oy
            a = dock_yaw + wrist_turn
            return spot[0] - (math.cos(a) * ox - math.sin(a) * oy), spot[1] - (math.sin(a) * ox + math.cos(a) * oy)

    def _held_pitch(self, es: SceneState) -> list[float]:
        """The tool pitch the held object was taken at, the only one it is carried and set down at."""
        return [self._arm_joints(es).get("wrist_pitch", 0.0)]

    def _grip_approach(self, es: SceneState, anchor: Entity, held: Entity, spot: tuple[float, float], height: float,
                       wrist_turn: Callable[[float], float], flip: bool,
                       heading_issue: Callable[[float], str | None] | None = None,
                       lifts: Sequence[float] | None = None,
                       tool_roll: float | None = None, exact_rotation: bool = False,
                       tool_over_spot: bool = False, endpoint_offset: np.ndarray | None = None,
                       fixed_pitch: float | None = None, record_path: bool = False,
                       dock_clear: set[str] | None = None,
                       mouth_only: bool = False) -> tuple[dict, tuple[float, float]]:
        """The approach that brings the held object's centre over ``spot``, and the gripper's spot
        for it: on each side of the support, where the gripper goes for the heading docked there.

        ``tool_roll`` is the wrist roll held through the approach (``flip`` without ``flip_in_air``
        uses π; a place ``roll`` uses that angle); without it the current roll is kept.
        ``tool_over_spot`` aims the gripper pinch at ``spot``; tip-down drive/insert should leave
        it false and pass ``tool_roll`` so reach-axis hold still shifts the gripper.
        ``endpoint_offset`` is a tool endpoint in the current gripper frame; ``fixed_pitch``
        restricts the candidate tilt. ``record_path`` retains the checked approach waypoints
        and also checks the press heights and reverse withdrawal. Other placements use
        ``tool_roll`` to preserve the reach-axis grasp offset.
        ``dock_clear`` / ``mouth_only`` are forwarded to :meth:`_approach` (open-drawer place).
        """
        def grip_at(heading: float) -> tuple[float, float]:
            try:
                turn = wrist_turn(heading)
            except PredictionError:
                turn = 0.0  # a side the wrist cannot turn at is refused by heading_issue
            if endpoint_offset is not None:
                rotation = (matrix_from_quat(quat_from_yaw(heading))
                            @ self.arm.tool_rotation(current.get('wrist_yaw', 0.) + turn, roll, fixed_pitch or 0.))
                offset = rotation @ endpoint_offset
                return spot[0] - float(offset[0]), spot[1] - float(offset[1])
            if exact_rotation:
                lx,ly,*_ = self._held_relative(es)
                offset = np.array([lx-self.tool_offset-current.get('reach',0.), ly-self.lateral,
                                   -self._hold_dz(es,held)])
                pitch = current.get('wrist_pitch',0.)
                r0 = self.arm.tool_rotation(current.get('wrist_yaw',0.), current.get('wrist_roll',0.),pitch)
                r1 = self.arm.tool_rotation(current.get('wrist_yaw',0.)+turn,roll,pitch)
                local = r0.T @ offset
                if _assembly_enabled():
                    from steward.ego import placement_body_frame
                    frame = held.state_vars.get('assemblyGraspFrame')
                    if placement_body_frame.enabled() and frame:
                        local = np.asarray(frame.value['offsetM'])
                moved = matrix_from_quat(quat_from_yaw(heading)) @ r1 @ local
                return spot[0]-float(moved[0]), spot[1]-float(moved[1])
            if _assembly_enabled():
                return self._grip_spot(es, spot, heading, turn, flip)
            # ``flip`` already mirrors the lateral hold once; its π tool roll must not mirror it back.
            return self._grip_spot(es, spot, heading, turn, flip, tool_over_spot=tool_over_spot,
                                  tool_roll=None if flip else tool_roll)

        current = self._arm_joints(es)
        start_joints = {j.id: j.q.value[0] for j in self._self(es).rigid.joints if j.q.value}
        roll = current.get("wrist_roll", 0.0) if tool_roll is None else tool_roll

        def wrist_at(heading: float) -> tuple[float, float]:
            return (current.get("wrist_yaw", 0.0) + wrist_turn(heading), roll)

        checked_paths = {}

        def path(heading: float, reach: float, near: float, pitch: float) -> bool:
            # Driving preserves the arm's base-relative posture; these stages begin after docking.
            # The carrying posture may lie outside the planning range: the path starts at the nearest
            # posture in range, and its first waypoint is still solved continuously from the encoders.
            yaw, roll = wrist_at(heading)
            g = self.arm.geometry
            at = {"wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, **current}
            at["reach"] = min(max(at["reach"], g.reach_min), g.reach_max)
            at["lift"] = min(max(at["lift"], g.lift_min), g.lift_max)
            targets = [at]
            stages = [{"reach": near}, {"wrist_yaw": yaw}, {"wrist_pitch": pitch},
                      {"wrist_roll": roll}, {"lift": (lifts or [height])[0]}, {"reach": reach}]
            if record_path:
                # Raise with the horizontal load before standing the driver, then extend.
                stages = [{"reach": near}, {"wrist_yaw": yaw}, {"lift": height},
                          {"wrist_pitch": pitch}, {"wrist_roll": roll}, {"reach": reach}]
            waypoints = [dict(at)]
            for change in stages + [{"lift": h} for h in (lifts or [height])[1:]]:
                end = {**at, **change}
                steps = max(1, *(math.ceil(abs(end[k] - at[k]) /
                                          (self.config.lift_check_step if k in ("lift", "reach")
                                           else self.config.wrist_check_step)) for k in change))
                targets.extend({k: at[k] + (end[k] - at[k]) * i / steps for k in at} for i in range(1, steps + 1))
                at = end
                waypoints.append(dict(at))
            # The reverse approach is the checked loaded withdrawal after the press.
            if record_path:
                targets += list(reversed(targets[:-1]))
            ok = self.arm.reachable_path(targets, start_joints=start_joints)
            if ok:
                checked_paths[(heading, reach, near, pitch)] = waypoints[:len(stages) + 1]
            return ok

        hold_pitch = self._held_pitch(es)
        if fixed_pitch is not None:
            hold_pitch = [fixed_pitch]
        elif flip and self.config.flip_in_air:
            hold_pitch = [self.arm.geometry.wrist_pitch_max]
        # After a tilted pick the skill untilts on exit: FK then reports ~0 while a deep place/pour
        # dock still sits past the tool-down envelope. Try tool-down first, then ``pitch_for``.
        elif abs(float(hold_pitch[0])) < 1e-3:
            hold_pitch = [0.0, None]
        oblique = False
        if _assembly_enabled():
            from steward.ego import directed_orientation
            orientation = held.state_vars.get('orientation')
            record = ((orientation.value or {}).get('stationaryAssembly') or {}) if orientation else {}
            oblique = bool(directed_orientation.enabled() and record.get('edgeCorrectionTarget', {}).get('yawDeltaRad'))
        approach = self._approach(es, anchor, grip_at, height, {held.id}, heading_issue=heading_issue,
                                  pitches=hold_pitch, lifts=lifts, wrist=wrist_at,
                                  approach_path=None if flip and self.config.flip_in_air else path,
                                  dock_clear=dock_clear, mouth_only=mouth_only, oblique=oblique)
        if record_path:
            approach['armApproach'] = checked_paths[(approach['yaw'], approach['reach'],
                                                     approach['retractReach'], approach.get('wristPitch', 0.))]
        return approach, grip_at(approach["yaw"])

    @staticmethod
    def _side_screw_holes(holes: list) -> list:
        """Holes whose body normals are mostly horizontal (side mounts); available in every profile."""
        return [h for h in holes if abs(float((h.get("n") or [0.0, 0.0, 1.0])[2])) < 0.5]

    def _final_place_quat(self, es: SceneState, held: Entity, dock_yaw: float,
                          wrist_yaw: float, wrist_roll: float) -> list[float]:
        """World orientation of the held object after docking at ``dock_yaw`` with wrist yaw/roll."""
        from steward.math3d import quat_conj, quat_from_axis_angle, quat_from_yaw, quat_mul
        _, _, ryaw = self._robot_xy_yaw(es)
        joints = self._arm_joints(es)
        g_now = quat_mul(quat_from_yaw(float(ryaw)),
                         quat_mul(quat_from_yaw(float(joints.get("wrist_yaw", 0.0))),
                                  quat_from_axis_angle([1.0, 0.0, 0.0], float(joints.get("wrist_roll", 0.0)))))
        held_local = quat_mul(quat_conj(g_now), held.pose.value["q"])
        g_final = quat_mul(quat_from_yaw(float(dock_yaw)),
                           quat_mul(quat_from_yaw(float(wrist_yaw)),
                                    quat_from_axis_angle([1.0, 0.0, 0.0], float(wrist_roll))))
        return quat_mul(g_final, held_local)

    def _side_lying_posture(self, es: SceneState, held: Entity, dock_yaw: float,
                            wrist_yaw: float, wrist_roll: float):
        """(best side-hole up-dot, predicted resting height, max dimension) for a place pose."""
        from steward.math3d import quat_rotate
        q = self._final_place_quat(es, held, dock_yaw, wrist_yaw, wrist_roll)
        geom = held.rigid.links[0].geometry["collision"][0]
        sx, sy, sz = [float(v) for v in geom["size"]]
        axes = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        height = sum(abs(quat_rotate(q, a)[2]) * s for a, s in zip(axes, (sx, sy, sz)))
        up = 0.0
        for hole in self._side_screw_holes(self._screw_holes(held)):
            n = hole.get("n") or [0.0, 0.0, 1.0]
            d = float(quat_rotate(q, [float(n[0]), float(n[1]), float(n[2])])[2])
            if hole.get("through"):
                d = abs(d)
            up = max(up, d)
        return up, height, max(sx, sy, sz)

    def _plan_side_lying_place(self, es: SceneState, held: Entity, approach: dict, plan: dict,
                               place_roll, yaw_goal, params: dict) -> dict:
        """Lay a side-hole part (car body) on its side with a mount up — long axis horizontal.

        Wrist roll spins about the gripper reach axis; rolling a flat body with its long axis
        across the reach stands it on end.  Search yaw x roll from the actual grasp so a wheel
        mount faces up AND the resting height is a side face (not the long dimension); record the
        chosen yaw/roll in the plan.  Explicit roll/yaw that cannot achieve this is refused.
        """
        from steward.math3d import yaw_from_quat
        dock = float(approach["yaw"])
        base_yaw = yaw_from_quat(held.pose.value["q"])
        joints = self._arm_joints(es)
        has_roll = params.get("roll") is not None
        has_yaw = params.get("yaw") is not None
        yaws = [float(yaw_goal)] if has_yaw else [base_yaw + k * math.pi / 2 for k in range(4)]
        rolls = [float(place_roll)] if has_roll else [math.pi / 2, -math.pi / 2]
        best = None
        for yaw_c in yaws:
            try:
                wy = self._wrist_for(es, held, yaw_c, dock, False)
            except PredictionError:
                continue
            for roll_c in rolls:
                up, height, mx = self._side_lying_posture(es, held, dock, wy, roll_c)
                if up >= 0.5 and height <= 0.85 * mx:
                    score = (height, -up)
                    if best is None or score < best[0]:
                        best = (score, yaw_c, wy, roll_c, up, height, mx)
        if best is None:
            if params.get("alignHoles") is False:
                # Explicit escape hatch: an ordinary (non-mating) placement may set a side-hole
                # part down in the roll/yaw asked for — as-is for a later re-grasp, or standing
                # upright as the finished model (the final pose is not an assembly station).
                plan["sideLyingSkipped"] = "alignHoles=false: ordinary placement without side-lying"
                return plan
            wy0 = float(plan.get("wristYaw", joints.get("wrist_yaw", 0.0)))
            wr0 = float(place_roll if has_roll else joints.get("wrist_roll", 0.0))
            up0, h0, mx0 = self._side_lying_posture(es, held, dock, wy0, wr0)
            hint = ("omit roll and yaw to let the planner choose a side-lying (yaw, roll)"
                    if (has_roll or has_yaw)
                    else "grasp it while docked on the part's end side (e.g. the table's west/east edge facing along its long axis) so wrist roll tips about the long axis, then place with roll omitted")
            raise PredictionError(
                f"{held.id} would not rest on its side with a screw mount up after this place "
                f"(predicted height {h0:.3f} m vs max dim {mx0:.3f} m, holes upDot {up0:.2f}); {hint}")
        _, yaw_c, wy, roll_c, up, height, mx = best
        plan["wristYaw"] = wy
        plan["wristRoll"] = roll_c
        pt = plan.get("placementTarget")
        if isinstance(pt, dict):
            pt["yawRad"] = float(yaw_c)
            pt["planar"] = False
        else:
            hbox, hb, ht = entity_box(held)
            plan["placementTarget"] = {"yawRad": float(yaw_c), "sizeM": [2 * hbox.hx, 2 * hbox.hy, ht - hb],
                                       "support": None, "planar": False,
                                       "partCategory": held.category.value}
        plan["sideLyingPlan"] = {"yawRad": round(float(yaw_c), 4), "rollRad": round(float(roll_c), 4),
                                 "predictedHeightM": round(float(height), 4), "holeUpDot": round(float(up), 3)}
        return plan

    def _wrist_for(self, es: SceneState, held: Entity, yaw: float, dock_yaw: float, flip: bool = False) -> float:
        """Wrist yaw that sets the held object down at heading ``yaw`` with the base at ``dock_yaw``.
        Turning it over (``flip``: a half roll about the gripper axis at heading a) maps a heading h
        to 2a - h, so the object's offset from the gripper axis changes sign."""
        _, _, ryaw = self._robot_xy_yaw(es)
        wrist = self._arm_joints(es).get("wrist_yaw", 0.0)
        relative = yaw_from_quat(held.pose.value["q"]) - ryaw - wrist
        target = _wrap(yaw - dock_yaw + relative) if flip else _wrap(yaw - dock_yaw - relative)
        if _assembly_enabled():
            from steward.ego import directed_orientation
            if directed_orientation.enabled():
                directed = directed_orientation.wrist_target(self, es, held, yaw, dock_yaw, flip)
                if directed is not None: target = directed
        if abs(target) > self.arm.geometry.wrist_yaw_max:
            raise PredictionError(f"heading {math.degrees(yaw):.0f} deg needs a wrist turn of {math.degrees(target):.0f} deg, "
                                  f"beyond +-{math.degrees(self.arm.geometry.wrist_yaw_max):.0f}")
        return target

    def _predict_pour(self, es: SceneState, params: dict) -> dict:
        """Tip the held ``pourable`` container over a support surface so its contents fall out
        there, then hold it upright again (the container stays in the gripper)."""
        held = self._held(es)
        if held is None:
            raise PredictionError("the gripper is not holding anything")
        if not self._affords(held, "pourable"):
            raise PredictionError(f"{held.id} ({held.category.value}) cannot be poured")
        support = es.find(params.get("on", ""))
        if support is None or not self._affords(support, "support-surface"):
            raise PredictionError(f"unknown support surface {params.get('on')!r}")
        sbox, _, top = entity_box(support)
        held_box, hb, ht = entity_box(held)
        sides = [2 * max(b.hx, b.hy) for b in (entity_box(c)[0] for c in self._contents(es, held))]
        spill = max(held_box.hx, held_box.hy) + self.config.pour_spill_sizes * max(sides, default=0.0)
        if min(sbox.hx, sbox.hy) < spill:
            raise PredictionError(f"{support.id} is too small to pour {held.id} on: the contents could slide over "
                                  f"its edge (a spot {spill:.2f} m from every edge is needed)")
        spot, issues = self._choose_spot(es, support, sbox, held, held_box, params.get("offset"), held_box.yaw,
                                         float(params.get("clearance", 0.015)), edge_keep=spill)
        height = top + (ht - hb) / 2 + self.config.pour_clearance + self._hold_dz(es, held)
        approach, grip = self._grip_approach(es, self._anchor(es, support), held, spot, height, lambda _: 0.0, False)
        roll = float(params.get("roll", self.config.pour_roll))
        if not (0.3 <= abs(roll) <= self.arm.geometry.wrist_roll_max):
            raise PredictionError(f"roll {roll:.2f} rad is outside [0.3, {self.arm.geometry.wrist_roll_max}]")
        # The container tips about its edge across the arm: half its extent across the docked heading.
        rel = held_box.yaw - approach["yaw"]
        pivot = abs(math.sin(rel)) * held_box.hx + abs(math.cos(rel)) * held_box.hy
        rise = self.config.pour_rise
        if height + pivot + rise > self.lift_max:
            raise PredictionError(f"tipping {held.id} about its edge needs a lift of {height + pivot + rise:.2f} m, "
                                  f"above {self.lift_max} m")
        # How far the wrist can tip it depends on where the arm holds it: tip as far as the whole
        # motion (the lift rising with the tip, then by ``pour_rise``, and back upright; see the
        # skill) stays within the arm's reach. It tips over either edge alike, so unless the caller
        # chose a side the other one is tried too: from some postures one way turns the wrist
        # against its stop (joint6 on the Piper).
        # Prefer the approach pitch (``pitch_for`` after an untilted carry) over live FK: pour docks
        # past ~0.50 m must keep that tilt through the tip, not re-plan tool-down.
        pitch = float(approach.get("wristPitch") or self._held_pitch(es)[0] or 0.0)
        current = self._arm_joints(es)
        yaw = current.get("wrist_yaw", 0.0)
        _, _, base_yaw = self._robot_xy_yaw(es)
        current_tool = matrix_from_quat(quat_from_yaw(base_yaw)) @ self.arm.tool_rotation(
            yaw, current.get("wrist_roll", 0.0), current.get("wrist_pitch", 0.0))
        held_up = current_tool.T @ matrix_from_quat(held.pose.value["q"])[:, 2]

        def container_tilt(r: float) -> float:
            up = self.arm.tool_rotation(yaw, r, pitch) @ held_up
            return math.acos(float(np.clip(up[2], -1.0, 1.0)))

        def tips(r: float) -> bool:
            steps = max(1, math.ceil(abs(r) / self.config.pour_check_step))
            rises = max(1, math.ceil(rise / self.config.lift_check_step))

            def at(k: int, up: float) -> dict:
                return {"lift": height + pivot * abs(math.sin(r * k / steps)) + up, "reach": approach["reach"],
                        "wrist_yaw": yaw, "wrist_roll": r * k / steps, "wrist_pitch": pitch}

            return self.arm.reachable_path([at(k, 0.0) for k in range(steps + 1)]
                                           + [at(steps, rise * j / rises) for j in range(1, rises + 1)]
                                           + [at(k, rise) for k in range(steps - 1, -1, -1)])

        def farthest(r: float) -> float | None:
            """The largest requested wrist roll with sufficient container tilt and a continuous path."""
            sign = 1.0 if r >= 0 else -1.0
            while abs(r) >= 0.3:
                if container_tilt(r) >= self.config.pour_roll_min and tips(r):
                    return r
                r -= sign * 0.1
            return None

        wanted = roll
        for side in ([roll] if "roll" in params else [roll, -roll]):
            roll = farthest(side)
            if roll is not None:
                break
        if roll is None:
            raise PredictionError(f"holding {held.id} {approach['reach']:.2f} m out, no continuous pour path "
                                  f"within wrist roll {abs(wanted):.2f} rad tilts the container at least "
                                  f"{self.config.pour_roll_min:.2f} rad from upright; change the grasp or pour "
                                  "spot, or take the contents out one by one")
        if abs(abs(wanted) - abs(roll)) > 1e-6:
            issues.append(f"pouring {held.id} uses wrist roll {roll:.1f} rad here (asked {wanted:.1f})")
        plan = {**approach, "object": held.id, "support": support.id, "spot": list(spot), "gripSpot": list(grip),
                "lift": height, "roll": roll, "containerTilt": container_tilt(roll),
                "pivot": pivot, "pourS": self.config.pour_hold_s, "rise": rise,
                "gentle": True}
        # Deep pour docks must keep the planned tilt through tip and exit (tool-down tops out ~0.50 m).
        if abs(pitch) >= 1e-3:
            plan["wristPitch"] = float(pitch)
        return self._receipt(es, "pour", params, 0.1, issues, plan)

    if not _assembly_enabled():
        @staticmethod
        def _screwdriver_bit_down_dot(held: Entity) -> float:
            """World-up component of the screwdriver bit axis (body +x); −1 = bit straight down."""
            from steward.math3d import quat_rotate
            return float(quat_rotate(held.pose.value["q"], [1.0, 0.0, 0.0])[2])

        def _gripper_quat(self, es: SceneState) -> list[float]:
            """World quaternion of the steward-bot gripper from base yaw and wrist encoders."""
            from steward.math3d import quat_from_axis_angle, quat_from_yaw, quat_mul
            _, _, ryaw = self._robot_xy_yaw(es)
            joints = self._arm_joints(es)
            wy = float(joints.get("wrist_yaw", 0.0))
            wr = float(joints.get("wrist_roll", 0.0))
            # Wrist yaw about world Z, then roll about the gripper reach axis (+x).
            return quat_mul(quat_from_yaw(ryaw),
                            quat_mul(quat_from_yaw(wy), quat_from_axis_angle([1.0, 0.0, 0.0], wr)))

        def _screwdriver_bit_in_gripper(self, es: SceneState, held: Entity) -> list[float]:
            """Unit body +x (bit axis) of ``held`` expressed in the current gripper frame.

            Wrist roll tips gripper ±y toward ±world-Z; it spins about gripper +x. A bit along ±y can
            be stood tip-down by roll alone; a bit along ±x cannot (yaw only turns the roll axis).
            """
            from steward.math3d import quat_conj, quat_mul, quat_rotate
            held_q = quat_mul(quat_conj(self._gripper_quat(es)), held.pose.value["q"])
            return quat_rotate(held_q, [1.0, 0.0, 0.0])

        def _screwdriver_side_cost(self, target: Entity) -> Callable[[float], float]:
            """Soft path penalty (metres) preferring docks perpendicular to the screwdriver shaft.

            Fully end-on adds ~10 m so a broadside table edge wins even when ~1–3 m longer. Soft
            fallback still allows end-on when every broadside dock is blocked; ``drive_screw`` then
            refuses until the shaft is placed across a reachable edge.
            """
            oyaw = yaw_from_quat(target.pose.value["q"])

            def cost(heading: float) -> float:
                return 10.0 * abs(math.cos(heading - oyaw))

            return cost

        def _screwdriver_broadside_issue(
                self, target: Entity,
                prior: Callable[[float], str | None] | None = None) -> Callable[[float], str | None]:
            """Reject docks more end-on than broadside to the screwdriver shaft (|cos| > 1/√2)."""
            oyaw = yaw_from_quat(target.pose.value["q"])

            def issue(heading: float) -> str | None:
                if prior is not None:
                    early = prior(heading)
                    if early:
                        return early
                if abs(math.cos(heading - oyaw)) > 0.7071:
                    return (f"end-on to {target.id} shaft (bit would lie on wrist-roll); "
                            "approach from the side so the shaft crosses the fingers")
                return None

            return issue

        def _drive_stand_from_grasp(self, es: SceneState, held: Entity,
                                    params: dict) -> tuple[float | None, Callable[[float], float], str]:
            """Wrist roll (and no yaw change) that stands the held screwdriver bit-down, or raise.

            :returns: ``(wrist_roll or None if already down, wrist_turn delta fn, stand issue text)``.
            :raises PredictionError: bit lies on the roll axis (re-pick from the side) or bad ``roll``.
            """
            bit_dot = self._screwdriver_bit_down_dot(held)
            if bit_dot < -0.7:
                return None, (lambda _d: 0.0), "screwdriver already bit-down; press without re-tipping"
            if bit_dot > 0.7:
                stand = math.pi if params.get("roll") is None else float(params["roll"])
                if abs(abs(stand) - math.pi) > 0.35:
                    raise PredictionError(
                        f"screwdriver bit points up; use roll=π to invert bit-down (got {stand:.2f})")
                return stand, (lambda _d: 0.0), (
                    f"screwdriver bit was up; roll={stand:.3f} to invert bit-down, then press")

            bx, by, _bz = self._screwdriver_bit_in_gripper(es, held)
            mag = abs(self.config.drive_stand_roll)
            # Roll about gripper +x tips ±y toward ±Z: wr=−π/2 sends +y → −Z.
            if abs(by) >= 0.5 and abs(by) >= abs(bx) - 1e-9:
                if params.get("roll") is not None:
                    stand = float(params["roll"])
                    if abs(abs(stand) - mag) > 0.35:
                        raise PredictionError(
                            f"drive_screw roll must be about ±π/2 so the bit points down (got {stand:.2f})")
                else:
                    stand = -math.copysign(mag, by if abs(by) > 1e-9 else 1.0)
                return stand, (lambda _d: 0.0), (
                    f"roll={stand:.3f} about reach so bit (along gripper y) points down, then press")

            raise PredictionError(
                f"{held.id} shaft lies along the gripper reach (bitGrip=[{bx:.2f}, {by:.2f}]); "
                "wrist roll only spins it. Place the screwdriver and pick it from the side so the "
                "shaft crosses the fingers, then drive_screw again")

        @staticmethod
        def _screw_head_up_dot(screw: Entity) -> float:
            """World-up component of the screw head axis (body +z); +1 = head up / tip into the hole."""
            from steward.math3d import quat_rotate
            return float(quat_rotate(screw.pose.value["q"], [0.0, 0.0, 1.0])[2])

        def _holed_part_under_screw(self, es: SceneState, target: Entity) -> Entity | None:
            """A part with screw holes whose top the screw rests on (board under a screw on a table)."""
            support = self._support_of(es, target)
            if support is not None and self._screw_holes(support):
                return support
            _, screw_bottom, _ = entity_box(target)
            best: tuple[float, Entity] | None = None
            for ent in es.entities:
                if ent.id == target.id or ent.role == "self" or not self._screw_holes(ent):
                    continue
                _, _, top = entity_box(ent)
                # Tall easy-mode screws (~6 cm) may sit a little proud or sunk in a large hole.
                if screw_bottom < top - 0.02 or screw_bottom > top + 0.08:
                    continue
                dist, _ = self._screw_hole_planar_distance(target, ent)
                if best is None or dist < best[0]:
                    best = (dist, ent)
            return best[1] if best is not None else support

        def _screw_hole_planar_distance(self, screw: Entity, mate: Entity) -> tuple[float, str | None]:
            """Planar distance from ``screw`` centre to the nearest hole on ``mate``, and that hole id."""
            holes = self._screw_holes(mate)
            if not holes:
                return math.inf, None
            myaw = yaw_from_quat(mate.pose.value["q"])
            sx, sy = mate.pose.value["p"][0], mate.pose.value["p"][1]
            tx, ty = screw.pose.value["p"][0], screw.pose.value["p"][1]
            dx, dy = tx - sx, ty - sy
            lx = math.cos(-myaw) * dx - math.sin(-myaw) * dy
            ly = math.sin(-myaw) * dx + math.cos(-myaw) * dy
            best_id, best_dist = None, math.inf
            for hole in holes:
                hx, hy = self._hole_planar(mate, hole)
                dist = math.hypot(lx - hx, ly - hy)
                if dist < best_dist:
                    best_dist, best_id = dist, hole["id"]
            return best_dist, best_id

        def _ensure_screw_seated_for_drive(self, es: SceneState, target: Entity) -> tuple[Entity, list[str]]:
            """Refuse drive unless the screw stands tip-down in a hole with head up.

            :returns: ``(holed_part, issues)`` noting which hole it seats in.
            """
            mate = self._holed_part_under_screw(es, target)
            if mate is None or not self._screw_holes(mate):
                raise PredictionError(
                    f"{target.id} is not on a part with screw holes; "
                    "place the screw tip-down into a holed part first")
            head_up = self._screw_head_up_dot(target)
            if head_up < 0.7:
                raise PredictionError(
                    f"{target.id} is not upright with head up (headUpDot={head_up:.2f}); "
                    "place the screw tip-down into the hole (axis vertical, head facing up), "
                    "then call ego_observe so tipSource=observed before drive_screw")
            best_dist, best_id = self._screw_hole_planar_distance(target, mate)
            # Oversized board holes (~4 cm across): allow ~5 cm planar miss before refusing drive.
            if best_dist > 0.05:
                raise PredictionError(
                    f"{target.id} is not in a screw hole on {mate.id} "
                    f"(nearest {best_id} is {best_dist * 100:.1f} cm away); "
                    "place the screw tip-down into the hole first")
            return mate, [f"{target.id} seated in {mate.id}/{best_id} tip-down head-up"]

        def _is_held_driver_drive(self, es: SceneState, params: dict) -> bool:
            """Whether ``drive_screw`` names a ``target`` screw for the held screwdriver.

            The empty-hand assembly drive addresses its fastener by ``screw``/``body``/``hole``.
            """
            if params.get("screw") is not None or params.get("body") is not None:
                return False
            held = self._held(es)
            return params.get("target") is not None or (held is not None and self._affords(held, "screwdriver"))

        def _predict_drive_screw(self, es: SceneState, params: dict) -> dict:
            """Stand the held screwdriver bit-down over a seated screw, press the bit onto the head, hold.

            The screwdriver stays in the gripper. ``target`` must already sit tip-down in a hole with the
            head up (runtime also requires tipSource=observed). Standing rolls about the reach axis so
            the bit (along gripper ±y) points down; if the shaft was grasped along the roll axis, predict
            refuses and asks for a side re-pick. A bit already pointing up uses roll=π.
            """
            held = self._held(es)
            if held is None:
                raise PredictionError("the gripper is not holding anything")
            if not self._affords(held, "screwdriver"):
                raise PredictionError(
                    f"{held.id} ({held.category.value}) is not a screwdriver; pick the electric screwdriver first")
            target = es.find(params.get("target", ""))
            if target is None:
                raise PredictionError(f"unknown screw target {params.get('target')!r}")
            if target.category.value != "toy_screw":
                raise PredictionError(
                    f"drive_screw target must be a toy_screw, got {target.id} ({target.category.value})")
            support, seat_issues = self._ensure_screw_seated_for_drive(es, target)
            _, _, screw_top = entity_box(target)
            spot = [float(target.pose.value["p"][0]), float(target.pose.value["p"][1])]
            anchor = self._anchor(es, support) if self._affords(support, "support-surface") else support
            if not self._affords(anchor, "support-surface"):
                under = self._support_of(es, support) if support is not None else None
                if under is not None and self._affords(under, "support-surface"):
                    anchor = under
                else:
                    anchor = self._self(es)

            def turn(_dock_yaw: float) -> str | None:
                return None

            # Stand from the grasp: wrist roll tips gripper ±y; yaw cannot move the bit off the roll axis.
            stand, _, _ = self._drive_stand_from_grasp(es, held, params)
            current = self._arm_joints(es)
            # The bit endpoint, rather than the driver centre, is the contact target.
            from steward.ego.fasten_plan import tool_estimate
            feature = tool_estimate(held, es.stamp)
            if feature is None:
                raise PredictionError("driver endpoint estimate unavailable; observe the held driver")
            rx, ry, base_yaw = self._robot_xy_yaw(es)
            c, ss = math.cos(base_yaw), math.sin(base_yaw)
            ahead = self.tool_offset + current.get('reach', 0.)
            pinch = np.array([rx + ahead*c - self.lateral*ss, ry + ahead*ss + self.lateral*c,
                              current.get('lift', held.pose.value['p'][2])])
            r0 = (matrix_from_quat(quat_from_yaw(base_yaw)) @ self.arm.tool_rotation(
                current.get('wrist_yaw', 0.), current.get('wrist_roll', 0.), current.get('wrist_pitch', 0.)))
            tip_local = r0.T @ (np.asarray(feature['tip']) - np.asarray(feature.get('grip', pinch)))
            axis_local = r0.T @ np.asarray(feature['axis'])
            desired = current.get('wrist_roll', 0.) if stand is None else stand
            rolls = [desired, -desired] if stand is not None else [desired]
            if stand is not None and abs(abs(stand) - math.pi/2) < .35 and params.get('roll') is None:
                rolls += [sign*m for m in self.config.drive_roll_candidates if m < abs(stand) for sign in (1., -1.)]
            failure = None
            for tool_roll in rolls:
                for delta in self.config.drive_yaw_offsets:
                    tool_yaw = current.get('wrist_yaw', 0.) + delta
                    if abs(tool_yaw) > self.arm.geometry.wrist_yaw_max:
                        continue
                    rotation = self.arm.tool_rotation(tool_yaw, tool_roll, 0.)
                    if float((rotation @ axis_local)[2]) > -math.cos(self.config.drive_max_tilt):
                        continue
                    bit_hang = -float((rotation @ tip_local)[2])
                    press_h = screw_top + self.config.drive_press_clearance + bit_hang
                    approach_h = press_h + self.config.drive_approach_clearance
                    try:
                        approach, grip = self._grip_approach(
                            es, anchor, held, spot, approach_h, lambda _: delta, False, turn,
                            tool_roll=tool_roll, endpoint_offset=tip_local, fixed_pitch=0.,
                            lifts=[approach_h, press_h, approach_h], record_path=True)
                    except PredictionError as exc:
                        failure = exc
                        continue
                    break
                else:
                    continue
                break
            else:
                raise PredictionError(f"no continuous bit-down drive approach: {failure or 'no admissible tool orientation'}")
            issues = seat_issues + [
                f"bit points down at yaw={tool_yaw:.3f}, roll={tool_roll:.3f}; hold {self.config.drive_hold_s:.1f}s on {target.id}; "
                "screwdriver stays in the gripper",
                f"bit aimed at screw (grip [{grip[0]:.3f}, {grip[1]:.3f}] → spot "
                f"[{spot[0]:.3f}, {spot[1]:.3f}], hang {bit_hang:.3f} m)",
            ]
            plan = {
                **approach,
                "object": held.id,
                "target": target.id,
                "support": support.id,
                "spot": list(spot),
                "gripSpot": list(grip),
                "lift": approach_h,
                "pressLift": press_h,
                "driveS": self.config.drive_hold_s,
                "gentle": True,
                "bitDown": True,
                "bitHang": bit_hang,
            }
            plan["wristRoll"] = tool_roll
            plan["wristYaw"] = tool_yaw
            plan["wristPitch"] = 0.0
            return self._receipt(es, "drive_screw", params, 0.08, issues, plan)

        def _predict_insert_screw_into_hole(self, es: SceneState, params: dict) -> dict:
            """Place a held ``toy_screw`` tip-down into a named hole, then verify (retries are executed).

            ``on`` is the holed part (board / wheel). Optional ``hole`` picks which hole. Optional
            ``maxAttempts`` (default :attr:`EsimConfig.insert_max_attempts`) is stored on the plan so
            the skill can re-pick and place again if the screw falls over or misses the hole.
            """
            held = self._held(es)
            if held is None:
                raise PredictionError("the gripper is not holding anything")
            if held.category.value != "toy_screw":
                raise PredictionError(
                    f"insert_screw_into_hole needs a toy_screw in the gripper, got {held.id} "
                    f"({held.category.value})")
            support = es.find(params.get("on", "")) if "on" in params else None
            if support is None:
                raise PredictionError(f"unknown support {params.get('on')!r}; on= the part with screw holes")
            if not self._screw_holes(support):
                raise PredictionError(
                    f"{support.id} ({support.category.value}) has no screw holes to insert into")
            if params.get("flip"):
                raise PredictionError("insert_screw_into_hole cannot flip the screw; tip must point down")
            attempts = int(params.get("maxAttempts", self.config.insert_max_attempts))
            if attempts < 1 or attempts > 8:
                raise PredictionError(f"maxAttempts must be in 1..8 (got {attempts})")
            place_params = {**params, "alignHoles": True}
            place_params.pop("maxAttempts", None)
            # Reuse place: tip-down auto-roll + hole alignment onto ``on``.
            receipt = self._predict_place(es, place_params)
            plan = dict(receipt["plan"])
            plan["insert"] = True
            plan["insertRelease"] = True
            plan["gentle"] = True
            plan["maxAttempts"] = attempts
            plan["insertParams"] = {
                "object": held.id,
                "on": support.id,
                "hole": params.get("hole"),
                "maxAttempts": attempts,
            }
            issues = [
                f"insert {held.id} tip-down into a hole on {support.id}"
                + (f" ({params['hole']})" if params.get("hole") is not None else "")
                + f"; tipSource must be observed so the wrist can stand tip-down in the hand; "
                + f"soft release then clear before retract; verify seated upright head-up, "
                + f"retry up to {attempts} times if it falls or misses",
                *receipt["issues"],
            ]
            out = self._receipt(es, "insert_screw_into_hole", params, receipt["risk"], issues, plan,
                                feasible=receipt["feasible"])
            if not receipt["feasible"]:
                out["blockers"] = receipt.get("blockers", [])
            return out

    def _predict_tighten(self, es: SceneState, params: dict) -> dict:
        """Stand the held screwdriver over a screw seated in a screw hole and turn it in.

        The screw must already sit on a part's screw hole (place seats it there); the motion is
        belief level — no thread is simulated, the estimator marks the screw fastened afterwards.

        ``params``: ``target`` (the screw), optional ``turns``."""
        held = self._held(es)
        if held is None:
            raise PredictionError("the gripper is not holding anything")
        if not self._affords(held, "screwdriver"):
            raise PredictionError(f"{held.id} ({held.category.value}) is not a screwdriver; pick the electric "
                                  "screwdriver up first, standing it upright")
        screw = es.find(params.get("target", ""))
        if screw is None:
            raise PredictionError(f"unknown target {params.get('target')!r}")
        if screw.id == held.id:
            raise PredictionError(f"{screw.id} is the held screwdriver, not a screw to tighten")
        if screw.existence < self.config.min_target_existence:
            raise PredictionError(f"{screw.existence:.2f} existence probability is too low to tighten {screw.id} "
                                  f"(under {self.config.min_target_existence:.2f}); observe it again first, "
                                  "then predict the tighten anew")
        part, hole, gap = self._screw_seat(es, screw)
        if part is None:
            raise PredictionError(f"{screw.id} is not seated on any screw hole; place it onto the part's hole first")
        issues = [f"{screw.id} sits {gap * 100:.1f} cm from {part.id}'s hole {hole['id']}"] \
            if gap > self.config.tighten_seat_radius / 2 else []
        _, _, head_top = entity_box(screw)
        held_box, hb, ht = entity_box(held)
        height = head_top + (ht - hb) / 2 + self.config.tighten_clearance + self._hold_dz(es, held)
        spot = (float(screw.pose.value["p"][0]), float(screw.pose.value["p"][1]))
        existence_risk = self.config.phantom_pick_cost * (1.0 - screw.existence)
        risk = 1.0 - (1.0 - 0.05) * (1.0 - existence_risk)
        approach, grip = self._grip_approach(es, self._anchor(es, part), held, spot, height, lambda _: 0.0, False)
        plan = {**approach, "object": held.id, "support": part.id, "target": screw.id, "part": part.id,
                "hole": hole["id"], "spot": list(spot), "gripSpot": list(grip), "lift": height,
                "turns": max(1, int(params.get("turns", self.config.tighten_turns)))}
        return self._receipt(es, "tighten", params, risk, issues, plan)

    def _screw_seat(self, es: SceneState, screw: Entity) -> tuple[Entity | None, dict | None, float]:
        """The screw hole ``screw`` sits at: the hole of some other part nearest it, within
        ``tighten_seat_radius`` of its centre and 5 cm of its height, else ``(None, None, inf)``."""
        px, py, pz = (float(v) for v in screw.pose.value["p"][:3])
        best: tuple[Entity | None, dict | None, float] = (None, None, math.inf)
        for ent in es.entities:
            if ent.id in (screw.id, es.self_id) or not self._screw_holes(ent):
                continue
            p = ent.pose.value["p"]
            yaw = yaw_from_quat(ent.pose.value["q"])
            c, s = math.cos(yaw), math.sin(yaw)
            for hole in self._screw_holes(ent):
                hx = float(p[0]) + c * float(hole["p"][0]) - s * float(hole["p"][1])
                hy = float(p[1]) + s * float(hole["p"][0]) + c * float(hole["p"][1])
                if math.hypot(hx - px, hy - py) < best[2] and abs(float(p[2]) + float(hole["p"][2]) - pz) <= 0.05:
                    best = (ent, hole, math.hypot(hx - px, hy - py))
        if best[2] > self.config.tighten_seat_radius:
            return None, None, math.inf
        return best

    def _predict_floor_place(self, es: SceneState, held: Entity, params: dict) -> dict:
        """Put the held object down on the floor with its centre at ``at``: stand behind the spot
        facing it, drive straight in from a pre-pose, lower the object to just above the floor and
        release. ``yaw`` (radians) sets the object's final heading; otherwise the robot tries
        several headings, starting with the direction it is coming from. ``flip`` requests a
        half roll before release; ``roll`` requests its explicit angle. Rotation and lowering
        must form a reachable path from the current encoders, otherwise prediction fails."""
        cfg = self.config
        if cfg.fixed_root:
            raise PredictionError("this robot's base is fixed in place: it cannot drive to set things on the floor; "
                                  "put the object on a surface its arm reaches from here")
        try:
            tx, ty = (float(v) for v in params["at"][:2])
        except (TypeError, ValueError) as exc:
            raise PredictionError(f"at must be [x, y] in metres: {exc}") from None
        rel = self._held_relative(es)
        carrying = rel
        flip = bool(params.get("flip"))
        if flip:
            # A half roll reflects an off-centre grasp about the current wrist's forward axis.
            # Dock for the resulting centre and heading, while navigation still carries the old pose.
            lx, ly, dyaw, hx, hy = rel
            joints = self._arm_joints(es)
            angle = joints.get("wrist_yaw", 0.0)
            tool_x = self.tool_offset + joints["reach"]
            ox, oy = lx - tool_x, ly - self.lateral
            c, s = math.cos(2 * angle), math.sin(2 * angle)
            rel = (tool_x + c * ox + s * oy, self.lateral + s * ox - c * oy,
                   2 * angle - dyaw, hx, hy)
        lx, ly, dyaw, _, _ = rel
        rx, ry, ryaw = self._robot_xy_yaw(es)
        if "yaw" in params:
            headings = [float(params["yaw"]) - dyaw]
        else:
            toward = math.atan2(ty - ry, tx - rx)
            headings = [toward + k * math.pi / 4 for k in (0, 1, -1, 2, -2, 3, -3, 4)]
        lift_now = self._arm_joints(es).get("lift")
        _, held_bottom, _ = entity_box(held)
        if lift_now is None:
            raise PredictionError("the lift position is unknown")
        place_roll = math.pi if flip else self._place_roll(params)
        if place_roll is not None and abs(abs(place_roll) - math.pi / 2) <= 0.2:
            # Sideways on the floor: the former footprint stands up, so the release lift rises.
            held_box_now, _, held_top = entity_box(held)
            side = max(held_box_now.hx, held_box_now.hy)
            lift = lift_now - (held_bottom - cfg.floor_release_gap) + (side - (held_top - held_bottom) / 2)
        else:
            lift = lift_now - (held_bottom - cfg.floor_release_gap)
        if not (self.lift_min <= lift <= self.lift_max):
            raise PredictionError(f"lowering {held.id} to the floor needs lift {lift:.2f} m, outside the lift range")
        obstacles = self._floor_obstacles(es, {held.id})
        held_box, _, _ = entity_box(held)
        here_yaw = held_box.yaw if "yaw" not in params else float(params["yaw"])
        if not flip and math.hypot(tx - held_box.cx, ty - held_box.cy) <= 0.05 and abs(_wrap(here_yaw - held_box.yaw)) <= 0.1:
            here, trapped = self._put_down_here(es, held, obstacles)
            if trapped:
                raise PredictionError(f"cannot put {held.id} down where it is: {trapped}; set it on a surface "
                                      "within reach with place on=<surface id>, or carry it elsewhere")
            plan = {"path": [[rx, ry]], "yaw": ryaw, "lift": lift, "object": held.id,
                    "floor": [held_box.cx, held_box.cy], "pathLength": 0.0, **here}
            plan.update(self._floor_rotation(es, plan, place_roll))
            return self._receipt(es, "place", params, 0.02, [], plan)
        rel, reach = self._release_reach(es, held, rel)
        lx = rel[0]
        nav_load = carrying if flip else rel
        sweep = max(self._sweep(rel), self._sweep(nav_load))
        grid = build_grid(obstacles, sweep + cfg.nav_margin, [(rx, ry), (tx, ty)])
        reasons = []
        for h in headings:
            c, s = math.cos(h), math.sin(h)
            dock = (tx - (c * lx - s * ly), ty - (s * lx + c * ly))
            blocked = self._footprint_blocked(obstacles, dock, h, rel)
            if blocked is None and flip:
                blocked = self._footprint_blocked(obstacles, dock, h, carrying)
            if blocked:
                reasons.append(f"heading {math.degrees(h):.0f} deg: {held.id} or the robot would hit {blocked}")
                continue
            trapped = self._release_blocked(obstacles, held, (tx, ty), h + dyaw, dock, h)
            if trapped:
                reasons.append(f"heading {math.degrees(h):.0f} deg: {trapped}")
                continue
            predock = self._retreat(obstacles, dock, (-c, -s), h, nav_load, cfg.predock_backoff)
            if predock is None:
                reasons.append(f"heading {math.degrees(h):.0f} deg: no straight approach with room to turn while "
                               f"carrying {held.id}")
                continue
            path = self._navigation_path(es, obstacles, predock, nav_load, grid)
            if path is None:
                reasons.append(f"heading {math.degrees(h):.0f} deg: no collision-free path while carrying {held.id}")
                continue
            plan = {"path": [list(q) for q in path], "predock": list(predock), "dock": list(dock), "yaw": h,
                    "lift": lift, "object": held.id, "floor": [tx, ty], "pathLength": path_length(path)}
            if reach is not None:
                plan["reach"] = reach
            plan.update(self._floor_rotation(es, plan, place_roll))
            return self._receipt(es, "place", params, 0.03, [], plan)
        hint = self._boxed_in(es, obstacles, rel)
        raise PredictionError(f"cannot put {held.id} down at ({tx:.2f}, {ty:.2f}): " + "; ".join(reasons[:4])
                              + (f"; {hint}" if hint else ""))

    def _floor_rotation(self, es: SceneState, plan: dict, roll: float | None) -> dict:
        """Validate floor placement's extension, rotation and lowering in execution order.

        No requested rotation returns no extra fields. A requested rotation returns ``wristRoll``
        only after the sampled path is reachable from measured joints, or raises ``PredictionError``.
        """
        if roll is None:
            return {}
        current = self._arm_joints(es)
        at = {"wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, **current}
        targets = [at]
        for change in ({"reach": plan.get("reach", at["reach"])}, {"wrist_roll": roll}, {"lift": plan["lift"]}):
            end = {**at, **change}
            steps = max(1, *(math.ceil(abs(end[k] - at[k]) /
                                      (self.config.lift_check_step if k in ("reach", "lift")
                                       else self.config.wrist_check_step)) for k in change))
            targets.extend({k: at[k] + (end[k] - at[k]) * i / steps for k in at} for i in range(1, steps + 1))
            at = end
        measured = {j.id: j.q.value[0] for j in self._self(es).rigid.joints if j.q.value}
        if not self.arm.reachable_path(targets, start_joints=measured):
            raise PredictionError(f"cannot rotate the held object to roll {roll:.2f} rad and lower it to the floor "
                                  "from the current arm posture; place it on a reachable support instead")
        return {"wristRoll": roll}

    def _nest_spot(self, es: SceneState, bowl: Entity, held: Entity, held_half: float):
        """Nest a stackable object in the centre of a larger receptacle that holds nothing yet."""
        if not self._affords(held, "stackable"):
            raise PredictionError(f"{held.id} ({held.category.value}) does not nest inside {bowl.id}")
        box, bottom, _ = entity_box(bowl)
        if held_half >= self.config.nest_fit * min(box.hx, box.hy):
            raise PredictionError(f"{held.id} is too large to nest inside {bowl.id}")
        inside = self._contents(es, bowl, exclude=held.id)
        if inside:
            raise PredictionError(f"{bowl.id} already holds {', '.join(e.id for e in inside)}; nest into the innermost one")
        return (box.cx, box.cy), box, bottom, []

    def _drawer_spot(self, es: SceneState, drawer: Entity, held: Entity, held_half: float):
        """A free spot on the drawer floor within the part that sticks out of the furniture."""
        _, bottom, _ = entity_box(drawer)
        box = self._front(es, drawer)
        opening = self._opening(es, drawer)
        front_inner = box.hx - 0.05
        lo = max(-box.hx + 0.02, front_inner - opening + 0.02) + held_half
        hi = front_inner - held_half
        if hi < lo:
            raise PredictionError(f"{drawer.id} is open {opening * 100:.0f} cm, too little for {held.id}; open it first")
        y_lim = box.hy - 0.02 - held_half
        if y_lim < 0:
            raise PredictionError(f"{held.id} does not fit in {drawer.id}")
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        others = [entity_box(e)[0] for e in self._contents(es, drawer, exclude=held.id)]
        lx = (lo + hi) / 2
        for ly in sorted(np.arange(-y_lim, y_lim + 1e-9, 0.02), key=abs):
            spot = (box.cx + c * lx - s * ly, box.cy + s * lx + c * ly)
            if all(math.hypot(spot[0] - o.cx, spot[1] - o.cy) >= held_half + max(o.hx, o.hy) + 0.015 for o in others):
                cx_area = (lo + hi) / 2
                area = Box2D(drawer.id, box.cx + c * cx_area, box.cy + s * cx_area, box.yaw,
                             (hi - lo) / 2 + held_half, box.hy - 0.02)
                return spot, area, bottom, []
        raise PredictionError(f"no free spot left in the open part of {drawer.id}")

    def _predict_drawer(self, es: SceneState, skill: str, params: dict) -> dict:
        """Open or close a drawer by its handle: dock facing the handle, grasp, move the base along the
        drawer axis, release, then back away so the inside is in view."""
        cfg = self.config
        drawer = es.find(params.get("target", ""))
        if drawer is None:
            raise PredictionError(f"unknown drawer {params.get('target')!r}")
        if not self._affords(drawer, "pullable"):
            raise PredictionError(f"{drawer.id} ({drawer.category.value}) is not a drawer")
        if self._held(es) is not None:
            raise PredictionError("the gripper must be empty to use a handle")
        _, bottom, top = entity_box(drawer)
        box = self._front(es, drawer)
        n = tuple(params["axis"]) if params.get("axis") else (math.cos(box.yaw), math.sin(box.yaw))
        # A look along the open drawer can shift the estimated box. The handle just pulled, moved
        # by that pull, is the one to push back.
        if params.get("handle"):
            handle = [float(v) for v in params["handle"]]
        else:
            handle = [box.cx + n[0] * (box.hx - 0.015), box.cy + n[1] * (box.hx - 0.015), (bottom + top) / 2]
            # Open only: a swollen drawer box can put the planned handle past the real face on empty
            # air. Close must push the handle that still sticks out — clamping it to the carcass
            # face then driving ``distance ≈ opening`` parks the end pose inside the host.
            if skill == "open":
                host = self._drawer_furniture(es, drawer)
                if host is not None:
                    hbox = self._front(es, host)
                    hn = (math.cos(hbox.yaw), math.sin(hbox.yaw))
                    if n[0] * hn[0] + n[1] * hn[1] > 0.5:
                        lateral = (-n[1], n[0])
                        side = hbox.cx * lateral[0] + hbox.cy * lateral[1]
                        along = handle[0] * n[0] + handle[1] * n[1]
                        face = hbox.cx * hn[0] + hbox.cy * hn[1] + hbox.hx + 0.02
                        if along > face + 0.03:
                            along = face
                        handle[0] = n[0] * along + lateral[0] * side
                        handle[1] = n[1] * along + lateral[1] * side
        opening = self._opening(es, drawer)
        if skill == "open":
            if opening > 0.2:
                raise PredictionError(f"{drawer.id} is already open ({opening * 100:.0f} cm)")
            distance = min(max(float(params.get("distance", cfg.drawer_pull)), 0.05), cfg.drawer_pull_max)
            sign = 1.0
        else:
            # The look into an open drawer rebuilds the box, and the opening left on the track can
            # shrink to a few centimetres while the drawer is still out. The distance just pulled
            # is the one that puts it back.
            requested = params.get("distance")
            if opening < 0.05 and requested is None:
                raise PredictionError(f"{drawer.id} is already closed")
            if requested is None:
                # Overshoot the measured opening: ES protrusion often under-reads the joint, and
                # a tight +2 cm stop leaves the world gate (2 cm) still open.
                distance = min(opening + 0.05, cfg.drawer_pull_max + 0.04)
            else:
                distance = min(max(float(requested), 0.05), cfg.drawer_pull_max + 0.04)
            sign = -1.0
        if cfg.fixed_root:
            return self._predict_drawer_in_place(es, skill, params, drawer, handle, n, distance, sign)
        standoff = self.tool_offset + cfg.handle_reach
        yaw = math.atan2(-n[1], -n[0])
        right = (math.sin(yaw) * self.lateral, -math.cos(yaw) * self.lateral)  # the arm's own line on the handle
        dock = (handle[0] + n[0] * standoff + right[0], handle[1] + n[1] * standoff + right[1])
        end = (dock[0] + sign * n[0] * distance, dock[1] + sign * n[1] * distance)
        clear = (end[0] + n[0] * cfg.drawer_viewing_backoff, end[1] + n[1] * cfg.drawer_viewing_backoff)
        predock = (dock[0] + n[0] * cfg.predock_backoff, dock[1] + n[1] * cfg.predock_backoff)
        if not (self.lift_min <= handle[2] <= self.lift_max):
            raise PredictionError(f"handle height {handle[2]:.2f} m is outside the lift range")
        # Contents ride the drawer. A bottle at the open mouth is where the robot stands
        # at the end of the close, and is not a fixed obstacle.
        exclude = {drawer.id}
        dp = drawer.pose.value["p"]
        for ent in es.entities:
            if ent.id in exclude or ent.role in ("environment", "robot"):
                continue
            if ent.category.value in ("cabinet", "sideboard", "counter", "table", "wall", "drawer"):
                continue
            box, bottom, top = entity_box(ent)
            if 2 * max(box.hx, box.hy) > 0.35:
                continue
            if abs((bottom + top) / 2 - dp[2]) > 0.25:
                continue
            if math.hypot(box.cx - dp[0], box.cy - dp[1]) <= 0.75:
                exclude.add(ent.id)
        obstacles = self._floor_obstacles(es, exclude)
        # A wall boxed thicker than the panel fills the floor in front of the cabinet, and the
        # close is then refused while the base is still in open floor. The path keeps the wall.
        wall_ids = {ent.id for ent in es.entities if ent.category.value == "wall"}
        stance = [box for box in obstacles if box.id not in wall_ids]
        for name, xy in (("dock", dock), ("end", end), ("viewing", clear)):
            blocked = self._footprint_blocked(stance, xy, yaw)
            if blocked:
                raise PredictionError(f"{name} pose in front of {drawer.id} collides with {blocked}")
        blocked = self._turn_blocked(obstacles, predock)
        if blocked:
            raise PredictionError(f"no room to turn in front of {drawer.id} ({blocked})")
        rx, ry, _ = self._robot_xy_yaw(es)
        grid = build_grid(obstacles, self.radius + cfg.nav_margin, [(rx, ry), predock])
        path = self._navigation_path(es, obstacles, predock, grid=grid)
        if path is None:
            raise PredictionError(f"no collision-free path to the front of {drawer.id}")
        sigma = math.hypot(self._sigma_xy(drawer), self._sigma_xy(self._self(es)))
        r = cfg.capture_radius
        p_miss = self._handle_miss(sigma)
        issues = [f"handle position uncertainty {sigma * 100:.1f} cm gives {p_miss:.0%} miss probability"] if p_miss > 0.05 else []
        plan = {"path": [list(q) for q in path], "predock": list(predock), "dock": list(dock), "yaw": yaw,
                "end": list(end), "viewing": list(clear), "handle": handle, "distance": distance, "direction": sign,
                "axis": list(n), "drawer": drawer.id, "captureRadius": r, "pathLength": path_length(path),
                "handleProbesAlong": list(cfg.handle_probes_along_m), "handleProbesSide": list(cfg.handle_probes_side_m)}
        return self._receipt(es, skill, params, max(0.03, p_miss), issues, plan)

    def _predict_drawer_in_place(self, es: SceneState, skill: str, params: dict, drawer: Entity, handle: list[float],
                                 n: tuple[float, float], distance: float, sign: float) -> dict:
        """``_predict_drawer`` for a fixed root: the base stays where it stands and turns the arm's line through the
        handle; the arm pulls (or pushes) the drawer by changing its reach, so the drawer must slide along that line
        and both the handle and the end of the pull must lie inside the reach range."""
        cfg = self.config
        if not (self.lift_min <= handle[2] <= self.lift_max):
            raise PredictionError(f"handle height {handle[2]:.2f} m is outside the lift range")
        rx, ry, _ = self._robot_xy_yaw(es)
        dist = math.hypot(handle[0] - rx, handle[1] - ry)
        if dist <= abs(self.lateral):
            raise PredictionError(f"the handle of {drawer.id} is {dist:.2f} m from the robot's turning axis, nearer "
                                  f"than the arm's line ({abs(self.lateral):.2f} m aside)")
        yaw = wrap_angle(math.atan2(handle[1] - ry, handle[0] - rx) - math.asin(self.lateral / dist))
        if cfg.fixed_heading:
            _, _, ryaw = self._robot_xy_yaw(es)
            miss = dist * abs(math.sin(wrap_angle(yaw - ryaw)))
            if miss > cfg.capture_radius:
                raise PredictionError(f"{FIXED_HEADING_TURN} (the handle of {drawer.id} is {miss:.2f} m off this "
                                      "arm's line)")
            yaw = ryaw
        along = -(n[0] * math.cos(yaw) + n[1] * math.sin(yaw))
        if along < math.cos(cfg.fixed_root_pull_tol):
            off = math.degrees(math.acos(max(-1.0, min(1.0, along))))
            raise PredictionError(f"the robot does not move its base, and from here {drawer.id} slides {off:.0f} deg "
                                  f"off the arm's line; the arm can only pull along its own line")
        reach = math.sqrt(dist * dist - self.lateral * self.lateral) - self.tool_offset
        end_reach = reach - sign * distance
        for name, r in (("handle", reach), ("end of the pull", end_reach)):
            if not (self.reach_min <= r <= self.reach_max):
                raise PredictionError(f"the robot does not move its base, and the {name} is {r:.2f} m out along the "
                                      f"arm, outside its reach [{self.reach_min:.2f}, {self.reach_max:.2f}] m")
        sigma = math.hypot(self._sigma_xy(drawer), self._sigma_xy(self._self(es)))
        p_miss = self._handle_miss(sigma)
        issues = [f"handle position uncertainty {sigma * 100:.1f} cm gives {p_miss:.0%} miss probability"] if p_miss > 0.05 else []
        here = [rx, ry]
        plan = {"path": [here], "predock": here, "dock": here, "yaw": yaw, "end": here, "viewing": here,
                "handle": handle, "distance": distance, "direction": sign, "axis": list(n), "drawer": drawer.id,
                "captureRadius": cfg.capture_radius, "pathLength": 0.0, "pullReach": end_reach,
                "handleProbesAlong": list(cfg.handle_probes_along_m), "handleProbesSide": []}
        return self._receipt(es, skill, params, max(0.03, p_miss), issues, plan)

    def _handle_miss(self, sigma: float) -> float:
        """Probability that a handle whose position has standard deviation ``sigma`` (m, each
        horizontal axis) lies outside what the drawer skill reaches for.

        The skill closes the gripper at the planned handle and, when that holds nothing, again at
        each ``handle_probes_along_m`` step along the arm and each ``handle_probes_side_m`` step
        of the base across it; every closing takes a handle within ``capture_radius``."""
        cfg = self.config
        if sigma <= 0:
            return 0.0

        def within(lo: float, hi: float) -> float:
            return 0.5 * (math.erf(hi / (sigma * math.sqrt(2))) - math.erf(lo / (sigma * math.sqrt(2))))

        r = cfg.capture_radius
        along, across = (0.0, *cfg.handle_probes_along_m), (0.0, *cfg.handle_probes_side_m)
        return 1.0 - within(min(along) - r, max(along) + r) * within(min(across) - r, max(across) + r)

    @staticmethod
    def _turned_half(held_box: Box2D, yaw: float, axis_yaw: float) -> tuple[float, float]:
        """Half extents of ``held_box`` turned to ``yaw``, along the axes of a frame at ``axis_yaw``."""
        turn = yaw - axis_yaw
        c, s = abs(math.cos(turn)), abs(math.sin(turn))
        return c * held_box.hx + s * held_box.hy, s * held_box.hx + c * held_box.hy

    @staticmethod
    def _edge_margin(sbox: Box2D, xy: tuple[float, float], ex: float, ey: float) -> float:
        """Smallest gap between a footprint of half extents (ex, ey) on the support's axes, centred
        at ``xy``, and the support's edges (negative when it overhangs)."""
        dx, dy = xy[0] - sbox.cx, xy[1] - sbox.cy
        c, s = math.cos(-sbox.yaw), math.sin(-sbox.yaw)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        return min(sbox.hx - abs(lx) - ex, sbox.hy - abs(ly) - ey)

    @staticmethod
    def _edge_distance(sbox: Box2D, xy: tuple[float, float]) -> float:
        dx, dy = xy[0] - sbox.cx, xy[1] - sbox.cy
        c, s = math.cos(-sbox.yaw), math.sin(-sbox.yaw)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        return min(sbox.hx - abs(lx), sbox.hy - abs(ly))

    def _choose_spot(self, es: SceneState, support: Entity, sbox: Box2D, held: Entity, held_box: Box2D,
                     offset: list | None, yaw: float | None = None,
                     clearance: float = 0.015, edge_keep: float | None = None,
                     ignore_ids=(), flat_ok=False) -> tuple[tuple[float, float], list[str]]:
        """A spot for ``held`` on ``support``: ``offset`` in the support frame if given, else the free
        spot nearest the robot. A requested spot where the held footprint, turned to ``yaw``, would
        come within ``clearance`` of another object moves to the free spot nearest it, at most
        ``spot_shift_max`` away, and an issue says where; none that near is an error. Every spot
        keeps ``edge_keep`` (default: the held object's half extent) from the support's edges."""
        cfg = self.config
        # The held footprint, turned to the heading it is put down with, projected on the support's
        # own axes: max(hx, hy) is not its half width once turned (at 45 degrees a 0.20 m half-wide
        # load passed a 0.28 m half-wide support and overhung it by up to 8 cm).
        ex, ey = self._turned_half(held_box, held_box.yaw if yaw is None else yaw, sbox.yaw)
        keep_x, keep_y = (ex, ey) if edge_keep is None else (edge_keep, edge_keep)
        if _assembly_enabled():
            from steward.ego import placement_support_margin
            if placement_support_margin.enabled() and edge_keep is None:
                reserve = self._sigma_xy(support)+self._sigma_xy(self._self(es))
                keep_x += reserve
                keep_y += reserve
        keep = max(keep_x, keep_y)

        def inside(xy: tuple[float, float]) -> bool:
            dx, dy = xy[0] - sbox.cx, xy[1] - sbox.cy
            lx = math.cos(sbox.yaw) * dx + math.sin(sbox.yaw) * dy
            ly = -math.sin(sbox.yaw) * dx + math.cos(sbox.yaw) * dy
            return sbox.hx - abs(lx) >= keep_x - 1e-9 and sbox.hy - abs(ly) >= keep_y - 1e-9

        others = []
        on_support = set()
        def occupies(ent):
            if ent is None or ent.id in ignore_ids:
                return False
            _, bottom, top = entity_box(ent)
            return not (flat_ok and top-bottom <= .004 and top <= entity_box(support)[2]+.008)
        for rel in es.relations:
            if rel.type == "supported-by" and rel.b.get("entity") == support.id and rel.a["entity"] != held.id:
                ent = es.find(rel.a["entity"])
                if occupies(ent):
                    others.append(entity_box(ent)[0])
                    on_support.add(ent.id)
        # Contents of a receptacle already on ``support`` (puzzle pieces in a box on the table)
        # also block a flip-in-air drop: the XY spot can sit clear of the box rim and still fall in.
        for rel in es.relations:
            if rel.type == "supported-by" and rel.b.get("entity") in on_support and rel.a["entity"] != held.id:
                ent = es.find(rel.a["entity"])
                if occupies(ent):
                    others.append(entity_box(ent)[0])
        c, s = math.cos(sbox.yaw), math.sin(sbox.yaw)

        def world(lx: float, ly: float) -> tuple[float, float]:
            return sbox.cx + c * lx - s * ly, sbox.cy + s * lx + c * ly

        if offset is not None:
            spot = world(float(offset[0]), float(offset[1]))
            if not inside(spot):
                raise PredictionError(f"requested offset is within {keep:.2f} m of the edge of {support.id}")
            if clearance <= 0.0:
                # The caller allows contact or overlap (interlocking pieces, stacking): the spot stands.
                return spot, []
            sigma = self._sigma_xy(held)
            hx = max(held_box.hx - 2 * sigma, 0.01) + clearance / 2
            hy = max(held_box.hy - 2 * sigma, 0.01) + clearance / 2
            heading = held_box.yaw if yaw is None else yaw
            grown = []
            for o in others:
                pad = clearance / 2
                ent = es.find(o.id)
                # Flip-in-air drops from turnLift: XY that only grazes a neighbour still lands on it
                # after the fall. Keep a full clearance from every blocker (pieces in a box on the
                # table, the box rim, and anything already on the support), not only receptacles.
                if clearance >= cfg.place_clearance - 1e-9:
                    pad = max(pad, clearance)
                    if (ent is not None
                            and (self._affords(ent, "receptacle") or self._affords(ent, "container"))):
                        pad = max(pad, clearance + 0.06)
                grown.append(Box2D(o.id, o.cx, o.cy, o.yaw, o.hx + pad, o.hy + pad))

            def blocker(xy: tuple[float, float]) -> str | None:
                placed = Box2D(held.id, xy[0], xy[1], heading, hx, hy)
                return next((o.id for o in grown if rects_overlap(placed, o)), None)

            occupant = blocker(spot)
            if occupant is None:
                return spot, []
            step, reach = cfg.spot_shift_step, max(cfg.spot_shift_max, clearance * 2)
            ticks = np.arange(-reach, reach + 1e-9, step)
            shifts = sorted(((float(dx), float(dy)) for dx in ticks for dy in ticks if math.hypot(dx, dy) <= reach),
                            key=lambda d: math.hypot(*d))
            for dx, dy in shifts:
                moved = (spot[0] + dx, spot[1] + dy)
                if not (inside(moved) and blocker(moved) is None):
                    continue
                # Flip-in-air clearance shifts that hug the rim pass feasible but fail the risk
                # gate ("0 cm from the edge"). Skip rim spots and keep searching, or fall through.
                if (clearance >= cfg.place_clearance - 1e-9
                        and self._edge_margin(sbox, moved, ex, ey) < cfg.place_edge_margin):
                    continue
                return moved, [f"requested spot is occupied by {occupant}; using the free spot nearest it, "
                               f"{math.hypot(dx, dy) * 100:.0f} cm away at ({moved[0]:.3f}, {moved[1]:.3f})"]
            # Crowded tables (puzzle pieces still in a box): fall through to the free-spot search
            # instead of refusing the place — the requested offset becomes a soft preference only.
            offset_fallback = (
                f"requested spot is occupied by {occupant} and no free spot lies within {reach:.2f} m; "
                f"using a free spot on {support.id}")
            # continue into the automatic free-spot search below
        else:
            offset_fallback = None
        rx, ry, _ = self._robot_xy_yaw(es)
        # A support narrower than the margin on a side (a bowl onto a plate, a cup onto a saucer)
        # still takes the load wholly on it: there the spot only keeps the load's own projection.
        want_x, want_y = max(cfg.place_edge_margin + ex, keep_x), max(cfg.place_edge_margin + ey, keep_y)
        margin_x = want_x if sbox.hx >= want_x else keep_x
        margin_y = want_y if sbox.hy >= want_y else keep_y
        # How deep into a surface the held object's centre can go from a docked base: the arm's
        # longest reach past the dock, plus how far the object hangs ahead of the gripper.
        lx0, ly0, _, _, _ = self._held_relative(es) or (0.0, 0.0, 0.0, 0.0, 0.0)
        hang = math.hypot(lx0 - self.tool_offset - self._arm_joints(es).get("reach", 0.0), ly0 - self.lateral)
        deepest = self.reach_max + self.tool_offset - self.front - cfg.dock_gap + hang
        # Match the flip-in-air grown pads when searching free spots so a fallback after a crowded
        # offset does not land inside the box mouth or on a neighbour the offset path already refused.
        free_pad = clearance if clearance >= cfg.place_clearance - 1e-9 else max(cfg.place_clearance, 0.02)
        best, best_cost = None, math.inf
        for lx in _spots(sbox.hx, margin_x):
            for ly in _spots(sbox.hy, margin_y):
                spot = world(float(lx), float(ly))
                blocked = False
                for o in others:
                    pad = free_pad
                    ent = es.find(o.id)
                    if (clearance >= cfg.place_clearance - 1e-9 and ent is not None
                            and (self._affords(ent, "receptacle") or self._affords(ent, "container"))):
                        pad = max(pad, free_pad + 0.06)
                    if math.hypot(spot[0] - o.cx, spot[1] - o.cy) < (
                            max(held_box.hx, held_box.hy) + max(o.hx, o.hy) + pad):
                        blocked = True
                        break
                if blocked:
                    continue
                edge = min(sbox.hx - abs(lx), sbox.hy - abs(ly))
                # Far from the edges is safer, but only as deep as the arm reaches.
                cost = 0.3 * math.hypot(spot[0] - rx, spot[1] - ry) - 2.0 * min(edge, deepest) \
                    + (10.0 if edge > deepest else 0.0)
                if cost < best_cost:
                    best, best_cost = spot, cost
        if best is None:
            raise PredictionError(offset_fallback or f"no free spot on {support.id}")
        return best, ([offset_fallback] if offset_fallback else [])


def _spots(half: float, margin: float, step: float = 0.05) -> np.ndarray:
    """Candidate offsets along one support axis of half extent ``half``, at least ``margin`` from
    either edge: every ``step``, or the centre alone when the span is shorter than a step."""
    if half - margin < -1e-9:
        return np.zeros(0)
    ticks = np.arange(-half + margin, half - margin + 1e-9, step)
    return ticks if len(ticks) > 1 else np.zeros(1)
