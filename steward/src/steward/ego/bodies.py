"""What the Ego Runtime needs to drive each registered body: its model, its planar arm
(:mod:`steward.ego.arm`) and the planner and motion settings that differ between bodies.

Every body runs the same Ego Runtime (``steward ego --body <id>``): perception, the Ego-State,
ESim receipts and the skills are the kitchen robot's; a body changes only what its geometry and
actuators require.
"""

from __future__ import annotations

import copy
import dataclasses
import math

from steward.ego.arm import Arm
from steward.ego.piper_workspace import piper_envelope
from steward.ego.runtime import RuntimeConfig
from steward.embodiments import generated_profile, robot_entity
from steward.scene.schema import pose, primitive


def robot_model(body: str) -> dict:
    """The body's model as its generator builds it (the same one the scenes compile)."""
    return robot_entity(body)


def _pair(value, name: str, default: tuple[float, float] | None = None) -> tuple[float, float]:
    if value is None and default is not None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"base.{name} must be [x, y] in metres, got {value!r}")
    x, y = (float(v) for v in value)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"base.{name} must be finite, got {value!r}")
    return x, y


def declared_base(identity: dict | None) -> dict | None:
    """The base a robot port declares in ``GET /identity`` (``"base"``), validated; None when it declares none.

    ``{"footprint": [length, width], "centre": [x, y], "pivot": [x, y], "height": h, "groundClearance": g}``,
    all in metres in the robot base's own frame (x forward, y left). ``pivot`` is the point the port reports
    odometry at and turns the base about; ``centre`` is the footprint rectangle's centre. Both default to
    [0, 0]; ``height`` and ``groundClearance`` default to the body model's base box."""
    base = (identity or {}).get("base")
    if base is None:
        return None
    if not isinstance(base, dict) or "footprint" not in base:
        raise ValueError(f"identity base must be an object with a footprint, got {base!r}")
    length, width = _pair(base["footprint"], "footprint")
    if length <= 0 or width <= 0:
        raise ValueError(f"base.footprint must be positive, got {base['footprint']!r}")
    out = {"footprint": [length, width], "centre": list(_pair(base.get("centre"), "centre", (0.0, 0.0))),
           "pivot": list(_pair(base.get("pivot"), "pivot", (0.0, 0.0)))}
    for key in ("height", "groundClearance"):
        if base.get(key) is not None:
            value = float(base[key])
            if not math.isfinite(value) or value < 0 or (key == "height" and value == 0):
                raise ValueError(f"base.{key} must be a positive length, got {base[key]!r}")
            out[key] = value
    return out


def with_base_footprint(model: dict, base: dict | None) -> dict:
    """``model`` with its base collision replaced by the declared footprint (``declared_base``).

    The box is posed in the odometry frame: its centre lies ``centre - pivot`` from the point the base
    reports and turns about, so the Ego Runtime's ESim plans docking, turns and paths with the body the
    port actually has. Visual geometry is kept. Without a declaration the model is returned unchanged."""
    if base is None:
        return model
    model = copy.deepcopy(model)
    link = next(link for link in model["body"]["links"] if link["id"] == "base")
    old = (link.get("geometry", {}).get("collision") or [None])[0]
    if old is not None and old.get("kind") == "primitive" and old.get("shape") == "box":
        height, clearance = float(old["size"][2]), float(old["pose"]["p"][2]) - float(old["size"][2]) / 2
        box = copy.deepcopy(old)  # keeps colour and any other attributes of the body's own base
    else:
        height, clearance, box = 0.30, 0.0, primitive("box", [1.0, 1.0, 1.0])
    height = base.get("height", height)
    clearance = base.get("groundClearance", clearance)
    (length, width), (cx, cy), (px, py) = base["footprint"], base["centre"], base["pivot"]
    box["size"] = [length, width, height]
    box["pose"] = pose([cx - px, cy - py, clearance + height / 2])
    link.setdefault("geometry", {})["collision"] = [box]
    return model


def declared_arm(identity: dict | None) -> dict | None:
    """The planar-arm envelope a robot port declares in ``GET /identity`` (``"arm"``), validated; None when it declares
    none.

    ``{"lift": [lo, hi], "reach": [lo, hi]}`` in metres: the grasp-point heights above the floor and the reaches
    (virtual joints) the port can actually hold. Either key may be left out. A port whose real arm covers less than
    the body's planar arm declares it so the ESim does not plan releases or grasps it cannot execute."""
    arm = (identity or {}).get("arm")
    if arm is None:
        return None
    if not isinstance(arm, dict) or not ({"lift", "reach"} & set(arm)):
        raise ValueError(f"identity arm must be an object with lift and/or reach, got {arm!r}")
    out = {}
    for key in ("lift", "reach"):
        if arm.get(key) is None:
            continue
        lo, hi = _pair(arm[key], key)
        if lo < 0 or hi <= lo:
            raise ValueError(f"arm.{key} must be [lo, hi] with 0 <= lo < hi, got {arm[key]!r}")
        out[key] = [lo, hi]
    return out


def with_arm_envelope(config: RuntimeConfig, arm: dict | None) -> RuntimeConfig:
    """``config`` with the ESim's slide-arm limits narrowed to the declared envelope (``declared_arm``).

    Only narrows: each limit becomes the tighter of the body's and the declared one. Bodies with their own arm model
    (``body_arm``) take their planning geometry from that model; ``with_arm_geometry`` narrows that model instead."""
    if not arm:
        return config
    esim = config.esim
    changes = {}
    if "lift" in arm:
        changes.update(lift_min=max(esim.lift_min, arm["lift"][0]), lift_max=min(esim.lift_max, arm["lift"][1]))
    if "reach" in arm:
        changes.update(reach_min=max(esim.reach_min, arm["reach"][0]), reach_max=min(esim.reach_max, arm["reach"][1]))
    if changes.get("lift_min", 0.0) >= changes.get("lift_max", math.inf) or \
            changes.get("reach_min", 0.0) >= changes.get("reach_max", math.inf):
        raise ValueError(f"declared arm {arm!r} leaves no workspace inside the body's own")
    return dataclasses.replace(config, esim=dataclasses.replace(esim, **changes))



def with_arm_geometry(arm: Arm | None, envelope: dict | None) -> Arm | None:
    """A body's own arm model with its planar limits narrowed to the declared envelope (``declared_arm``).

    Only narrows, as ``with_arm_envelope`` does for the ESim's slide arm: the ESim plans with the arm model's
    geometry, so a port whose real arm holds less than the model (a fixed-height mount where the model has a
    torso lift) declares it and no grasp or release is planned beyond it. Without a declaration the arm is unchanged."""
    if arm is None or not envelope:
        return arm
    g = arm.geometry
    changes = {}
    if "lift" in envelope:
        changes.update(lift_min=max(g.lift_min, envelope["lift"][0]), lift_max=min(g.lift_max, envelope["lift"][1]))
    if "reach" in envelope:
        changes.update(reach_min=max(g.reach_min, envelope["reach"][0]),
                       reach_max=min(g.reach_max, envelope["reach"][1]))
    if changes.get("lift_min", 0.0) >= changes.get("lift_max", math.inf) or \
            changes.get("reach_min", 0.0) >= changes.get("reach_max", math.inf):
        raise ValueError(f"declared arm {envelope!r} leaves no workspace inside the arm model's own")
    arm.geometry = dataclasses.replace(g, **changes)
    return arm

def body_arm(body: str, model: dict) -> Arm | None:
    """The body's planar arm; None for the kitchen robot, whose own joints are the planar arm."""
    profile = generated_profile(body)
    if profile is not None and profile["arms"][0].get("model") == "grid":
        from steward.ego.grid_arm import GridArm

        return GridArm(profile)
    if body == "agilex-usd":
        from steward.ego.agilex import configured_arm

        return configured_arm(model)[0]
    if body == "cobot-magic":
        from steward.ego.piper_arm import PiperArm, PiperArmConfig

        # Match MotionConfig working tip so deploy_working and skills land on the same hole-free seed.
        arm = PiperArm(model)
        floors = piper_envelope(arm, retract_reach=0.28)
        return PiperArm(model, PiperArmConfig(working_lift=floors["working_lift"],
                                              working_reach=floors["working_reach"]))
    return None



def runtime_config(body: str, base: RuntimeConfig | None = None) -> RuntimeConfig:
    """``base`` (default settings) with the body's planner and motion settings."""
    cfg = base or RuntimeConfig()
    profile = generated_profile(body)
    if profile is not None:
        return _generated_config(profile, cfg)
    if body == "agilex-usd":
        from steward.ego.agilex import prepare_agilex

        return prepare_agilex(cfg)[2]
    if body != "cobot-magic":
        return cfg
    from steward.ego.piper_arm import PiperArm

    # The TRACER base is servoed at 0.5 m/s and 1 rad/s (assets.cobot.ROOT_ACTUATOR): commanded faster,
    # it lags its setpoint and every docking misses. The arm's joints, servoed straight to a solved
    # posture, sweep the wrist off the line the grasp point is to move along, so its moves are
    # ramped. A retracted arm stays inside the reach its tool-down workspace has; tilted, the tool
    # reaches 0.70 m. Its reach is still short, so a large object is taken by the edge nearest the
    # robot (it then hangs ahead of the hand) and set down with a 5 cm margin inside the surface's edge.
    # Its gripper cannot point up at a surface, so it turns things over in the air.
    # Under the USD mounts, tool-down at stow height (0.60 m) only reaches from about 0.18 m out:
    # retract_reach 0.15 left every drawer open stuck when drawing the arm back.
    retract_reach = 0.28
    arm = PiperArm(robot_model(body))
    arm.virtualize({"joints": dict(arm.initial),
                    "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0}})
    floors = piper_envelope(arm, retract_reach)
    motion = dataclasses.replace(cfg.motion, linear_speed=0.45, angular_speed=0.9, look_angular_speed=0.6,
                                 gentle_speed=0.25, gentle_turn_speed=0.4, retract_reach=retract_reach, reach_max=0.70,
                                 # Twin arm mount is ~0.30 m off centreline; a short dock can leave
                                 # 15+ cm of lateral error after unfurl creep — allow a wider align.
                                 align_max=0.25,
                                 # Virtual TCP after a whole-body solve can sit a few centimetres off
                                 # the commanded lift/reach while the torso is still settling.
                                 joint_tol=0.10, arm_speed=0.3, settle_s=2.0, release_joint_tol=0.008,
                                 # USD whole-body TCP lags the planar tip report; a short grasp wait
                                 # closes before the pinch is inside the sim's 6 cm handle capture.
                                 # Keep under ~0.4 s: longer plus settle-before-close blew the 150 s
                                 # skill wait on a single drawer open.
                                 grasp_wait_s=0.35,
                                 # Stow above the drawer-handle band: at 0.60 m a retracted reach only
                                 # has limit-packed IK solutions the servo cannot hold.
                                 stow_lift=0.75,
                                 wrist_pitch_max=arm.geometry.wrist_pitch_max,
                                 tilted_exit_lift=floors["tilted_exit_lift"],
                                 untilted_exit_lift=floors["untilted_exit_lift"],
                                 tilted_carry_floor=floors["tilted_carry_floor"],
                                 handle_lift_floor=floors["handle_lift_floor"],
                                 tool_down_reach_mid=floors["tool_down_reach_mid"],
                                 working_lift=floors["working_lift"],
                                 working_reach=floors["working_reach"])
    # handle_reach 0.18 packs joint2 against its 3.14 rad stop at drawer-handle height (~0.61 m),
    # so the TCP settles ~6 cm long and the grasp misses; 0.25 m leaves headroom. capture_radius
    # covers residual TCP report noise after a whole-body solve.
    # handle_reach 0.18 packs joint2; 0.32 asks ~0.45 m at handle height and leaves the tool-down
    # envelope. 0.25 leaves stop headroom without forcing an unreachable dock.
    # Slow whole-body IK + ramped arm moves: a 60 s receipt TTL expires mid-drawer/flip.
    esim = dataclasses.replace(cfg.esim, edge_grasp_first=True, place_edge_margin=0.05, flip_in_air=True,
                               handle_reach=0.25, capture_radius=0.12,
                               handle_probes_side_m=(0.06, -0.06, 0.10, -0.10, 0.14, -0.14),
                               handle_probes_along_m=(0.04, 0.08, 0.12, -0.05, -0.09, 0.16),
                               elevated_grasp_floor=floors["elevated_grasp_floor"],
                               drawer_entry_lift=floors["working_lift"],
                               tilted_carry_floor=floors["tilted_carry_floor"],
                               min_require_tilt=0.25, receipt_ttl=300.0,
                               # Flip-in-air drops from turnLift; allow a wide shift so the lid already
                               # on the table does not exhaust free spots around the requested offset.
                               # Flip-in-air releases from ~turnLift; need clearance past neighbours
                               # and room to shift off a crowded requested offset onto free table.
                               # Soft-exit unrolls then leaves; keep clearance modest so free spots
                               # still exist on a crowded puzzle table after the lid is set down.
                               place_clearance=0.18, spot_shift_max=0.85,
                               # USD tip is slower to track than the kitchen slide; hold longer so
                               # rim-tilted pours actually empty before the wrist rights the box.
                               pour_hold_s=3.0, pour_roll=2.3)
    return dataclasses.replace(cfg, motion=motion, esim=esim)


def _generated_config(profile: dict, cfg: RuntimeConfig) -> RuntimeConfig:
    """:func:`_generated_body_config`, with the near-camera range the runtime derives from the body's own camera and
    arm (``RuntimeConfig.near_range_m`` None) instead of the kitchen robot's."""
    return dataclasses.replace(_generated_body_config(profile, cfg), near_range_m=None)


def _generated_body_config(profile: dict, cfg: RuntimeConfig) -> RuntimeConfig:
    """Settings of a generated body: a tabulated arm keeps the defaults
    with its table's reach limits, its profile's travel pose and a floor-obstacle height above the parts standing on
    its base (``steward.ego.grid_policy``), and the fixed-root settings when the profile has ``base.fixedRoot``."""
    if profile["arms"][0].get("model") == "piper":
        from steward.ego.agilex import prepare_agilex

        return prepare_agilex(cfg)[2]
    from steward.ego.grid_arm import GridArm
    from steward.ego.grid_policy import standing_top

    arm = GridArm(profile)
    g = arm.geometry
    travel = profile["arms"][0].get("travel")
    if travel:
        # The generator's travel cell: inside the footprint, lowest arm top (not the top of the table).
        retract, stow = float(travel["reach"]), float(travel["lift"])
    else:
        retract = min(max(cfg.motion.retract_reach, g.reach_min), g.reach_max)
        stow = arm.min_lift_for(retract, lo=cfg.motion.stow_lift) or cfg.motion.stow_lift
    # The table bounds every lift/reach pair; the kitchen robot's slide limits are not this arm's.
    motion = dataclasses.replace(cfg.motion, reach_min=g.reach_min, reach_max=g.reach_max, retract_reach=retract,
                                 stow_lift=stow)
    top = standing_top(profile)
    esim = cfg.esim if top is None else dataclasses.replace(
        cfg.esim, floor_obstacle_height=top + cfg.esim.standing_clearance)
    config = dataclasses.replace(cfg, motion=motion, esim=esim)
    if profile["base"].get("fixedRoot"):
        return fixed_root_config(profile, arm, config, arm.axes["reach"], arm.axes["lift"])
    return config


def fixed_root_config(profile: dict, arm, cfg: RuntimeConfig, reaches, lifts) -> RuntimeConfig:
    """``cfg`` for a fixed root (``base.fixedRoot``): the fixed-root motion (:func:`_fixed_root_motion`) on the arm's
    grid ``reaches`` x ``lifts`` and the planner's fixed root. A root that cannot turn either (``base.fixedHeading``)
    also keeps its heading in both: every arm line is the one the robot stands with."""
    heading = bool(profile["base"].get("fixedHeading"))
    motion = dataclasses.replace(_fixed_root_motion(profile, arm, cfg.motion, reaches, lifts), fixed_heading=heading,
                                 fixed_heading_capture=cfg.esim.capture_radius)
    return dataclasses.replace(cfg, motion=motion,
                               esim=dataclasses.replace(cfg.esim, fixed_root=True, fixed_heading=heading))


def _fixed_root_motion(profile: dict, arm, motion, reaches, lifts):
    """A fixed root's arm retracts and stows where the robot's own home posture holds its grasp point
    (``arms[0].home_tcp``, forward kinematics of the model's home joints): with the base unable to back away, that is
    the posture its benchmark parks the arm in above the work surface. Where the arm holds no lift that high at that
    reach (the home posture's tool is not pointing down), the stow is the highest lift below it the arm holds. The held
    lifts are the arm's own ``reachable`` (tool level) on its grid ``reaches`` x ``lifts``."""
    home = profile["arms"][0]["home_tcp"]
    g = arm.geometry
    retract = min(max(float(home["reach"]), g.reach_min), g.reach_max)
    stow = arm.min_lift_for(retract, lo=float(home["lift"]))
    if stow is None:
        stow = next((float(h) for h in sorted(lifts, reverse=True)
                     if h <= float(home["lift"]) and arm.reachable(float(h), retract)), float(home["lift"]))
    held = tuple((float(r), tuple(float(h) for h in lifts if arm.reachable(float(h), float(r))))
                 for r in sorted(reaches))
    return dataclasses.replace(motion, retract_reach=retract, stow_lift=stow, working_lift=stow,
                               working_reach=retract, fixed_root=True, held_lifts=held)


@dataclasses.dataclass(frozen=True)
class BodySetup:
    """A model, controller and runtime settings resolved together for one embodiment."""

    model: dict
    arm: Arm | None
    config: RuntimeConfig


def prepare_body(body: str, base: RuntimeConfig | None = None, base_footprint: dict | None = None,
                 arm_envelope: dict | None = None) -> BodySetup:
    """Resolve a body once; USD geometry, controller and policy share one profile snapshot.
    ``base_footprint`` is a robot port's declared base (``declared_base``) and ``arm_envelope`` its declared arm
    envelope (``declared_arm``); None keeps the body's own."""
    profile = generated_profile(body)
    if profile is not None and profile["arms"][0].get("mounts"):
        from steward.ego.generated_piper import prepare_generated_piper

        model, arm, config = prepare_generated_piper(profile, base or RuntimeConfig())
        config = dataclasses.replace(config, near_range_m=None)
        return BodySetup(with_base_footprint(model, base_footprint), with_arm_geometry(arm, arm_envelope),
                         with_arm_envelope(config, arm_envelope))
    if body == "agilex-usd" or (profile is not None and profile["arms"][0].get("model") == "piper"):
        from steward.ego.agilex import prepare_agilex

        model, arm, config = prepare_agilex(base or RuntimeConfig())
        if profile is not None:
            model = robot_model(body)
        return BodySetup(with_base_footprint(model, base_footprint), with_arm_geometry(arm, arm_envelope),
                         with_arm_envelope(config, arm_envelope))
    model = robot_model(body)
    return BodySetup(with_base_footprint(model, base_footprint), with_arm_geometry(body_arm(body, model), arm_envelope),
                     with_arm_envelope(runtime_config(body, base), arm_envelope))
