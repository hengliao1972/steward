"""Model-authored blocks of body controls. The live adapter owns the action vocabulary and limits."""

import math
import os
import threading
from uuid import UUID

from steward.rsi_v9 import ROBOTWIN
from steward import rsi_v11
from steward.ego.motion_errors import SkillFailed, SkillStopped, TaskCompleted
from steward.ego.piper_ik import PiperIK
from steward.net import HttpError
from steward.math3d import pose_compose, pose_inverse, quat_from_yaw


def number(description, limits=None):
    field = {"type": "number", "description": description}
    if limits:
        field.update(minimum=limits["lo"], maximum=limits["hi"])
    return field


def vector(length, description):
    return {"type": "array", "length": length, "description": description}


class BodyControls:
    """Preview and execute the same ordered controls on the bound Ego instance."""

    def __init__(self, runtime, identity, joints):
        self.runtime = runtime
        self.embodiment = identity["embodiment"]
        self.executor = runtime.executor
        self.limits = {j["id"]: j["limits"] for j in joints}
        self.angle_joints = {j["id"] for j in joints if j["type"] == "revolute"}
        self.fields = {}
        self.requests = {}
        self.solver = None
        self.solver_lock = threading.Lock()
        arms = list(runtime.selectable_arms)
        side = {"arm": {"type": "string", "enum": arms}} if arms else {}
        if not runtime.fixed_base:
            self.fields["navigate"] = {"x": number("Ego map X (m)."), "y": number("Ego map Y (m)."),
                "yaw": {**number("Final heading in the Ego map (rad). Defaults to the current heading."), "required": False}}
        if self.embodiment in ("steward-bot", "cobot-magic", "agilex-usd") and "lift" in self.limits:
            self.fields["set_lift"] = {"metres": number("Absolute lift joint position (m).", self.limits["lift"])}
        pose_docking = bool(arms and not runtime.fixed_base and os.environ.get("RSI_VERSION", os.environ.get("DORO_VERSION")) == "v9")
        if self.embodiment == "steward-bot" or pose_docking:
            self.fields["navigate"]["alignment"] = {"type": "string", "enum": ["fine"], "required": False,
                                                    "description": "Settle at the checked goal for tabletop alignment."}
        if self.embodiment == "steward-bot":
            self.fields["extend"] = {"metres": number("Absolute arm extension (m).", self.limits["reach"])}
            axes = [axis for axis in ("wrist_yaw", "wrist_roll") if axis in self.limits]
            self.fields["turn_wrist"] = {"axis": {"type": "string", "enum": axes}, "radians": number("Absolute joint angle (rad).")}
            if getattr(runtime, "shaft_alignment", False):
                self.fields["turn_wrist"]["alignShaft"] = {
                    "type": "string", "enum": ["wideLeft", "wideRight"], "required": False,
                    "description": "With open level jaws, refine nominal wrist_yaw from one visible resting shaft. "
                                   "Choose its wide end along wrist +Y (left) or -Y (right). Stops on ambiguity.",
                }
            for action in ("set_lift", "extend"):
                self.fields[action]["toleranceM"] = {
                    **number("Positive encoder tolerance in metres. Set for fine placement with measured load correction.",
                             {"lo": 0, "hi": runtime.config.block_linear_tol_m}),
                    "required": False,
                }
        pose_fields = {"frame": {"type": "string", "enum": ["base"]},
                       "position": vector(3, "Absolute pinch point [x,y,z] in base coordinates (m)."),
                       "orientation": vector(4, "Absolute tool orientation as a unit quaternion [w,x,y,z].")}
        self.port_pose = identity.get("tcpControl")
        self.planar = None
        if self.port_pose in ("planar_absolute", "planar_delta") or self.embodiment == "steward-bot":
            from steward.ego.planar_tcp import PlanarTcp
            self.planar = PlanarTcp(runtime.estimator.robot_model, self.limits, runtime.arm.geometry.gripper)
        if arms or self.port_pose in ("absolute", "planar_absolute"):
            self.fields["move_tcp"] = {**side, **pose_fields}
        elif self.port_pose in ("delta", "planar_delta"):
            self.fields["move_tcp_delta"] = {"frame": pose_fields["frame"],
                "translation": vector(3, "Displacement [x,y,z] along base axes (m)."),
                "rotation": vector(3, "Rotation vector about base axes (rad).")}
        paced = ("set_lift", "turn_wrist", "extend") if self.embodiment == "steward-bot" else ()
        if pose_docking:
            paced = ("move_tcp",)
        for action in paced:
            self.fields[action]["durationS"] = {
                **number("Interpolate the joint setpoint over simulated seconds.", {"lo": 0.05, "hi": runtime.config.block_settle_s}),
                "required": False,
            }
            self.fields[action]["holdS"] = {
                **number("Maintain the joint command after arrival for simulated seconds.",
                         {"lo": 0, "hi": runtime.config.block_settle_s}),
                "required": False,
            }
        self.fields["gripper"] = {**side, "mode": {"type": "string", "enum": ["open", "close"]}}
        self.fields["gripper"]["expect"] = {"type": "string", "enum": ["holding", "empty"], "required": False,
                                            "description": "Stop the block if the measured hand state differs."}
        self.contact = None
        if self.port_pose == "absolute" and rsi_v11.selected(self.embodiment, os.environ):
            from steward.rsi_v11.contact import MOTIONS, VIEWS, Contact

            if not all(view in runtime.camera_mounts for view in VIEWS):
                rsi_v11.configure(runtime)
            self.fields["contact"] = {"motion": {"type": "string", "enum": list(MOTIONS),
                "description": "One empty-hand appliance or drawer contact per block. Inspect the mechanism afterwards."}}
            self.contact = Contact(self)
        self.apertures = identity.get("gripperApertures", {})
        if self.apertures and arms:
            sides = [s for s in arms if s + "_link6" in self.apertures]
            if sides:
                self.fields["set_aperture"] = {"arm": {"type": "string", "enum": sides},
                    "metres": number("Target finger spacing (m).", {"lo": 0, "hi": max(self.apertures[s + "_link6"] for s in sides)})}

    def validate(self, actions):
        if not isinstance(actions, list) or not 0 < len(actions) <= self.runtime.config.block_max_actions:
            raise ValueError(f"Supply 1 to {self.runtime.config.block_max_actions} ordered actions.")
        for index, step in enumerate(actions):
            try:
                name = step.get("action") if isinstance(step, dict) else None
                if not isinstance(name, str) or name not in self.fields:
                    raise ValueError(f"Unsupported body action {name!r}")
                if name == "contact" and len(actions) != 1:
                    raise ValueError("Plan a contact by itself and observe its effect.")
                fields = self.fields[name]
                required = {k for k, f in fields.items() if f.get("required", True)}
                supplied = step.keys() - {"action"}
                if not required <= supplied <= fields.keys():
                    raise ValueError(f"{name} requires {sorted(required)} and accepts only {list(fields)}")
                for key in supplied:
                    spec = fields[key]
                    value = step[key]
                    if spec["type"] == "string":
                        if value not in spec["enum"]:
                            raise ValueError(f"{key} must be one of {spec['enum']}")
                    elif spec["type"] == "array":
                        if (not isinstance(value, list) or len(value) != spec["length"]
                                or not all(_finite(x) for x in value)):
                            raise ValueError(f"{key} needs {spec['length']} finite numbers")
                    elif not _finite(value) or not spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf):
                        raise ValueError(f"{key} outside the body's limits")
                if "orientation" in step and abs(math.hypot(*step["orientation"]) - 1) > 1e-5:
                    raise ValueError("orientation must be a unit quaternion")
                if step.get("toleranceM") == 0:
                    raise ValueError("toleranceM must be positive")
                if name == "turn_wrist":
                    if "alignShaft" in step and step["axis"] != "wrist_yaw":
                        raise ValueError("alignShaft requires wrist_yaw")
                    limits = self.limits[step["axis"]]
                    if not limits["lo"] <= step["radians"] <= limits["hi"]:
                        raise ValueError(f"{step['axis']} outside joint limits")
                if name == "set_aperture" and step["metres"] > self.apertures[step["arm"] + "_link6"]:
                    raise ValueError("finger spacing outside the selected hand's limits")
            except ValueError as exc:
                raise ValueError(f"Action {index + 1}: {exc}") from exc

    def _navigation(self, step, scene=None):
        runtime = self.runtime
        if scene is None:
            scene = runtime.ego_state()
        current = scene.entity(scene.self_id).pose.value["p"]
        if math.hypot(step["x"] - current[0], step["y"] - current[1]) > runtime.config.block_navigation_span_m:
            raise SkillFailed("Navigation target exceeds the configured single-action planning distance")
        params = {k: v for k, v in step.items() if k in ("x", "y", "yaw")}
        with runtime._lock:
            result = runtime.esim.predict(scene, "navigate", params)
        if not result["feasible"] or result["risk"] > runtime.config.max_risk:
            raise SkillFailed(f"Navigation refused: {result['issues']}")
        return result["plan"]

    def _arm_pose(self, step, joints, *, solve):
        side = step["arm"]
        with self.solver_lock:
            if self.embodiment == ROBOTWIN:
                if self.solver is None:
                    from steward.rsi_v9.robotwin_arm import RoboTwinArm

                    self.solver = RoboTwinArm()
                return self.solver.pose(step, joints, solve=solve)
            if self.solver is None:
                arm = self.runtime.arm
                self.solver = PiperIK(self.runtime.estimator.robot_model, self_clearance=arm.config.self_clearance,
                                      working_joints=arm.config.deploy_joints, collision_policy=arm.ik.collision_policy)
            ik = self.solver
            ik.set_base(lift=joints["lift"])
            names = ik.joint_names(side)
            seed = [joints[n] for n in names]
            offset = {"p": ik.tcp_offsets[side], "q": [1, 0, 0, 0]}
            if not solve:
                return pose_compose(ik.fk(side, seed, lift=joints["lift"]), offset)
            other = "L" if side == "R" else "R"
            ik.set_joints(other, [joints[n] for n in ik.joint_names(other)])
            flange = pose_compose({"p": step["position"], "q": step["orientation"]}, pose_inverse(offset))
            return dict(zip(names, ik.solve(side, flange["p"], flange["q"], q_init=seed, avoid_self=True), strict=True))

    def feedback(self):
        """Return the pinch point in base axes at the same sample as the encoders."""
        body = self.runtime.link.proprioception()
        out = {"stamp": body["stamp"], "joints": body["joints"], "grippers": body.get("grippers", {})}
        if self.runtime.selectable_arms:
            out["tcpInBase"] = {s: self._arm_pose({"arm": s}, body["joints"], solve=False)
                                for s in self.runtime.selectable_arms}
        elif self.planar is not None:
            out["tcpInBase"] = self.planar.pose(body["joints"])
        elif "tcpInBase" in body:
            out["tcpInBase"] = body["tcpInBase"]
        if "tcpInBase" in out:
            out["tcpSource"] = "encoder-fk" if self.runtime.selectable_arms or self.planar else "port-pose"
        return out

    def preview(self, actions):
        self.validate(actions)
        joints = dict(self.runtime.link.proprioception()["joints"])
        scene = self.runtime.ego_state() if any(a["action"] == "navigate" for a in actions) else None
        checks = []
        for index, step in enumerate(actions):
            try:
                if step["action"] == "navigate":
                    plan = self._navigation(step, scene)
                    pose = scene.entity(scene.self_id).pose.value
                    pose["p"][:2] = [step["x"], step["y"]]
                    pose["q"] = quat_from_yaw(plan["yaw"])
                elif step["action"] == "set_lift":
                    joints["lift"] = step["metres"]
                elif step["action"] == "extend":
                    joints["reach"] = step["metres"]
                elif step["action"] == "turn_wrist":
                    joints[step["axis"]] = step["radians"]
                elif step["action"] == "move_tcp" and self.runtime.selectable_arms:
                    joints.update(self._arm_pose(step, joints, solve=True))
                elif step["action"] in ("move_tcp", "move_tcp_delta") and self.planar is not None:
                    joints.update(self.planar.solve(step, joints))
                checks.append(step["action"])
            except (ValueError, RuntimeError, SkillFailed) as exc:
                return {"checked": checks, "feasible": False, "actionIndex": index + 1, "reason": str(exc)}
        return {"checked": checks, "feasible": True,
                **({"shaftAlignment": "Preview uses nominal yaw. Execute remeasures before closing."}
                   if any("alignShaft" in a for a in actions) else {}),
                **({"predictedTcpInBase": self.planar.pose(joints)} if self.planar else {}),
                "scope": "Checks action parameters, navigation paths and available IK. Predicted TCP is kinematic. Surface contact is unobserved. Check grasp and placement after execution."}

    def _key(self, request_id):
        if not isinstance(request_id, str) or str(UUID(request_id)) != request_id:
            raise ValueError("A canonical UUID is required for the work block")
        return "block-" + request_id

    def start(self, actions, request_id, owner):
        self.runtime._check_control(owner)
        self.validate(actions)
        key = self._key(request_id)
        with self.runtime._arm_selection_lock:
            if key in self.requests:
                previous = self.requests[key]
                if previous is None:
                    raise ValueError("Work block was cancelled before admission")
                original, job = previous
                if original != actions or self.runtime._receipt_generation.get(key) != self.runtime._generation:
                    raise ValueError("Request ID belongs to another work block or episode")
                return job.to_dict()
            self.runtime._receipt_generation[key] = self.runtime._generation
            try:
                job = self.executor.start("work_block", {"id": key, "plan": {"actions": actions}})
            except Exception:
                self.runtime._receipt_generation.pop(key, None)
                raise
            self.requests[key] = actions, job
            return job.to_dict()

    def cancel(self, request_id, owner):
        self.runtime._check_control(owner)
        key = self._key(request_id)
        with self.runtime._arm_selection_lock:
            request = self.requests.setdefault(key, None)
            current = self.executor.current
            if request is not None and current is request[1] and current.state == "running":
                return self.executor.stop(hold_base=False)
            return {"stopped": None}

    def execute(self, job, actions):
        result = job.postcondition = {"completed": 0, "total": len(actions)}
        try:
            for index, step in enumerate(actions):
                result["actionIndex"] = index + 1
                self._check_active()
                self._step(job, step)
                result["completed"] += 1
                job.log.append(f"{index + 1}. {step['action']} completed")
                if step["action"] in ("gripper", "set_aperture"):
                    sample = {"actionIndex": index + 1}
                    result.setdefault("handSamples", []).append(sample)
                    try:
                        report = self.runtime.link.proprioception()
                        sample.update(stamp=report["stamp"], grippers=report.get("grippers", {}))
                    except (HttpError, KeyError, OSError, RuntimeError, ValueError) as exc:
                        sample["feedbackError"] = str(exc)
                        raise
                    if "expect" in step:
                        hand = step["arm"] + "_link6" if step.get("arm") else self.runtime.arm.geometry.gripper
                        if sample["grippers"].get(hand, {}).get("holding") is not (step["expect"] == "holding"):
                            raise SkillFailed(f"Gripper did not confirm {step['expect']}. Inspect the object before moving.")
            job.message = f"Completed {len(actions)} body actions"
        except TaskCompleted:
            self._check_active()
            result["taskCompleted"] = True
            job.message = f"Task completed during action {result['actionIndex']}"
        finally:
            if self.runtime._skill_generation() == self.runtime._generation:
                try:
                    result["bodyFeedback"] = self.feedback()
                except Exception as exc:
                    result["feedbackError"] = str(exc)

    def _check_active(self):
        if self.executor._stop.is_set() or self.runtime._skill_generation() != self.runtime._generation:
            raise SkillStopped()

    def _step(self, job, step):
        name = step["action"]
        runtime, executor = self.runtime, self.executor
        side = step.get("arm")
        if name == "contact":
            self.contact.operate(step["motion"], job.postcondition)
            return
        if name == "navigate":
            plan = self._navigation(step)
            self._check_active()

            def hold_base():
                odom = executor._state()["odometry"]
                executor._command({"base": [odom["x"], odom["y"], odom["yaw"]]})

            def drive():
                executor._drive(job, plan["path"], plan["yaw"])
                if step.get("alignment") == "fine":
                    executor._translate_to(step["x"], step["y"], plan["yaw"], tol=executor.config.dock_position_tol)

            self._guard_motion(drive, hold_base)
            return
        if name == "gripper" or name == "set_aperture":
            link = side + "_link6" if side else runtime.arm.geometry.gripper
            if name == "set_aperture":
                spacing = step["metres"]
                maximum = self.apertures[link]
                def hold_fingers():
                    measured = runtime.link.proprioception()["grippers"][link]["openingM"]
                    runtime.link.command({"aperture": {link: min(max(measured, 0.), maximum)}})

                self._move({"aperture": {link: spacing}},
                           lambda state: abs(state["grippers"][link]["openingM"] - spacing) <= runtime.config.block_aperture_tol_m,
                           hold_fingers)
            else:
                self._check_active()
                runtime.link.command({"gripper": {link: step["mode"]} if side else step["mode"]})
                executor._wait(executor.config.grasp_wait_s)
            return
        if name in ("move_tcp", "move_tcp_delta") and self.port_pose in ("absolute", "delta"):
            self._move({"tcp": step}, lambda state: state["tcpAtTarget"], lambda: runtime.link.command({"tcpHold": True}))
            return
        if name in ("move_tcp", "move_tcp_delta"):
            joints = runtime.link.proprioception()["joints"]
            targets = self.planar.solve(step, joints) if self.planar else self._arm_pose(step, joints, solve=True)
        elif name == "set_lift":
            targets = {"lift": step["metres"]}
        elif name == "extend":
            targets = {"reach": step["metres"]}
        elif "alignShaft" in step:
            targets = {"wrist_yaw": self._shaft_yaw(job, step)}
        else:
            targets = {step["axis"]: step["radians"]}

        def hold_position():
            measured = runtime.link.proprioception()["joints"]
            runtime.link.command({"joints": {k: measured[k] for k in targets}})

        def arrived(state):
            for joint, target in targets.items():
                tolerance = runtime.config.block_angular_tol_rad if joint in self.angle_joints else runtime.config.block_linear_tol_m
                if abs(state["joints"][joint] - target) > tolerance:
                    return False
            return True

        if "durationS" in step or "holdS" in step or "toleranceM" in step:
            def paced_move():
                if "durationS" in step and name == "move_tcp":
                    self._ramp_pose(targets, step["durationS"])
                elif "durationS" in step:
                    executor._ramp_joints(targets, step["durationS"])
                else:
                    runtime.link.command({"joints": targets})
                self._settle(arrived)
                if "toleranceM" in step:
                    self._fine_slide(next(iter(targets)), step["metres"], step["toleranceM"])
                if step.get("holdS"):
                    executor._wait(step["holdS"])

            self._guard_motion(paced_move, hold_position)
        else:
            self._move({"joints": targets}, arrived, hold_position)

    def _shaft_yaw(self, job, step):
        """Refine an empty-hand approach, keeping the prescribed direction of the subsequent roll."""
        runtime = self.runtime
        body = runtime.link.proprioception()
        hand = body["grippers"][runtime.arm.geometry.gripper]
        if (hand["state"] != "open" or hand["holding"] or hand.get("holdingHandle")
                or abs(body["joints"]["wrist_roll"]) > runtime.config.block_angular_tol_rad):
            raise SkillFailed("Open and level the empty hand before measuring a resting shaft.")
        sample = runtime.shaft_at_pinch()
        self._check_active()
        x, y, _ = sample["towardWideInBase"]
        offset = math.pi / 2 if step["alignShaft"] == "wideLeft" else -math.pi / 2
        yaw = math.remainder(math.atan2(y, x) - offset, math.tau)
        limits = self.limits["wrist_yaw"]
        sample.update(actionIndex=job.postcondition["actionIndex"], nominalRad=step["radians"], targetRad=yaw)
        job.postcondition.setdefault("shaftAlignments", []).append(sample)
        if not limits["lo"] <= yaw <= limits["hi"] or abs(yaw - step["radians"]) > math.pi / 2:
            raise SkillFailed("The observed shaft requires a different approach. Inspect the ends before regrasping.")
        return yaw

    def _ramp_pose(self, targets, seconds):
        """Interpolate the solved physical joints directly. The executor accepts virtual axes."""
        link = self.runtime.link
        initial = link.proprioception()
        while True:
            state = self.executor._tick()
            self._check_active()
            t = min(1., (state["stamp"] - initial["stamp"]) / seconds)
            share = t * t * (3 - 2 * t)
            link.command({"joints": {k: initial["joints"][k] * (1 - share) + v * share for k, v in targets.items()}})
            if t >= 1:
                return

    def _fine_slide(self, joint, target, tolerance):
        """Correct steady encoder error within one ordinary arrival tolerance of the target."""
        link = self.runtime.link
        config = self.runtime.config
        limits = self.limits[joint]
        low = max(limits["lo"], target - config.block_linear_tol_m)
        high = min(limits["hi"], target + config.block_linear_tol_m)
        sample = link.proprioception()
        deadline = sample["stamp"] + config.block_settle_s
        command = target
        while sample["stamp"] < deadline:
            previous = sample["joints"][joint]
            self.executor._tick()
            self._check_active()
            sample = link.proprioception()
            actual = sample["joints"][joint]
            if abs(actual - previous) > tolerance / 2:
                continue
            if max(abs(target - actual), abs(target - previous)) <= tolerance:
                return
            command = min(high, max(low, command + target - actual))
            link.command({"joints": {joint: command}})
        raise SkillFailed(f"{joint} did not settle within {tolerance:g} m. Check clearance and encoder position.")

    def _move(self, command, arrived, hold):
        def issue_and_settle():
            self.runtime.link.command(command)
            self._settle(arrived)

        self._check_active()
        self._guard_motion(issue_and_settle, hold)

    def _guard_motion(self, motion, hold):
        try:
            motion()
        except TaskCompleted:
            # The terminal frame is frozen. Even a hold command would be a new action.
            raise
        except Exception:
            if self.runtime._skill_generation() == self.runtime._generation:
                try:
                    hold()
                except Exception as exc:
                    raise SkillFailed(f"Could not confirm motion stopped: {exc}. Observe the body before continuing.") from exc
            raise

    def _settle(self, arrived):
        executor = self.executor
        start = self.runtime.link.proprioception()["stamp"]
        while True:
            state = executor._tick()
            if arrived(self.runtime.link.proprioception()):
                return
            if state["stamp"] - start > self.runtime.config.block_settle_s:
                raise SkillFailed("Body control did not reach its target; observe the current position before retrying.")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)
