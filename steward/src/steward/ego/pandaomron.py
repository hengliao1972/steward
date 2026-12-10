"""Observation and navigation runtime for the native PandaOmron."""

import copy
import itertools
import math
import threading
import time

from steward.authoring.imported_kitchens import PANDAOMRON, pandaomron_robot
from steward.ego.planner import Box2D, Grid, astar, build_grid, floor_obstacles
from steward.ego.universal_runtime import DEFAULT_RECEIPT_TTL_S, DirectRobotLink, UniversalEgoRuntime, _SkillJob
from steward.ego.view import EgoViewRenderer
from steward.math3d import wrap_angle
from steward.scene.schema import Entity, SceneState, exact
from steward.viewloop import ViewLoop, ViewSettings

# The chassis center sits behind the native mobilebase0_center site, in metres.
HALF_LENGTH = 0.35
HALF_WIDTH = 0.25
CENTER_OFFSET = 0.20
CLEARANCE = 0.015


def _base_obstacle(box: Box2D, yaw: float) -> Box2D:
    c = abs(math.cos(yaw - box.yaw))
    s = abs(math.sin(yaw - box.yaw))
    return Box2D(box.id, box.cx + CENTER_OFFSET * math.cos(yaw), box.cy + CENTER_OFFSET * math.sin(yaw), box.yaw,
                 box.hx + HALF_LENGTH * c + HALF_WIDTH * s + CLEARANCE,
                 box.hy + HALF_LENGTH * s + HALF_WIDTH * c + CLEARANCE)


def _escape_start(blocked: list[Box2D], start: tuple[float, float], goal: tuple[float, float],
                  grid: Grid) -> list | None:
    """Handle a shallow estimated overlap by translating away at the planned fixed yaw."""
    initial = [box.distance(*start) for box in blocked]
    if min(initial, default=0) < -0.08:
        return None
    towards_goal = math.atan2(goal[1] - start[1], goal[0] - start[0])
    for i in range(8):
        direction = towards_goal + i * math.pi / 4
        c, s = math.cos(direction), math.sin(direction)
        previous = initial
        for j in range(1, 46):
            distance = j * 0.01
            xy = (start[0] + c * distance, start[1] + s * distance)
            gaps = [box.distance(*xy) for box in blocked]
            if any(new < min(old, 0) - 1e-8 for old, new in zip(previous, gaps)):
                break
            if min(gaps, default=math.inf) >= grid.res:
                path = astar(grid, xy, goal, start_clear=0)
                if path is not None:
                    return [start, xy, *path[1:]]
                break
            previous = gaps
    return None


class _NavigationStopped(Exception):
    """The operator cancelled navigation before the next waypoint update."""


class PandaOmronEgoRuntime:
    """Own native observation and navigation, using Universal for perception and shared Ego APIs."""

    supported_skills = ("navigate",)
    supports_observation_requests = True
    unsupported_ego_routes = (("POST", "/ego/explore"), ("POST", "/clock/sleep"))

    _perception_members = frozenset({
        "acknowledge", "alert", "alerts_view", "annotate", "apply", "camera_calibration", "candidates",
        "capture_cameras", "compute_face_match", "control", "dropped", "estimator", "fixed_base",
        "fixed_heading", "forget", "gripper_pose", "inputs", "inspect", "localization_preview",
        "localization_status", "match_face", "perception_mode", "plan_view", "prepare_face_match",
        "prepare_novelanything", "query", "recording_evidence", "reflect", "screw_holes",
        "segmentation", "segmentation_preview", "selectable_arms", "set_plan", "stage_protect",
    })

    def __init__(self, link: DirectRobotLink, *, identity, out_dir, segmenter):
        self.link = link
        model = pandaomron_robot()
        self.perception = UniversalEgoRuntime(link, body=PANDAOMRON, identity=identity, robot_model=model,
                                              out_dir=out_dir, segmenter=segmenter)
        self._body = Entity.from_dict(self.perception.estimator.robot_model).rigid
        renderer = EgoViewRenderer()

        def render(settings: ViewSettings) -> tuple[bytes, str, dict]:
            scene = self.ego_state()
            return renderer.render(scene.to_dict(), settings), "image/jpeg", {
                "esVersion": scene.version, "t": round(scene.stamp, 3),
            }

        self.view = ViewLoop("ego-observation", render, renderer.close)
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self._observe_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._observation_thread = threading.Thread(target=self._observe_loop, name="pandaomron-observe", daemon=True)
        self._observed_episode: int | None = None
        self._receipts: dict[str, dict] = {}
        self._jobs: dict[str, _SkillJob] = {}
        self._next_receipt = itertools.count(1)
        self._next_job = itertools.count(1)
        self._latest_job: _SkillJob | None = None
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()

    def __getattr__(self, name: str):
        """Delegate the shared Ego interface members implemented by the perception runtime."""
        if name in self._perception_members:
            return getattr(self.perception, name)
        raise AttributeError(name)

    def start(self) -> None:
        """Start observing asynchronously so RGB-D can wait for the WorldHost main loop."""
        self.view.start()
        self._observation_thread.start()

    def stop(self) -> None:
        """Signal observation and motion to stop before releasing their shared Robot Port."""
        with self._lock:
            self._shutdown.set()
        self.stop_motion()
        if self._observation_thread.ident is not None:
            self._observation_thread.join()
        if self._worker is not None:
            self._worker.join()
        self.view.stop()
        self.perception.stop()

    def _observe_loop(self) -> None:
        previous = None
        while not self._shutdown.is_set():
            try:
                with self._observe_lock:
                    frame = self.link.sensors()
                    sample = tuple(frame.get(key) for key in ("episode", "stamp", "imaging", "masks"))
                    if sample != previous:
                        self.perception._refresh_perception(run_vlm=False)
                        scene = self.ego_state()
                        if self.link.proprioception()["episode"] != frame["episode"]:
                            continue
                        self.link.telemetry(scene.to_dict())
                        with self._lock:
                            self._observed_episode = frame["episode"]
                        previous = sample
                self.last_error = None
            except Exception as exc:
                if not self._shutdown.is_set():
                    self.last_error = f"Ego observation failed: {exc}"
                    with self._lock:
                        self._observed_episode = None
                    self.perception.alert(self.last_error, "runtime", level="warning")
                    previous = None
            self._shutdown.wait(0.25)

    def observe(self, request: dict | None = None) -> dict:
        """Serialize requested observations with the background refresh."""
        with self._observe_lock:
            return self.perception.observe(request)

    def summary(self) -> dict:
        """Return the perception summary with the latest native job and runtime error."""
        summary = self.perception.summary()
        with self._lock:
            summary["currentSkill"] = self._latest_job.to_dict() if self._latest_job is not None else None
            summary["runtimeError"] = self.last_error
        return summary

    def ego_state(self) -> SceneState:
        """Return a scene with native robot joints and schema-compatible object estimates."""
        with self.perception._lock:
            scene = self.perception.ego_state()
            joints = dict(self.perception.joints)
        for entity in scene.entities:
            if entity.id == scene.self_id:
                body = copy.deepcopy(self._body)
                body.root = exact("planar")
                for joint in body.joints:
                    if joint.id in joints:
                        joint.q = exact([joints[joint.id]])
                entity.body = body
                continue
            entity.role = "environment" if entity.category.value.startswith("wall") else "object"
            entity.category.unc = {"kind": "categorical", **entity.category.unc}
            variance = entity.pose.unc["cov"][0]
            diagonal = (variance, variance, variance, 1e-4, 1e-4, 1e-4)
            entity.pose.unc = {"kind": "gaussian",
                               "cov": [diagonal[i] if i == j else 0.0 for i in range(6) for j in range(6)]}
        return scene

    def predict(self, skill: str, params: dict) -> dict:
        """Store a navigation receipt bound to the sampled robot episode and time."""
        if skill not in self.supported_skills:
            raise ValueError(f"Unsupported native PandaOmron skill: {skill}")
        params = dict(params or {})
        proprio = self.link.proprioception()
        self.perception._ingest_header(proprio)
        now = proprio["stamp"]
        plan = {"skill": skill}
        issues = []
        try:
            plan.update(self._navigation_plan(params, proprio))
        except ValueError as exc:
            issues.append(str(exc))
        with self._lock:
            receipt_id = f"rcpt-{next(self._next_receipt)}"
            receipt = {"id": receipt_id, "skill": skill, "params": params,
                       "risk": 0.95 if issues else 0.05, "feasible": not issues,
                       "withinRiskLimit": not issues, "maxRisk": 0.35, "issues": issues,
                       "createdAt": round(now, 3), "expiresAt": round(now + DEFAULT_RECEIPT_TTL_S, 3),
                       "plan": plan, "blockers": [], "used": False}
            self._receipts[receipt_id] = receipt
            return copy.deepcopy(receipt)

    def receipt(self, receipt_id: str) -> dict:
        """Read a stored receipt and its expiration against the current robot clock."""
        now = self.link.proprioception()["stamp"]
        with self._lock:
            receipt = copy.deepcopy(self._receipts[receipt_id])
        return {**receipt, "now": round(now, 3), "expired": now > receipt["expiresAt"]}

    def acquire_control(self, owner: str) -> dict:
        """Assign the control owner and request cancellation of any running navigation."""
        with self._lock:
            result = self.perception.acquire_control(owner)
            self._cancel.set()
            return result

    def release_control(self, owner: str) -> dict:
        """Release control if the supplied owner holds it."""
        with self._lock:
            return self.perception.release_control(owner)

    def run(self, receipt_id: str, owner: str | None = None) -> dict:
        """Consume a feasible receipt when no other navigation is active."""
        ticket = self.receipt(receipt_id)
        with self._lock:
            self.perception._check_control(owner)
            if self._shutdown.is_set():
                raise RuntimeError("Ego Runtime is stopping")
            if self._latest_job is not None and self._latest_job.state == "running":
                raise RuntimeError(f"navigation {self._latest_job.id} is still running")
            receipt = self._receipts[receipt_id]
            if receipt["used"]:
                raise ValueError(f"receipt {receipt_id} was already executed")
            if not receipt["feasible"]:
                raise ValueError(f"receipt {receipt_id} is not feasible: {'; '.join(receipt['issues'])}")
            if ticket["expired"]:
                raise ValueError(f"receipt {receipt_id} expired at t={receipt['expiresAt']}")
            job = _SkillJob(id=f"job-{next(self._next_job)}", skill=receipt["skill"], receipt=receipt_id)
            self._cancel.clear()
            worker = threading.Thread(target=self._execute_job, args=(job, receipt["plan"]),
                                      name=f"pandaomron-{job.id}", daemon=True)
            worker.start()
            receipt["used"] = True
            self._jobs[job.id] = job
            self._latest_job = job
            self._worker = worker
            self.perception._log("skill", "navigate start")
            return job.to_dict()

    def job(self, job_id: str) -> dict:
        """Read the current navigation job status."""
        with self._lock:
            return self._jobs[job_id].to_dict()

    def wait(self, job_id: str, timeout: float = 120.0) -> dict:
        """Wait for completion up to a wall-clock timeout and return the latest job status."""
        with self._lock:
            job = self._jobs[job_id]
        job.done.wait(timeout=max(0.0, timeout))
        return self.job(job_id)

    def stop_motion(self) -> dict:
        """Request cancellation and identify the job that received it."""
        with self._lock:
            self._cancel.set()
            job = self._latest_job
            stopped = job.id if job is not None and job.state == "running" else None
            worker = self._worker
        if stopped is not None and worker is not None:
            worker.join(timeout=2)
        return {"stopped": stopped}

    def _navigation_plan(self, params: dict, proprio: dict) -> dict:
        odom = proprio["odometry"]
        start = (odom["x"], odom["y"])
        heading = odom["yaw"]
        goal = (params.get("x"), params.get("y"))
        goal_yaw = params.get("yaw", heading)
        if goal_yaw is None:
            goal_yaw = heading
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (*goal, goal_yaw)):
            raise ValueError("navigate requires finite x, y and optional yaw in radians")
        goal_yaw = wrap_angle(goal_yaw)
        if math.dist(start, goal) > 5:
            raise ValueError("Goal is outside the local navigation area; use an intermediate goal")
        with self._lock:
            observed_episode = self._observed_episode
        if observed_episode != proprio["episode"]:
            raise ValueError("Wait for the first Ego observation before planning a route")
        scene = self.ego_state()
        # Native kitchens expose floor slabs as sensed entities, including the underfloor backing.
        floor_ids = {entity.id for entity in scene.entities if entity.category.value.startswith("floor_")}
        obstacles = floor_obstacles(scene, floor_ids, ground_clearance=CLEARANCE)
        blocked = [_base_obstacle(box, heading) for box in obstacles]
        if any(box.contains(*goal) for box in blocked):
            raise ValueError("Goal overlaps an observed obstacle")
        if abs(wrap_angle(goal_yaw - heading)) > 0.04:
            turn_radius = math.hypot(HALF_LENGTH + CENTER_OFFSET, HALF_WIDTH) + CLEARANCE
            if any(box.distance(*goal) <= turn_radius for box in obstacles):
                raise ValueError("Insufficient clearance at the goal for the requested turn")
        grid = build_grid(blocked, 0, [start, goal], res=0.03)
        if any(box.contains(*start) for box in blocked):
            path = _escape_start(blocked, start, goal, grid)
        else:
            path = astar(grid, start, goal, start_clear=0)
        if path is None:
            raise ValueError("No collision-free path to the requested goal")
        return {"x": goal[0], "y": goal[1], "yaw": goal_yaw, "heading": heading,
                "path": path, "episode": proprio["episode"], "stamp": proprio["stamp"]}

    def _execute_job(self, job: _SkillJob, plan: dict) -> None:
        started = time.monotonic()
        state, message = "failed", "Navigation worker exited before reporting a result"
        try:
            message = self._execute_navigation(plan)
            state = "succeeded"
        except _NavigationStopped:
            state, message = "stopped", "stopped"
        except Exception as exc:
            state, message = "failed", f"{type(exc).__name__}: {exc}"
            self.perception.alert(message, "skill")
        finally:
            with self._lock:
                job.state, job.message = state, message
                job.timing.append({"phase": job.skill, "wallS": round(time.monotonic() - started, 3)})
                if state == "failed":
                    self.last_error = message
                job.done.set()

    def _execute_navigation(self, plan: dict) -> str:
        feedback = self.link.proprioception()
        if (feedback["episode"], feedback["stamp"]) != (plan["episode"], plan["stamp"]):
            raise ValueError("Navigation observation is stale; predict again")

        # Keep the planned orientation during translation, then turn at the checked goal.
        for x, y in plan["path"][1:]:
            feedback = self._track_base(feedback, [x, y, plan["heading"]])
        feedback = self._track_base(feedback, [plan["x"], plan["y"], plan["yaw"]])
        odom = feedback["odometry"]
        return f"arrived at ({odom['x']:.3f}, {odom['y']:.3f}), yaw={odom['yaw']:.3f} rad"

    def _track_base(self, feedback: dict, target: list[float]) -> dict:
        best = math.inf
        last_progress = feedback["stamp"]
        deadline = last_progress + 15
        settled = 0
        while feedback["stamp"] <= deadline:
            if self._cancel.is_set():
                raise _NavigationStopped
            odom = feedback["odometry"]
            position_error = math.hypot(target[0] - odom["x"], target[1] - odom["y"])
            heading_error = abs(wrap_angle(target[2] - odom["yaw"]))
            settled = settled + 1 if position_error < 0.03 and heading_error < 0.04 else 0
            if settled >= 4:
                return feedback
            error = position_error + 0.3 * heading_error
            if error < best - 0.002:
                best, last_progress = error, feedback["stamp"]
            elif not settled and feedback["stamp"] - last_progress > 2:
                raise RuntimeError(f"base stalled near ({odom['x']:.3f}, {odom['y']:.3f})")
            response = self.link.command({"base": target, "episode": feedback["episode"], "stamp": feedback["stamp"]})
            feedback = {"episode": response["episode"], "stamp": response["t"], "odometry": response["odometry"]}
            self.perception._ingest_header(feedback)
        raise RuntimeError(f"base timed out tracking ({target[0]:.3f}, {target[1]:.3f})")
