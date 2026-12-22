"""Guarded explicit motion for Universal Lite. No inferred grasp, drive, or recovery."""
from copy import deepcopy
import math
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from steward.ego.lite_port_motion import number, pose, prepare, xyzq
from steward.net import call, HttpError


def _atomic(robot, verb, args):
    """Convert a single relative command to one measured, absolute waypoint."""
    args = dict(args)
    twin = robot.group == "robotwin"
    wp = {}
    if "ticks" in args:
        if twin:
            raise ValueError("RoboTwin commands are synchronous. Omit ticks.")
        wp["ticks"] = args.pop("ticks")
    suffix = ""
    if twin:
        arm = str(args.pop("arm", "")).lower()
        suffix = {"l": "_left", "left": "_left", "r": "_right", "right": "_right"}.get(arm)
        if not suffix:
            raise ValueError("Choose arm L or R for RoboTwin.")
    if verb == "gripper":
        grip = args.pop("action", None)
        if grip not in ("open", "close"):
            raise ValueError("Gripper action must be open or close.")
        wp["gripper" + suffix] = grip
    elif verb in ("base_delta", "move_tcp_delta"):
        base = verb == "base_delta"
        if base and robot.group != "robocasa":
            raise ValueError("This robot has a fixed base.")
        dx, dy = (number(args.pop(k, 0)) for k in ("dx", "dy"))
        dz = 0. if base else number(args.pop("dz", 0))
        yaw = number(args.pop("dyaw", 0))
        limit = .20 if base else .12
        if math.hypot(dx, dy, dz) > limit + 1e-10 or abs(yaw) > .52:
            raise ValueError(f"Delta exceeds {limit} m or 0.52 rad. Check odometry axes.")
        if not any((dx, dy, dz, yaw)):
            raise ValueError("Provide a nonzero delta.")
        s = robot.state()
        o = s["odometry"]
        if base:
            wp["base"] = [o["x"] + dx, o["y"] + dy, o["yaw"] + yaw]
        elif robot.group == "robocasa":
            # Preserve measured wrist pitch and roll, not any earlier latched target.
            c, sn = math.cos(o["yaw"]), math.sin(o["yaw"])
            if abs(c * dy - sn * dx) > .002:
                raise ValueError("RoboCasa TCP must stay on the base forward axis; align base separately.")
            j = s["joints"]
            wp["joints"] = dict(lift=j["lift"] + dz, reach=j["reach"] + c*dx + sn*dy,
                                wrist_yaw=j["wrist_yaw"] + yaw, wrist_pitch=j["wrist_pitch"],
                                wrist_roll=j["wrist_roll"])
        else:
            tcp = pose(s["tcp" + suffix])
            tcp[:3, 3] += [dx, dy, dz]
            tcp[:3, :3] = Rotation.from_euler("z", yaw).as_matrix() @ tcp[:3, :3]
            wp["tcp" + suffix] = xyzq(tcp)
    else:
        raise ValueError(f"Unknown atomic motion {verb}")
    if args:
        raise ValueError(f"Unsupported {verb} parameters: {sorted(args)}")
    return wp


class LiteMotion:
    """Explicit sequences and atomic actions share validation, callbacks and telemetry."""
    def __init__(self, runtime):
        self.rt = runtime
        self.receipts, self.jobs = {}, {}
        self.current = self.worker = None
        self.idle = threading.Event()
        self.idle.set()

    def busy(self):
        return not self.idle.is_set()

    def stop(self):
        self.rt._stop_event.set()
        return {"stopping": self.busy()}

    def close(self):
        self.stop()
        if self.worker and self.worker is not threading.current_thread():
            self.worker.join(timeout=15)

    def _event(self, skill, phase, params, execution=None):
        if not self.rt.hooks.active:
            raise ValueError("The motion plugin is inactive. Check plugin status.")
        local = self.rt.binding.local
        local.skill = skill
        try:
            return self.rt.hooks.event(phase, params, execution)
        finally:
            del local.skill

    def _context(self, plan):
        return dict(waypoints=plan["waypoints"], commands=[p["command"] for p in plan["commands"]],
                    tracks=self.rt.corrections.snapshot(), plan=plan)

    def _predict(self, params, skill):
        rt = self.rt
        if self.busy():
            raise ValueError("Motion in progress")
        plan = dict(waypoints=[], commands=[], ticks=0)
        issues = []
        try:
            if set(params) == {"program_id"}:
                entry = rt.programs.get(params["program_id"])
                if not entry or entry["generation"] != rt.binding.generation:
                    raise ValueError("No current program waypoints. Re-measure and submit new waypoints.")
                plan.update(programFrame=entry["frame"], waypointVersion=entry["version"])
                wps = entry["waypoints"]
            elif set(params) == {"waypoints"}:
                wps = params["waypoints"]
            else:
                raise ValueError("Supply waypoints or program_id.")
            cmds = prepare(rt.robot, wps, rt.corrections.snapshot())
            plan.update(waypoints=deepcopy(wps), commands=cmds, ticks=sum(c["ticks"] for c in cmds))
            verdict = self._event(skill, "on_plan", self._context(plan))
            if verdict.get("reject"):
                raise ValueError("plugin veto: " + verdict["reject"])
        except (TypeError, KeyError, RuntimeError, ValueError, OverflowError) as exc:
            issues.append(str(exc)[:900])
        key = f"lite-rcpt-{len(self.receipts)+1}"
        rec = dict(id=key, skill=skill, params=deepcopy(params), used=False,
                   generation=rt.binding.generation, pluginRevision=rt.hooks.revision,
                   trackRevision=rt.corrections.revision, expiresAt=time.time()+180,
                   feasible=not issues, withinRiskLimit=not issues, risk=int(bool(issues)),
                   maxRisk=.35, riskScope="Waypoint checks and plugin veto only. No collision guarantee.",
                   issues=issues, blockers=[], plan=plan)
        self.receipts[key] = rec
        rt.audit("native_hooks", event="predict", receipt=rec)
        return deepcopy(rec)

    def predict(self, params):
        with self.rt.binding.serial:
            return self._predict(params, "move_arms")

    def receipt(self, receipt_id):
        r = self.receipts[receipt_id]
        now = time.time()
        stale = (now > r["expiresAt"] or self.rt.binding.generation != r["generation"]
                 or self.rt.hooks.revision != r["pluginRevision"]
                 or self.rt.corrections.revision != r["trackRevision"])
        if "waypointVersion" in r["plan"]:
            entry = self.rt.programs.get(r["params"]["program_id"])
            stale = stale or not entry or entry["version"] != r["plan"]["waypointVersion"]
        return dict(deepcopy(r), expired=stale, now=now)

    def job(self, job_id):
        return deepcopy(self.jobs[job_id])

    def wait(self, job_id, timeout=120.):
        if self.jobs[job_id]["state"] == "running":
            self.idle.wait(max(0., min(float(timeout), 180.)))
        return self.job(job_id)

    def run(self, receipt_id, owner=None):
        with self.rt.binding.serial:
            self.rt._check_control(owner)
            rec = self.receipt(receipt_id)
            if self.busy() or not rec["feasible"] or rec["used"] or rec["expired"]:
                raise ValueError("Receipt stale, used, refused or motion still running")
            self.receipts[receipt_id]["used"] = True
            jid = f"lite-job-{len(self.jobs)+1}"
            job = dict(id=jid, skill=rec["skill"], receipt=receipt_id, log=[], timing=[],
                       state="running", message="", postcondition={})
            self.current = self.jobs[jid] = job
            self.rt._stop_event.clear()
            self.idle.clear()
            self.worker = threading.Thread(target=self._execute, args=(job, rec["plan"]), daemon=True)
            self.worker.start()
            return self.job(jid)

    def atomic(self, verb, body):
        with self.rt.binding.serial:
            self.rt.binding._require()
            args = dict(body)
            owner = args.pop("owner", None)
            self.rt._check_control(owner)
            if self.busy():
                raise ValueError("Motion in progress")
            wp = _atomic(self.rt.robot, verb, args)
            rec = self._predict({"waypoints": [wp]}, verb)
            if not rec["feasible"]:
                raise ValueError("; ".join(rec["issues"]))
            job = self.run(rec["id"], owner)
        return self.wait(job["id"], 90.)

    def _steps(self):
        clock = self.rt.trial_clock
        return int(clock().get("physicsSteps", 0)) if clock else 0

    def _execute(self, job, plan):
        rt = self.rt
        status, note = "succeeded", "Sequence ended. Check actual poses and fresh RGB-D."
        sent = ticks = 0
        intended = None
        start = time.monotonic()
        try:
            start_step = self._steps()
            params = self._context(plan)
            for i, item in enumerate(plan["commands"]):
                cmd, total = item["command"], item["ticks"]
                for offset in range(0, total, 4):
                    if rt._stop_event.is_set():
                        raise InterruptedError("Stopped")
                    ev = dict(job=job["id"], skill=job["skill"], phase=job["skill"], waypoint=i,
                              stage="tracking" if offset else "before_command",
                              base_motion="possible" if rt.robot.group == "robocasa" else "fixed",
                              command=cmd, elapsed_physics_steps=max(0,self._steps()-start_step), clock_ticks=ticks)
                    job["lastMotion"] = ev
                    decision = self._event(job["skill"], "on_motion", params, ev)
                    if decision.get("action", "continue") != "continue":
                        raise InterruptedError(f'on_motion {decision["action"]}: {decision.get("reason", "")}')
                    if rt._stop_event.is_set():
                        raise InterruptedError("Stopped")
                    if offset == 0:
                        result = rt.link.command(cmd)
                        if isinstance(result, dict) and result.get("ok") is False:
                            raise ValueError("Robot port declined command")
                        intended = cmd
                        sent += 1
                    count = min(4, total-offset)
                    if rt.robot.group != "robotwin":
                        call("POST", rt.link.url + "/clock/wait", dict(seconds=.05*count,timeoutS=70),timeout=90)
                    ticks += count
                    rt.audit("actions", execution=ev, measured=rt.robot.state(), clock_ticks=ticks)
                job["log"].append(f"waypoint {i} elapsed")
        except InterruptedError as exc:
            status, note = "stopped", str(exc)
        except HttpError as exc:
            status, note = "failed", f"Robot port request ended ({getattr(exc,'status', 'HTTP')}). Check current state."
        except Exception as exc:
            status, note = "failed", str(exc)[:900]
        try:
            actual = rt.robot.state()
        except Exception:
            actual = {}
        # after_motion reads the completed state, while polling must not return a
        # terminal job before receipt invalidation and the scene update finish.
        job = deepcopy(job)
        job.update(state=status, message=note, postcondition=dict(actual=actual, intended=intended,
                   commands=sent, ticks=ticks, verification="Re-observe all relevant objects after motion"))
        job["timing"].append(dict(phase=job["skill"], wallS=round(time.monotonic()-start, 4)))
        self.current = job
        try:
            rt.binding.invalidate_receipts()
            rt.after_motion()
            rt.audit("native_hooks", event="job", job=job, commands=sent, ticks=ticks)
        except Exception as exc:
            job.update(state="failed", message=f"{note} / post-motion update failed: {exc}")
        finally:
            self.jobs[job["id"]] = job
            self.idle.set()
