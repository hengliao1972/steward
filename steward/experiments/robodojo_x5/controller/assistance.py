"""Bounded observation requests at stationary X5 recovery poses."""

from dataclasses import asdict
from uuid import uuid4

from . import witness
from .device import check, world
from .monitor import ExecutionMonitor, Limits, Sample, Status
from .motion import action
from .parameters import PROPOSED
from .servo import Reading
from .spatial_state import hand


class NeedView(Exception):
    """The interrupted stroke has already returned to a verified exterior pose."""


def confirmed(s):
    return (
        s["normalAgeSteps"] is not None
        and s["normalAgeSteps"] <= 12
        and bool(s.get("planeEvidence", {}).get("confirmed"))
    )


class Assistance:
    """One independent wrist survey per grasp. Only an assist receipt can dispatch it."""

    def __init__(self, *, delegate_entry=False):
        self.delegate_entry = delegate_entry
        self.request = None
        self.used = False
        self.plan = None
        self.reposition = None

    def assess(self, engine, **facts):
        b, a = engine.b, engine.a
        s = b.spatial
        check(s["step"] == b.step and not b.done, "stale monitor input")
        sample = Sample(
            step=b.step,
            remaining=800 - b.step,
            grip_ok=1.5 < b.gap[a] < 32,
            observed=s["mode"] == "observed",
            sigma_mm=s["sigmaMM"],
            sources=len(set(s["sourceViews"])),
            **facts,
        )
        d = self.monitor.assess(sample)
        engine.log("monitor", sample=asdict(sample), **asdict(d))
        check(d.status != Status.SAFETY_STOP, d.reason)
        if d.status == Status.NEEDS_ASSISTANCE:
            realign = d.request == "backoff_realign"
            if not realign:
                check(
                    not self.used and (not engine.parked or self.reposition is not None),
                    "no further independent wrist available",
                )
            check(
                b.step + 165 < 800 and (realign or b.gap[engine.other] > 70),
                "observer or return reserve unavailable",
            )
            self.request = dict(
                id=uuid4().hex,
                **asdict(d),
                step=b.step,
                remaining=800 - b.step,
                **(
                    dict(maxLateralErrorMM=sample.entry_limit_mm or PROPOSED["maxLateralErrorMM"])
                    if realign
                    else dict(observerArm=engine.other)
                ),
                sourceViews=s["sourceViews"],
                normalAgeSteps=s["normalAgeSteps"],
                outsideMM=s["outside_mm"],
                lateralMM=s["lateral_mm"],
                sigmaMM=s["sigmaMM"],
            )
            engine.log("request-assistance", request=dict(self.request))
        return d

    def approach(self, engine, partial):
        self.monitor = ExecutionMonitor(Limits(retries=1))
        s = engine.b.spatial
        # A completed approach may be too far off axis for the next stroke.
        # Quote only an axial withdrawal. An existing observer may stay parked.
        if not partial and s["lateral_mm"] > PROPOSED["maxLateralErrorMM"]:
            self.assess(
                engine,
                lateral_mm=s["lateral_mm"],
                entry_limit_mm=PROPOSED["maxLateralErrorMM"],
                recoverable=(
                    s["directAgeSteps"] == 0
                    and bool(s["sourceViews"])
                    and 3 <= s["outside_mm"] <= 12
                    and s["lateral_mm"] <= 6
                    and s["sigmaMM"] <= 2.5
                    and s["identity"]["grasp_id"] == engine.b.binding[1]
                ),
            )
            return True
        # A qualified tip shortfall is recoverable. Require fresh orientation before pushing.
        self.assess(
            engine,
            missed=bool(partial),
            recoverable=bool(partial),
            orientation_confirmed=confirmed(s) if partial else None,
        )
        return self.request is not None

    def stalled(self, engine, report):
        """Request a separate outward command after a verified, exterior shortfall."""
        b, t = engine.b, engine.track
        prior = b.spatial
        outer = report.get("outer", False)
        if outer:
            stage_ok = (
                prior["phase"] in ("centered", "after-pivot") and 20 <= prior["outside_mm"] <= 40
            )
        else:
            stage_ok = prior["phase"] == "approach-tip" and 12 <= prior["outside_mm"] <= 20
        check(
            not b.done
            and report["step"] == b.step
            and report["fromStep"] == t.last == prior["step"]
            and stage_ok
            and prior["graspPose"]["used"]
            and prior["directAgeSteps"] == 0
            and prior["mode"] == "observed"
            and prior["lateral_mm"] <= PROPOSED["maxLateralErrorMM"],
            "unconfirmed pre-stall pose",
        )
        s = engine.scan("blocked-tip")
        self.monitor = ExecutionMonitor()
        self.assess(
            engine,
            final_approach=True,
            missed=True,
            requested_mm=report["plannedMM"],
            advanced_mm=report["advanceMM"],
            goal_error_mm=report["positionErrorMM"],
            lateral_mm=report["lateralMM"],
            recoverable=(
                s["step"] == b.step
                and s["identity"] == prior["identity"]
                and s["identity"]["grasp_id"] == b.binding[1]
                and s["graspPose"]["used"]
                and s["directAgeSteps"] == 0
                and 12 <= s["outside_mm"] <= (42 if outer else 22)
                and abs(s["outside_mm"] - prior["outside_mm"] + report["advanceMM"]) <= 3
                and s["lateral_mm"] <= PROPOSED["maxLateralErrorMM"]
                and s["sigmaMM"] <= 2.5
            ),
        )
        self.request.update(approachFeedback=dict(report))
        return Reading(b.step, t.x[:3].copy(), -s["outside_mm"], s["lateral_mm"], b.gap[engine.a])

    def entry(self, engine):
        """Check the existing entry survey condition before moving the other wrist."""
        if not self.delegate_entry or engine.parked or engine.surveyed:
            return False
        s = engine.scan("entry") if engine.track.last != engine.b.step else engine.b.spatial
        if not engine.needs_survey("entry", s):
            return False
        self.monitor = ExecutionMonitor()
        self.assess(engine, observer_permission_required=True)
        return True

    def lost(self, engine):
        s = engine.b.spatial
        check(s["mode"] != "observed" and s["outside_mm"] >= 20, "no safe observation standoff")
        self.monitor = ExecutionMonitor()
        self.assess(engine, last_view=True)

    def blocked(self, engine, limits, report, error):
        if not hasattr(self, "stroke_monitor"):
            self.stroke_monitor = ExecutionMonitor(
                Limits(retries=limits["maxRetries"], max_lateral_mm=limits["maxLateralErrorMM"])
            )
        self.monitor = self.stroke_monitor
        self.assess(
            engine,
            missed=True,
            recoverable=True,
            goal_error_mm=error,
            lateral_mm=report["lateralMM"],
            requested_mm=report["plannedMM"],
            advanced_mm=report["advanceMM"],
        )

    def backed_off(self, engine):
        if not self.request:
            self.assess(
                engine, at_retry_pose=True, orientation_confirmed=confirmed(engine.b.spatial)
            )
        if self.request:
            raise NeedView()

    def after_withdrawal(self, engine):
        """Quote an optional change of viewpoint, never an implicit camera move."""
        b = engine.b
        s = b.spatial
        if (
            self.used
            or not engine.parked
            or not self.request
            or self.request["reason"] != "approach_stalled"
            or confirmed(s)
            or s["step"] != b.step
            or s["outside_mm"] < 20
            or s["directAgeSteps"] != 0
            or not s["graspPose"]["used"]
            or b.step + 190 >= 800
        ):
            return
        H = hand(b, engine.a)
        pose = engine.grasp_pose.last
        self.reposition = witness.raised_view(
            b,
            engine.a,
            engine.track.hook,
            engine.env,
            H.world(engine.track.x[:3]),
            H.R @ pose.basis,
            min(26, engine.m["center"][2] * 0.32),
        )
        if self.reposition and b.step + self.reposition[1]["steps"] + 165 < 800:
            self.assess(engine, at_retry_pose=True, orientation_confirmed=False)

    def prepare(self, engine):
        """Quote a screened outbound and return path without moving either arm."""
        b, a = engine.b, engine.a
        s = b.spatial
        check(
            self.request
            and not self.used
            and (
                not engine.parked
                or self.reposition is not None
                and self.request["request"] == "measure_orientation"
            )
            and s["step"] == b.step
            and s["outside_mm"] >= 18,
            "unavailable recovery pose",
        )
        H = hand(b, a)
        self.normal = H.R @ engine.track.x[3:6]
        self.focus = H.world(engine.track.x[:3])
        self.plan = self.reposition or witness.camera_plan(
            b, a, engine.track.hook, self.normal, engine.env, self.focus, radial=H.R @ engine.h
        )
        check(self.plan is not None, "no screened independent view")
        quote = self.plan[1]
        check(b.step + quote["steps"] + 155 < 800, "observer exceeds remaining budget")
        if (
            getattr(b, "fuse_grasp", False)
            and self.request["reason"] == "tracking_lost"
            and engine.grasp_pose is not None
            and engine.grasp_pose.first is None
            and b.step + quote["steps"] + 3 * 12 + 155 < 800
        ):
            # One bounded s1_assist receipt, including up to three short
            # vertical moves. Each target and return is screened again live.
            quote = dict(quote, maxFrames=4, baselineMM=12, reservedSteps=quote["steps"] + 36)
        self.request.update(poseStep=b.step, view=quote, remaining=800 - b.step)
        return dict(phase="needs_assistance", assistance=dict(self.request))

    def inspect(self, engine, cmd):
        b, a = engine.b, engine.a
        req = self.request
        check(
            req
            and not self.used
            and self.plan is not None
            and b.step == req["poseStep"]
            and cmd["requestId"] == req["id"]
            and cmd["observerArm"] == engine.other,
            "stale observation request",
        )
        self.used = True
        first = b.step
        if req["request"] == "authorize_survey":
            engine.surveyed = True
            view = engine.inspect(prepared=self.plan)
            check(view and view["step"] > first, "observer did not acquire a new image")
            s = b.spatial
            check(
                b.step > first
                and s["step"] == b.step
                and s["mode"] == "observed"
                and s["directAgeSteps"] == 0
                and s["sigmaMM"] <= 4
                and s["outside_mm"] >= 18
                and not b.done,
                "entry survey gave no fresh center",
            )
            reading = engine.read("entry")
            evidence = dict(
                viewStep=view["step"],
                views=view["sourceViews"],
                plane=view["planeEvidence"],
                currentViews=s["sourceViews"],
                currentPlane=s["planeEvidence"],
                outsideMM=s["outside_mm"],
                angleDeg=s["axisAngleDeg"],
            )
            engine.log("assistance-complete", requestId=req["id"], **evidence)
            self.request = None
            return reading, dict(phase="observed", requestId=req["id"], **evidence)
        gap = b.gap[a]
        active = b.tcp[a].copy()
        home = b.tcp[engine.other].copy()
        want_plane = req["request"] == "measure_orientation"
        evidence = {}

        def capture(arm):
            s = engine.scan("observer")
            check(
                s["step"] == b.step and s["identity"]["grasp_id"] == b.binding[1] and not b.done,
                "stale observer evidence",
            )
            engine.log(
                "assistance-view",
                requestId=req["id"],
                arm=arm,
                sources=s["sourceViews"],
                plane=s["planeEvidence"],
            )
            direct = (
                s["mode"] == "observed"
                and s["directAgeSteps"] == 0
                and s["sigmaMM"] <= 4
                and s["outside_mm"] >= 18
                and b.step > first
            )
            plane = confirmed(s) and arm in s["planeEvidence"]["confirmed"]
            if direct and (plane if want_plane else arm in s["sourceViews"]):
                evidence.update(
                    viewStep=b.step,
                    views=s["sourceViews"],
                    plane=s["planeEvidence"],
                    outsideMM=s["outside_mm"],
                    angleDeg=s["axisAngleDeg"],
                )
                return True
            return False

        def next_view(arm):
            # Seek independent temporal corroboration from a new wrist pose.
            point = b.tcp[arm].copy()
            point[2, 3] += 0.012
            end, n, _ = witness.check_path(
                b, arm, b.q[arm], point, a, engine.env, world(self.focus), view=True
            )
            _, back, _ = witness.check_path(b, arm, end, home, a, engine.env, world(self.focus))
            check(b.step + n + back + 125 < 800, "second view exceeds reserve")
            if extended and b.step - first + n + 3 + back > req["view"]["reservedSteps"]:
                return False
            action(b, arm, "observer-baseline", point)
            witness.check_hold(b, a, active, gap, gap_limit=1.0)
            return capture(arm)

        extended = (
            getattr(b, "fuse_grasp", False)
            and req.get("reason") == "tracking_lost"
            and req.get("view", {}).get("maxFrames") == 4
        )
        if extended:
            engine.grasp_pose.pending = engine.grasp_pose.survey = None

        def collect(arm):
            if capture(arm):
                return True
            tracker = engine.grasp_pose if extended else None
            first_survey = tracker.survey if tracker else None
            if next_view(arm):
                return True
            if tracker is None or tracker.first is not None:
                return False
            survey = tracker.survey
            if survey is None:
                return False

            def fresh_partial():
                frame = tracker.pending
                return (
                    tracker.survey is survey
                    and frame is not None
                    and frame.surface.step == b.step
                    and min(frame.surface.edges) < 24
                    and 0 < b.step - survey.pose.step < 14
                )

            # A complete first view already counts as one observation. A
            # sparse second view needs one more frame, never the first one.
            if first_survey is not None:
                return survey is first_survey and fresh_partial() and next_view(arm)
            # A later direct measurement or a fused pair also counts once.
            # Seek a new single view or a disjoint pair, within the quote.
            if survey.pose.step != b.step:
                return False
            if next_view(arm):
                return True
            return fresh_partial() and next_view(arm)

        previous_return = engine.parked
        engine.parked = witness.watch(
            b,
            a,
            engine.track.hook,
            self.normal,
            engine.env,
            engine.log,
            collect,
            self.focus,
            prepared=self.plan,
        )
        witness.check_hold(b, a, active, gap, gap_limit=1.0)
        check(b.gap[engine.other] > 70, "observer hand not clear after inspection")
        check(engine.parked and evidence, "independent view did not establish fresh evidence")
        if previous_return:
            back_to_park = engine.parked

            def return_both():
                back_to_park()
                previous_return()

            engine.parked = return_both
        engine.surveyed = True
        engine.log("assistance-complete", requestId=req["id"], **evidence)
        self.request = None
        s = b.spatial
        reading = Reading(
            b.step, engine.track.x[:3].copy(), -s["outside_mm"], s["lateral_mm"], b.gap[a]
        )
        return reading, dict(phase="observed", requestId=req["id"], **evidence)
