"""Per-skill spatial memory, observation selection and bounded pose correction."""

import json
import time

import numpy as np
from rap.adapters.robodojo import pyrua_planner as planner
from scipy.spatial.transform import Rotation

from . import witness
from .device import check, dump, kin, world
from .features3d import (
    Sample,
    corroborate,
    observe,
    project,
    register,
    rim_patch,
    shaft_observation,
)
from .grasp_pose import GraspPose
from .opening import OpeningCheck
from .recovery import AttemptFailed
from .relations import align
from .servo import Reading
from .spatial_state import Identity, Track, angle, hand


def write_state(b, record):
    # Freeze mutable arrays at the observation boundary.
    frozen = json.loads(json.dumps(record, allow_nan=False, default=lambda x: x.tolist()))
    b.spatial = frozen
    dump(b.dir / "spatial.json", frozen)
    with (b.out / "spatial.jsonl").open("a") as f:
        print(json.dumps(frozen, allow_nan=False), file=f)


def grasp_cost(b, a, m, g):
    """Rank the expected aperture footprint in the moving wrist, before IK."""
    from .hang import local_frame

    x, h = local_frame(m, g)
    T = hand(b, a)
    proj = [project(b, a, T.world(x + [dx, 0, 0])) for dx in (0, 12, 24)]
    border = min(v["edgePX"] if v else -640 for v in proj)
    g["projectedBorderPX"] = border
    # The camera must see the outer handle, not the far side behind the mug.
    side = float(h[2])
    return g["score"] + min(65, max(0, 18 - border) * 0.45) + max(0, 0.45 - side) * 85


def exterior_pair(samples, arm, other, H, hook, previous, anchor):
    """Two independent, agreeing depth slices at exterior standoff only."""
    axis = hook["axis"] / np.linalg.norm(hook["axis"])
    pair = []
    for view in (arm, other):
        options = [s for s in samples if s.view == view and s.method == "slices"]
        if len(options) != 1:
            return []
        s = options[0]
        if not (
            s.center.shape == (3,)
            and np.isfinite([*s.center, s.sigma, s.width]).all()
            and 0 < s.sigma <= 5
            and 12 < s.width < 49
            and np.linalg.norm(s.center - previous) <= 14
            and np.linalg.norm(s.center - anchor) <= 48
            and (H.world(s.center) - hook["tip"]) @ axis >= 18
        ):
            return []
        pair.append(s)
    a, b = pair
    if np.linalg.norm(a.center - b.center) > 6 or abs(a.width - b.width) > 4:
        return []
    return pair


class Engine:
    def __init__(self, b, a, m, k, prior, h, env, event, *, confirm_plane=False):
        self.confirm_plane = confirm_plane
        self.b, self.a, self.m, self.prior, self.h, self.env, self.log = (
            b,
            a,
            m,
            prior,
            h,
            env,
            event,
        )
        self.grasp_pose = GraspPose(b, a, m, prior, h) if getattr(b, "track_grasp", False) else None
        self.other = "right" if a == "left" else "left"
        self.track = Track(
            Identity(b.episode, a, *b.binding), prior, np.cross(h, [1.0, 0.0, 0.0]), k
        )
        self.surveyed = False
        self.rechecked = False
        self.patches = {}
        self.recentered = False
        self.grasp_center = None
        self.opening = OpeningCheck() if getattr(b, "confirm_opening", False) else None
        self.contour_checked = False
        self.parked = None

    def exterior_observation(self, phase, views, candidates):
        """Reacquire only while centering outside the shaft with two available wrists."""
        b, t = self.b, self.track
        if not (
            getattr(b, "steady_lift", False)
            and self.parked
            and phase == "centered"
            and t.direct is not None
            and 0 < b.step - t.direct <= 14
            and np.linalg.norm(t.x[:3] - self.prior) > 18
            and self.a in views
            and self.other in views
        ):
            return [], None
        if not self.recentered and not candidates:
            # After a large shift both rails may lie outside the initial crop.
            seed, anchor, source = t.x[:3], self.prior, "track"
        elif self.recentered and not self.contour_checked and self.grasp_center is not None:
            # A closed loop can disagree with registration of a small surface patch.
            # Use the loop only as a search seed. Both wrists must see opposed edges.
            loops = [
                s
                for s in candidates
                if s.view == self.other
                and s.method == "contour"
                and s.sigma <= 3
                and 6 < np.linalg.norm(s.center - t.x[:3]) <= 14
            ]
            if len(loops) != 1:
                return [], None
            seed, anchor, source = loops[0].center, self.grasp_center, "contour"
        else:
            return [], None
        # The 2 mm depth histogram has two 1 mm phases. Never combine votes
        # from different binnings as independent camera evidence.
        for shift in (0.0, 1.0):
            center = seed + [shift, 0, 0]
            shifted = [
                s
                for view in (self.a, self.other)
                for s in observe(b, self.a, self.m, t.hook, center, self.h, view)
            ]
            pair = exterior_pair(
                shifted, self.a, self.other, hand(b, self.a), t.hook, t.x[:3], anchor
            )
            if pair and (
                source != "contour" or all(np.linalg.norm(s.center - seed) <= 6 for s in pair)
            ):
                return pair, source
        return [], None

    def scan(self, phase, views=None):
        b = self.b
        t = self.track
        t.begin(b)
        if t.seen is None:
            self.patches.clear()
            self.recentered = False
        begin = time.monotonic()
        views = views or (self.a, "front", self.other)
        candidates = []
        rods = []
        prior = t.x[:3].copy() if self.recentered and t.seen is not None else self.prior
        body = None
        if self.grasp_pose is not None and self.a in views:
            supplement = None
            if phase == "grasp" and "front" in views:
                supplement = "front"
            elif self.other in views and (phase == "observer" or self.grasp_pose.active):
                supplement = self.other
            body = self.grasp_pose.update(b, self.a, self.m, t, phase, supplement)
            if self.grasp_pose.active:
                self.patches.clear()
            if body is not None:
                prior = body.center
                candidates.append(body)
        for view in views:
            # Never count the same wrist twice. Other cameras vote independently.
            if body is None or view not in (self.a, body.view):
                candidates.extend(observe(b, self.a, self.m, t.hook, prior, self.h, view))
            fit = shaft_observation(b, view, t.hook)
            if fit is not None:
                rods.append((view, fit))
        t.refine_rod(rods)
        pair, source = (
            ([], None) if body is not None else self.exterior_observation(phase, views, candidates)
        )
        if pair:
            self.patches.clear()
            self.recentered = True
            self.contour_checked |= source == "contour"
            candidates = pair
        # A short registration bridges rod occlusion only from a directly measured rim.
        evidence = []
        for v, (step, patch, center, width, tcp, gap) in self.patches.items():
            age = b.step - step
            if v not in views or t.seen is None or t.mode == "lost" or age > 20:
                continue
            current = rim_patch(b, self.a, v, t.hook, center)
            if age <= 14:
                match = register(patch, current, center)
            else:
                # The 14-step prediction limit is unchanged. Require continuity
                # through the preceding observation and a current two-way match.
                if candidates or step != t.direct or t.mode != "observed":
                    continue
                T = b.tcp[self.a]
                match = corroborate(
                    patch,
                    current,
                    center,
                    age=age,
                    phase=phase,
                    rotation=kin.rotation_error(tcp[:3, :3], T[:3, :3]),
                    gap_change=abs(gap - b.gap[self.a]),
                    travel=1000 * np.linalg.norm(T[:3, 3] - tcp[:3, 3]),
                )
                if match is not None:
                    evidence.append(
                        dict(
                            view=v,
                            age=age,
                            sourceStep=step,
                            shiftMM=float(np.linalg.norm(match - center)),
                        )
                    )
            if match is not None:
                candidates.append(Sample(v, "rim-icp", match, width, 4.0))
        correction = None
        observations = candidates
        if self.opening and not pair and body is None:
            confirmed = self.opening.confirm(b, t, phase, candidates)
            if confirmed:
                current, correction = confirmed
                self.patches.clear()
                t.seen = t.direct = t.normal_step = t.shape = None
                observations = [current]
        selected = t.update(observations, exterior_reacquisition=bool(pair))
        if self.opening:
            self.opening.remember(t, phase, selected)
        if phase == "grasp" and len(t.sources) >= 2 and t.direct == b.step:
            self.grasp_center = t.x[:3].copy()
        for s in selected:
            if s.method != "rim-icp":
                self.patches[s.view] = (
                    b.step,
                    rim_patch(b, self.a, s.view, t.hook, s.center),
                    s.center,
                    s.width,
                    b.tcp[self.a].copy(),
                    b.gap[self.a],
                )
        from .feedback import plane_evidence

        planes = plane_evidence(self, phase) if self.confirm_plane else {}
        state = t.state(b)
        state.update(planeEvidence=planes, shaftRadiusMM=float(t.hook["radius"]))
        state.update(
            phase=phase,
            captureNS=getattr(b, "capture", None),
            gripMM=b.gap[self.a],
            measurements=[p.record() for p in candidates],
            accepted=[p.method for p in selected],
            twoWayCandidates=evidence,
            exteriorReacquisition=bool(pair),
            exteriorSeed=source,
            processingMS=(time.monotonic() - begin) * 1000,
        )
        if self.grasp_pose is not None:
            state["graspPose"] = dict(
                self.grasp_pose.record, used=any(s.method == "rim-handle" for s in selected)
            )
        if correction:
            state["openingRecheck"] = correction
        write_state(b, state)
        return state

    def inspect(self, *, prepared=None):
        b = self.b
        a = self.a
        t = self.track
        normal = hand(b, a).R @ t.x[3:6]
        if self.parked:
            return

        captured = None

        def collect(arm):
            nonlocal captured
            s = self.scan("observer")
            captured = s
            # Keep the camera in place when it alone explains the aperture.
            return s["sourceViews"] == [arm] and s["mode"] == "observed"

        self.parked = witness.watch(
            b,
            a,
            t.hook,
            normal,
            self.env,
            self.log,
            collect,
            hand(b, a).world(t.x[:3]),
            radial=hand(b, a).R @ self.h,
            prepared=prepared,
        )
        if b.step != t.last:
            self.scan("observer-return")
        return captured

    def return_observer(self):
        if self.parked:
            finish, self.parked = self.parked, None
            finish()

    def needs_survey(self, phase, state):
        b, t = self.b, self.track
        edge = state["projection"][self.a]["center"]
        return (
            not self.surveyed
            and phase in ("entry", "centered")
            and b.step < 620
            and (
                t.mode != "observed"
                or not edge
                or edge["edgePX"] < 14
                or len(t.sources) < 2
                and (
                    t.normal_step is None
                    or t.sigma > 3
                    or not state["projection"][self.a]["tip"]
                    or state["projection"][self.a]["tip"]["edgePX"] < 10
                )
            )
        )

    def read(self, phase):
        b = self.b
        t = self.track
        state = self.scan(phase) if t.last != b.step else b.spatial
        if self.needs_survey(phase, state):
            self.surveyed = True
            self.inspect()
            state = b.spatial
        if phase == "at-tip" and t.mode != "observed" and not self.rechecked and b.step < 620:
            self.rechecked = True
            self.inspect()
            state = b.spatial
        # A short prediction can position the next observation, never authorize insertion.
        if (
            self.grasp_pose is not None
            and self.grasp_pose.active
            and phase in ("approach-tip", "at-tip")
        ):
            check(
                state["step"] == b.step
                and state["directAgeSteps"] == 0
                and state["graspPose"]["used"]
                and t.sigma <= 4,
                "fresh grasp pose unavailable near tip",
            )
        if t.mode == "lost" or (t.mode != "observed" and phase == "at-tip"):
            if phase in ("entry", "centered", "reobserve"):
                raise AttemptFailed("no reliable aperture before feed", "unseen")
            raise AttemptFailed("observation lost near tip", "unseen")
        self.log(
            phase,
            mode=t.mode,
            views=t.sources,
            sigmaMM=t.sigma,
            centerTCP=t.x[:3].copy(),
            openingMM=float(t.x[6]),
            crossMM=state["lateral_mm"],
            travelMM=-state["outside_mm"],
        )
        return Reading(
            b.step, t.x[:3].copy(), -state["outside_mm"], state["lateral_mm"], b.gap[self.a]
        )

    def pivot(self, ref, plan, verify, move, limit_deg=8):
        """At the outer staging pose only. Rotate about the tracked feature."""
        b = self.b
        t = self.track
        z = b.spatial
        if (
            not limit_deg
            or (self.confirm_plane and not z["planeEvidence"].get("confirmed"))
            or b.step >= 660
            or t.mode != "observed"
            or z["normalAgeSteps"] is None
            or z["normalAgeSteps"] > 12
            or z["outside_mm"] < 20
            or t.sigma > 4
            or z["axisAngleDeg"] < 4
        ):
            self.log(
                "pivot-skipped",
                mode=t.mode,
                normalAge=z["normalAgeSteps"],
                standOff=z["outside_mm"],
                sigma=t.sigma,
                angle=z["axisAngleDeg"],
            )
            return ref
        H = hand(b, self.a)
        k = t.hook
        goal = align(H, t.x[:3], t.x[3:6], k["tip"], k["axis"], 29)
        delta = Rotation.from_matrix(goal.R @ H.R.T).as_rotvec()
        d = np.linalg.norm(delta)
        candidates = []
        for limit in sorted({limit_deg, min(limit_deg, 5), min(limit_deg, 3)}, reverse=True):
            applied = min(d, np.deg2rad(limit))
            R = Rotation.from_rotvec(delta * (applied / d)).as_matrix() @ H.R
            P = b.tcp[self.a].copy()
            P[:3, :3] = R
            P[:3, 3] = world(H.world(t.x[:3]) - R @ t.x[:3])
            try:
                rest = plan(P, k, t.x[:3])
                verify([("pivot", P)] + rest)
            except (RuntimeError, planner.PlanningError):
                continue
            candidates.append((angle(R @ t.x[3:6], k["axis"]), P, applied))
        if not candidates:
            self.log("pivot-blocked")
            return ref
        angle_after, P, applied = min(candidates, key=lambda x: x[0])
        self.log(
            "pivot-plan", correctionDeg=float(np.degrees(applied)), predictedAngleDeg=angle_after
        )
        before = t.x[:3].copy()
        gap = b.gap[self.a]
        move("pivot", P)
        q = self.read("centered")
        self.log(
            "pivot-result",
            beforeDeg=z["axisAngleDeg"],
            estimateDeg=b.spatial["axisAngleDeg"],
            centerShiftMM=float(np.linalg.norm(q.eye - before)),
            normalAge=b.spatial["normalAgeSteps"],
        )
        if self.confirm_plane:
            check(
                self.track.mode == "observed"
                and abs(gap - q.gap) < 1.5
                and np.linalg.norm(q.eye - before) < 7
                and q.travel < -14,
                "grip or center uncertain after pivot",
            )
        return b.tcp[self.a].copy()
