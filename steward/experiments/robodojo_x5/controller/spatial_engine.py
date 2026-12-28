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
        self.other = "right" if a == "left" else "left"
        self.track = Track(
            Identity(b.episode, a, *b.binding), prior, np.cross(h, [1.0, 0.0, 0.0]), k
        )
        self.surveyed = False
        self.rechecked = False
        self.patches = {}
        self.parked = None

    def scan(self, phase, views=None):
        b = self.b
        t = self.track
        t.begin(b)
        if t.seen is None:
            self.patches.clear()
        begin = time.monotonic()
        views = views or (self.a, "front", self.other)
        candidates = []
        rods = []
        for view in views:
            candidates.extend(observe(b, self.a, self.m, t.hook, self.prior, self.h, view))
            fit = shaft_observation(b, view, t.hook)
            if fit is not None:
                rods.append((view, fit))
        t.refine_rod(rods)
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
        selected = t.update(candidates)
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
            processingMS=(time.monotonic() - begin) * 1000,
        )
        write_state(b, state)
        return state

    def inspect(self):
        b = self.b
        a = self.a
        t = self.track
        normal = hand(b, a).R @ t.x[3:6]
        if self.parked:
            return

        def collect(arm):
            s = self.scan("observer")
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
        )
        if b.step != t.last:
            self.scan("observer-return")

    def return_observer(self):
        if self.parked:
            finish, self.parked = self.parked, None
            finish()

    def read(self, phase):
        b = self.b
        t = self.track
        state = self.scan(phase) if t.last != b.step else b.spatial
        edge = state["projection"][self.a]["center"]
        if (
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
        ):
            self.surveyed = True
            self.inspect()
            state = b.spatial
        if phase == "at-tip" and t.mode != "observed" and not self.rechecked and b.step < 620:
            self.rechecked = True
            self.inspect()
            state = b.spatial
        # A short prediction can position the next observation, never authorize insertion.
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
