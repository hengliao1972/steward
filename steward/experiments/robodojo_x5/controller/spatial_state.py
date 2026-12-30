"""One grasp per track. Error state in the moving tool frame, time in control ticks."""

from dataclasses import dataclass

import numpy as np

from .device import check, mm
from .features3d import project
from .relations import Hand, pin_plane, relation, unit


def hand(b, arm):
    t = b.tcp[arm]
    return Hand(mm(t[:3, 3]), t[:3, :3])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(unit(a) @ unit(b)), 0, 1))))


@dataclass(frozen=True)
class Identity:
    episode: str
    arm: str
    object_id: str
    grasp_id: str
    support_id: str


class Track:
    """Local center, unoriented unit normal and width. Width is a cue, not proof of support."""

    def __init__(self, key, prior, normal, hook):
        self.key = key
        self.x = np.r_[prior, unit(normal), 30.0]
        self.P = np.diag([18**2, 10**2, 10**2, 0.15**2, 0.15**2, 0.15**2, 15**2])
        self.last = self.seen = self.normal_step = self.rod_step = None
        self.mode = "lost"
        self.misses = 0
        self.gap = None
        self.tcp = None
        self.shape = None
        self.direct = None
        self.hook = dict(hook)
        self.anchor = dict(hook)
        self.sources = []
        self.reject = []
        self.rod_sources = []
        self.arm = key.arm

    def begin(self, b):
        check(
            b.episode == self.key.episode and (self.last is None or b.step > self.last),
            "stale frame or changed episode",
        )
        gap = b.gap[self.arm]
        if not (1.5 < gap < 32):
            self.mode = "lost"
            raise RuntimeError("contact invalid")
        if self.last is not None:
            dt = b.step - self.last
            shift = abs(gap - self.gap)
            self.P += np.diag([(dt * 0.09 + shift**2 * 2)] * 3 + [dt * 0.00006] * 3 + [dt * 0.035])
            if shift >= 3:
                self.shape = None
                self.mode = "lost"
                self.seen = self.normal_step = None
                self.P += np.diag([100] * 3 + [0.05] * 3 + [36])
            # Long transport can change the grip. Reacquire instead of locking to an old rim.
            elif dt > 16 and (
                dt > 45
                or np.linalg.norm(self.tcp[:3, 3] - b.tcp[self.arm][:3, 3]) > 0.003
                or np.linalg.norm(self.tcp[:3, :3] - b.tcp[self.arm][:3, :3]) > 0.04
            ):
                self.seen = self.normal_step = None
                self.P += np.diag([64] * 3 + [0.04] * 3 + [16])
        if self.seen is None:
            self.direct = None
        self.tcp = b.tcp[self.arm].copy()
        self.last = b.step
        self.gap = gap
        self.sources = []
        self.reject = []
        self.rod_sources = []

    def refine_rod(self, items):
        if not items:
            return
        # Cylinder fitting constrains lateral offset and tilt. It cannot observe axial tip slip.
        tip = np.median([r["tip"] for _, r in items], axis=0)
        axis = unit(np.mean([unit(r["axis"]) for _, r in items], axis=0))
        if np.linalg.norm(tip - self.anchor["tip"]) > 4 or angle(axis, self.anchor["axis"]) > 4:
            return
        u = unit(self.anchor["axis"])
        delta = tip - self.anchor["tip"]
        tip = self.anchor["tip"] + delta - u * (delta @ u)
        t = 0.75 * self.hook["tip"] + 0.25 * tip
        v = unit(0.75 * unit(self.hook["axis"]) + 0.25 * axis)
        if np.linalg.norm(v[:2]) < 1e-6:
            return
        self.hook.update(tip=t, axis=v / np.linalg.norm(v[:2]))
        self.rod_step = self.last
        self.rod_sources = [v for v, _ in items]

    def _apply(self, idx, z, sigma):
        H = np.eye(7)[idx]
        R = np.eye(len(idx)) * sigma**2
        gain = np.linalg.solve(H @ self.P @ H.T + R, H @ self.P).T
        self.x += gain @ (z - H @ self.x)
        update_matrix = np.eye(7) - gain @ H
        self.P = update_matrix @ self.P @ update_matrix.T + gain @ R @ gain.T

    def update(self, observations, *, exterior_reacquisition=False):
        # Rank simultaneous hypotheses before updating. One vote per camera.
        observations = [
            s
            for s in observations
            if s.center.shape == (3,)
            and np.isfinite([*s.center, s.width, s.sigma]).all()
            and 0 < s.sigma < 20
            and 0 < s.width < 80
        ]

        def support(s):
            return {
                p.view
                for p in observations
                if np.linalg.norm(p.center - s.center) < 7
                and abs(s.width - p.width) <= max(6, 0.28 * s.width)
                and p.method != "rim-icp"
            }

        if exterior_reacquisition:
            check(
                len(observations) == 2
                and all(
                    s.method == "slices" and support(s) == {"left", "right"} for s in observations
                ),
                "exterior reacquisition requires both wrists",
            )
            self.seen = self.direct = self.normal_step = self.shape = None
        if self.seen is not None and self.mode == "lost":
            # A consistent, limited change seen by two cameras can break a stale association.
            if any(
                len(support(s)) >= 2
                and np.linalg.norm(s.center - self.x[:3]) < 16
                and abs(s.width - self.x[6]) < 6
                for s in observations
            ):
                observations = [
                    s
                    for s in observations
                    if len(support(s)) >= 2
                    and np.linalg.norm(s.center - self.x[:3]) < 16
                    and abs(s.width - self.x[6]) < 6
                ]
                self.seen = self.normal_step = None

        def quality(s):
            cost = s.sigma + (
                0 if self.seen is None else 0.35 * np.linalg.norm(s.center - self.x[:3])
            )
            if (
                self.shape is not None
                and s.method in ("geometry", "wrist", "slices")
                and self.shape[0] != "contour"
            ):
                cost += min(2, abs(self.shape[1] - s.width) * 0.1)
            return cost - 1.6 * (len(support(s)) - 1)

        chosen = []
        for s in sorted(observations, key=quality):
            if s.view in self.sources:
                continue
            delta = s.center - self.x[:3]
            if self.seen is not None:
                cov = self.P[:3, :3] + np.eye(3) * s.sigma**2
                if (
                    delta @ np.linalg.solve(cov, delta) > 16
                    or np.linalg.norm(delta) > 9
                    or abs(s.width - self.x[6]) > max(6, 0.28 * self.x[6])
                ):
                    self.reject.append([s.view, s.method, "innovation"])
                    continue
            if chosen and (
                np.linalg.norm(s.center - chosen[0].center) > 7
                or abs(s.width - chosen[0].width) > max(6, 0.28 * chosen[0].width)
            ):
                self.reject.append([s.view, s.method, "view conflict"])
                continue
            if (
                not chosen
                and self.seen is None
                and s.method == "slices"
                and s.sigma >= 5
                and not exterior_reacquisition
            ):
                self.reject.append([s.view, s.method, "weak single slice"])
                continue
            chosen.append(s)
            self.sources.append(s.view)
        if chosen:
            for s in chosen:
                if self.seen is None:
                    self.x[:3] = s.center
                    self.x[6] = s.width
                    self.P[:3, :3] = np.eye(3) * s.sigma**2
                    self.P[6, 6] = 9.0
                else:
                    self._apply([0, 1, 2], s.center, s.sigma)
                    if s.method != "rim-icp":
                        self._apply([6], [s.width], 3.0)
                if s.normal is not None and angle(s.normal, self.x[3:6]) <= 20:
                    n = s.normal if self.x[3:6] @ s.normal >= 0 else -s.normal
                    self._apply([3, 4, 5], n, 0.10)
                    self.x[3:6] = unit(self.x[3:6])
                    J = np.eye(7)
                    J[3:6, 3:6] -= np.outer(self.x[3:6], self.x[3:6])
                    self.P = J @ self.P @ J.T
                    self.normal_step = self.last
                self.seen = self.last
            direct = next((s for s in chosen if s.method != "rim-icp"), None)
            if direct:
                self.shape = (direct.method, direct.width)
                self.direct = self.last
            self.mode = "observed"
            self.misses = 0
        else:
            self.misses += 1
            self.mode = (
                "predicted"
                if (
                    self.seen is not None
                    and self.last - self.seen <= 14
                    and self.misses <= 1
                    and self.sigma <= 4
                    and self.gap is not None
                )
                else "lost"
            )
        return chosen

    @property
    def sigma(self):
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P[:3, :3]))))

    def state(self, b):
        check(self.last == b.step and self.key.episode == b.episode, "state and snapshot mismatch")
        h = hand(b, self.arm)
        c = h.world(self.x[:3])
        n = h.R @ self.x[3:6]
        k = self.hook
        u = unit(k["axis"])
        d = relation(c, k["tip"], u)
        normal_age = None if self.normal_step is None else b.step - self.normal_step
        d.update(pin_plane(c, n, k["tip"], u, k["radius"], self.x[6], self.sigma))
        return dict(
            identity=vars(self.key),
            step=b.step,
            mode=self.mode,
            sourceViews=self.sources,
            lastObserved=self.seen,
            ageSteps=None if self.seen is None else self.last - self.seen,
            directAgeSteps=None if self.direct is None else b.step - self.direct,
            sigmaMM=self.sigma,
            normalAgeSteps=normal_age,
            openingMM=float(self.x[6]),
            centerTCP=self.x[:3].copy(),
            centerMM=c,
            normal=n,
            normalSource="grasp prior" if normal_age is None else "depth plane",
            hookTipMM=k["tip"],
            axis=u,
            shaftViews=self.rod_sources,
            shaftLastFit=self.rod_step,
            axisAngleDeg=angle(n, u),
            projection={
                v: dict(center=project(b, v, c), tip=project(b, v, k["tip"])) for v in b.cam
            },
            rejected=self.reject,
            **d,
        )
