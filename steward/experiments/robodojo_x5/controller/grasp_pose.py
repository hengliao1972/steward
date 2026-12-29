"""Measure a held mug in the moving wrist's TCP frame. Distances in mm."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .features3d import Sample, remove_shaft
from .fusion import Frame, Surface, register
from .relations import relation, unit
from .spatial_state import hand
from .vision import handle_cloud


def lip_points(xyz, nominal, radius):
    # The inner and outer walls meet at a minimum along the jaw approach axis.
    # Reject the jaws and discontinuities before selecting a connected arc.
    x = xyz[:, :, 0]
    closest = ndimage.minimum_filter1d(np.where(np.isfinite(x), x, np.inf), size=13, axis=0)
    mask = (
        (x == closest)
        & (x > -53)
        & (x < 25)
        & (np.abs(xyz[:, :, 1]) > 5)
        & (np.abs(xyz[:, :, 1] - nominal[1]) < radius + 12)
        & (xyz[:, :, 2] > -6)
        & (xyz[:, :, 2] < radius + 8)
    )
    mask[:7] = mask[-7:] = False
    v, u = np.where(mask)
    keep = (
        (x[v - 4, u] - x[v, u] > 0.025)
        & (x[v + 4, u] - x[v, u] > 0.025)
        & (np.linalg.norm(xyz[v - 2, u] - xyz[v + 2, u], axis=1) < 6)
    )
    p = xyz[v[keep], u[keep]]
    if len(p) < 80:
        return None
    if len(p) > 4000:
        return None
    tree = cKDTree(p)
    _, groups = connected_components(tree.sparse_distance_matrix(tree, 1.7), directed=False)
    return p[groups == np.argmax(np.bincount(groups))]


def fit_lip(p, nominal, radius):
    """Fit a tilted circle. Small arcs cannot constrain a plane or a center."""
    if p is None or len(p) < 80 or not np.isfinite(p).all():
        return None
    spans = np.linalg.svd(p - p.mean(0), compute_uv=False) / np.sqrt(len(p))
    if spans[0] < 6 or spans[1] < 0.75 or spans[2] > 0.35:
        return None

    def axis(t):
        return unit([1.0, t[3], t[4]])

    def error(t):
        v = p - t[:3]
        return np.r_[
            v @ axis(t),
            np.linalg.norm(v, axis=1) - t[5],
            (t[5] - radius) * 6,
            (t[1] - nominal[1]) * 0.5,
            t[2] * 0.3,
        ]

    solution = least_squares(
        error,
        [np.median(p[:, 0]), nominal[1], 0.0, 0.0, 0.0, radius],
        loss="soft_l1",
        f_scale=0.4,
        max_nfev=40,
    )
    t = solution.x
    center = t[:3]
    n = axis(t)
    v = p - center
    residual = np.hypot(v @ n, np.linalg.norm(v, axis=1) - t[5])
    fit = float(np.percentile(residual, 90))
    if not (
        solution.success
        and fit < (0.15 if spans[1] < 0.9 else 0.65)
        and n[0] > 0.8
        and abs(t[5] - radius) < 3
        and abs(center[1] - nominal[1]) < 6
        and abs(center[2]) < 8
        and -48 < center[0] < 3
    ):
        return None
    return center, n, fit


@dataclass(frozen=True)
class Pose:
    step: int
    rim: np.ndarray
    basis: np.ndarray
    aperture: np.ndarray
    width: float
    fit: float
    arc: int
    edges: tuple[int, int]
    supplement: str | None = None

    def change(self, previous):
        R = self.basis @ previous.basis.T
        deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        return float(np.linalg.norm(self.rim - previous.rim)), deg


def measure(b, arm, m, k, nominal, radial, supplement=None, *, surfaces=None):
    H = hand(b, arm)
    p = lip_points((b.cloud(arm) - H.xyz) @ H.R, nominal, m["radius"])
    result = fit_lip(p, nominal, m["radius"])
    if result is None:
        return None
    rim, n, fit = result

    def points(view):
        raw = handle_cloud(b, arm, m, view=view)
        return (remove_shaft(H.xyz + raw @ H.R.T, k) - H.xyz) @ H.R - rim

    local = points(arm)

    def fit_handle(raw, source, labels=None):
        return aperture(
            b.step, m, radial, rim, n, fit, len(p), raw, source, labels, surfaces=surfaces
        )

    pose = fit_handle(local, None)
    if pose is not None or not supplement:
        return pose
    other = points(supplement)
    if supplement == "front":
        # Only establish the lift reference. Never steer from the front camera alone.
        return fit_handle(other, supplement)
    # Keep both cameras in the same instantaneous TCP frame. Equalize sampling
    # density before measuring the aperture. The union counts as one observation.
    if min(len(other), len(local)) < 24:
        return None
    v = np.vstack([local, other])
    _, indices = np.unique(np.round(v / 0.65), axis=0, return_index=True)
    return fit_handle(v[indices], supplement, indices >= len(local))


def aperture(step, m, radial, rim, n, fit, arc, v, source, labels, *, surfaces=None):
    """Require a supported outer bend and two edges separated by open space."""
    height = v @ n
    side = v - height[:, None] * n
    rho = np.linalg.norm(side, axis=1)
    r = m["radius"]
    mask = (
        (side @ radial >= r * 0.75)
        & (rho > r + 6)
        & (rho < np.linalg.norm(m["eye"][:2]) * 1.5)
        & (height > 0)
        & (height < m["center"][2])
    )
    if mask.sum() < 100:
        return None
    both = surfaces is not None and labels is not None
    if labels is not None:
        # Both wrists must actually contribute handle points, not just background.
        labels = labels[mask]
        if min(labels.sum(), (~labels).sum()) < 24:
            return None
    side = side[mask]
    height = height[mask]
    med = np.median(side, axis=0)
    med -= n * (med @ n)
    if np.linalg.norm(med) < r:
        return None
    d = unit(med)
    tangent = np.cross(d, n)
    reach = side @ d
    low, high = np.percentile(height, [1, 99])
    mid = (low + high) * 0.5
    bend = reach[abs(height - mid) < 12]
    if len(bend) < 40 or not (
        0.5 * m["center"][2] < high - low < m["center"][2] and d @ radial > 0.7
    ):
        return None
    inside = float(np.percentile(bend, 5))
    width = inside - r - 1
    if not 13 < width < 38:
        return None
    distance = (r + 1 + inside) * 0.5
    transverse = side @ tangent
    left, right = np.percentile(transverse, [5, 95])
    if not 3 < right - left < 19:
        return None
    # A colored patch or a single rail cannot establish the hole.
    rails = (reach >= r + 6) & (reach <= distance + 5)
    if labels is not None and min((labels & rails).sum(), (~labels & rails).sum()) < 12:
        return None
    band = height[rails]
    top, bottom = band[band < mid], band[band > mid]
    counts = len(top), len(bottom)
    if min(counts) < 12 or np.percentile(top, 98) > mid - 8 or np.percentile(bottom, 2) < mid + 8:
        return None
    eye = rim + n * mid + d * distance + tangent * ((left + right) / 2)
    basis = np.column_stack((n, d, -tangent))
    if both:
        surfaces.append(Surface(step, rim, basis, eye, width, fit, arc, counts, v[mask], labels))
    # A sparse surface can participate in registration but cannot produce a pose.
    if min(counts) < 24:
        return None
    return Pose(step, rim, basis, eye, width, fit, arc, counts, source)


@dataclass(frozen=True)
class Survey:
    """A possible reference while the holding arm is stationary outside the pin."""

    pose: Pose
    holding: np.ndarray
    witness: np.ndarray
    gap: float

    def confirms(self, previous):
        if previous is None or self.pose.supplement != previous.pose.supplement:
            return False
        shift, turn = self.pose.change(previous.pose)
        return (
            0 < self.pose.step - previous.pose.step <= 14
            and np.linalg.norm(self.witness - previous.witness) >= 0.006
            and np.linalg.norm(self.holding[:3, 3] - previous.holding[:3, 3]) <= 0.001
            and np.linalg.norm(self.holding[:3, :3] - previous.holding[:3, :3]) <= 0.015
            and abs(self.gap - previous.gap) <= 1
            and shift <= 4
            and turn <= 6
            and np.linalg.norm(self.pose.aperture - previous.pose.aperture) <= 4
            and abs(self.pose.width - previous.pose.width) <= 4
        )


class GraspPose:
    """Follow only the bound mug. A predicted pose is never a camera measurement."""

    def __init__(self, b, arm, m, prior, h):
        self.key = (b.episode, arm, *b.binding)
        self.nominal = prior - h * np.linalg.norm(m["eye"][:2]) + np.array([m["eye"][2], 0.0, 0.0])
        self.radial = h.copy()
        self.first = self.last = self.survey = None
        self.reference = None
        self.active = False
        self.record = {}
        self.fuse = getattr(b, "fuse_grasp", False)
        self.pending = None

    def measurement(self, b, arm, m, t, phase, supplement):
        old, self.pending = self.pending, None
        surfaces = []
        eligible = (
            self.fuse
            and supplement in ("left", "right")
            and supplement != arm
            and (phase == "observer" or self.active and phase in ("centered", "after-pivot"))
        )
        pose = measure(
            b,
            arm,
            m,
            t.hook,
            self.nominal,
            self.radial,
            supplement,
            surfaces=surfaces if eligible else None,
        )
        if not surfaces:
            return pose
        s = surfaces[0]
        frame = Frame.read(b, arm, supplement, phase, t.hook, s)
        self.record["currentEdges"] = s.edges
        # The current survey can activate tracking later in update(). Keep
        # its surface for the first motion. register() excludes a complete
        # measurement from subsequent stationary confirmations.
        self.pending = frame
        if pose is not None or old is None:
            return pose
        pair = register(old, frame, tracking=self.active)
        if pair is None:
            return None
        points, labels, info = pair
        pose = aperture(
            b.step, m, self.radial, s.rim, s.basis[:, 0], s.fit, s.arc, points, supplement, labels
        )
        if (
            pose is None
            or np.linalg.norm(pose.aperture - s.center) > 3
            or abs(pose.width - s.width) > 3
        ):
            return None
        self.pending = None
        self.record["fusion"] = info
        return pose

    def update(self, b, arm, m, t, phase, supplement=None):
        if self.key != (b.episode, arm, *b.binding) or b.done or t.last != b.step:
            raise RuntimeError("unbound grasp pose")
        old = self.last
        previous, self.survey = self.survey, None
        self.record = dict(step=b.step, active=self.active)
        pose = self.measurement(b, arm, m, t, phase, supplement)
        self.last = pose
        self.record["measured"] = pose is not None
        if pose is None:
            # The first sparse frame in a new, disjoint pair is not a new vote.
            if (
                self.pending
                and phase == "observer"
                and previous
                and 0 < b.step - previous.pose.step < 14
            ):
                self.survey = previous
            return None
        if phase == "grasp":
            self.first = pose
            self.reference = "lift"
        self.record.update(
            views=[arm, pose.supplement] if pose.supplement else [arm],
            rimTCP=pose.rim,
            basisTCP=pose.basis,
            eyeTCP=pose.aperture,
            widthMM=pose.width,
            residual90MM=pose.fit,
            arcPoints=pose.arc,
            edgeCounts=pose.edges,
        )
        if self.first is None:
            # A missing lift frame cannot justify any inferred slip. Establish a
            # new local origin only with two recent, distinct exterior surveys.
            if (
                phase != "observer"
                or pose.supplement not in ("left", "right")
                or t.seen is not None
            ):
                return None
            offset = relation(hand(b, arm).world(pose.aperture), t.hook["tip"], t.hook["axis"])
            if offset["outside_mm"] < 18 or offset["lateral_mm"] > 35:
                return None
            self.survey = Survey(
                pose, b.tcp[arm].copy(), b.tcp[pose.supplement][:3, 3].copy(), b.gap[arm]
            )
            if not self.survey.confirms(previous):
                return None
            self.first = previous.pose
            self.reference = "survey"
            self.record["baselineMM"] = float(
                1000 * np.linalg.norm(self.survey.witness - previous.witness)
            )
        shift, turn = pose.change(self.first)
        self.record.update(
            reference=self.reference, referenceStep=self.first.step, shiftMM=shift, rotationDeg=turn
        )
        if not self.active and phase in (
            "entry",
            "alignment-feedback",
            "centered",
            "observer",
            "observer-return",
        ):
            reacquired = phase == "observer" and pose.supplement and t.seen is None
            self.active = bool(shift >= 8 or turn >= 8 or reacquired)
        self.record.update(active=self.active)
        if not self.active:
            return None
        if old is not None and t.seen == old.step and old.step < b.step and b.step - old.step <= 14:
            travel, rotation = pose.change(old)
            if travel > 12 or rotation > 14:
                raise RuntimeError("unresolved jump in held mug pose")
            R = pose.basis @ old.basis.T
            # Transport both the opening and its uncertainty before fusing this frame.
            t.x[:3] = pose.rim + R @ (t.x[:3] - old.rim)
            t.x[3:6] = R @ t.x[3:6]
            J = np.eye(7)
            J[:3, :3] = J[3:6, 3:6] = R
            t.P = J @ t.P @ J.T
            t.P[:3, :3] += np.eye(3) * min(4, 0.2 * travel + 0.1 * rotation)
            self.record.update(fromStep=old.step, deltaMM=travel, deltaDeg=rotation)
        return Sample(
            pose.supplement or arm, "rim-handle", pose.aperture, pose.width, 2.4, pose.basis[:, 2]
        )
