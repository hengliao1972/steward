"""Read-only point / unoriented plane to pin-axis geometry. One shared frame, mm."""

from dataclasses import dataclass

import numpy as np


def vec(x):
    x = np.asarray(x, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("invalid vector")
    return x


def unit(x):
    x = vec(x)
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("missing direction")
    return x / np.linalg.norm(x)


@dataclass(frozen=True)
class Hand:
    xyz: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        r = np.asarray(self.R, float)
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("not a rotation")
        object.__setattr__(self, "R", r)
        object.__setattr__(self, "xyz", vec(self.xyz))

    def world(self, local):
        return self.xyz + self.R @ vec(local)


def relation(center, tip, axis):
    """axis points from the shaft root to its tip. Positive outside the tip."""
    u = unit(axis)
    d = vec(center) - vec(tip)
    outside = float(d @ u)
    correction = outside * u - d
    return dict(
        outside_mm=outside,
        lateral_mm=float(np.linalg.norm(correction)),
        shift_to_axis_mm=correction.tolist(),
    )


def align(hand, local, local_normal, tip, axis, standoff_mm):
    """Minimal rotation to parallel axes, then place aperture at a stand-off.
    Returns a geometric candidate only. Never performs IK, insertion or release.
    """
    if not np.isfinite(standoff_mm) or standoff_mm <= 0:
        raise ValueError("positive stand-off required")
    u = unit(axis)
    n = hand.R @ unit(local_normal)
    if n @ u < 0:
        n = -n
    v = np.cross(n, u)
    x, y, z = v
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    D = np.eye(3) + K + K @ K / (1 + n @ u)
    R = D @ hand.R
    goal = vec(tip) + standoff_mm * u
    return Hand(goal - R @ vec(local), R)


@dataclass(frozen=True)
class Reading:
    key: tuple  # episode, arm, grasp ID, feature ID
    step: int
    local_mm: tuple
    width_mm: float


def compare(ref, obs, hand, tip, axis, *, max_shift_mm, max_width_change):
    """One-step diagnostic. Differences are not evidence of slip by themselves."""
    if ref.key != obs.key or obs.step <= ref.step:
        raise ValueError("different feature or stale sample")
    if not all(
        np.isfinite(x) and x > 0
        for x in (ref.width_mm, obs.width_mm, max_shift_mm, max_width_change)
    ):
        raise ValueError("invalid width or threshold")
    pred = hand.world(ref.local_mm)
    measured = hand.world(obs.local_mm)
    shift = float(np.linalg.norm(measured - pred))
    change = abs(obs.width_mm / ref.width_mm - 1)
    conflict = shift > max_shift_mm or change > max_width_change
    return dict(
        step=obs.step,
        from_step=ref.step,
        innovation_mm=shift,
        width_change_fraction=change,
        predicted=relation(pred, tip, axis),
        observed=relation(measured, tip, axis),
        advice="reobserve" if conflict else "consistent",
    )


def pin_plane(center, normal, tip, axis, radius_mm, opening_mm, sigma_mm):
    """Intersect an infinite axis with the opening plane. Conservative circular opening model."""
    if (
        not np.isfinite([radius_mm, opening_mm, sigma_mm]).all()
        or min(radius_mm, opening_mm) <= 0
        or sigma_mm < 0
    ):
        raise ValueError("invalid dimensions")
    c, n, t, u = vec(center), unit(normal), vec(tip), unit(axis)
    cosine = abs(n @ u)
    if cosine <= 0.15:
        return dict(
            intersectionMM=None, planeOffsetMM=None, approxMarginMM=None, marginMinus2SigmaMM=None
        )
    point = t + u * ((c - t) @ n / (u @ n))
    offset = float(np.linalg.norm(point - c))
    margin = float(opening_mm / 2 - radius_mm / cosine - offset)
    return dict(
        intersectionMM=point.tolist(),
        planeOffsetMM=offset,
        approxMarginMM=margin,
        marginMinus2SigmaMM=float(margin - 2 * sigma_mm / cosine),
    )


def residual(kind, subject, reference, direction=None, *, bounds=None, radius=0.0):
    """Primitive residuals. Translation to satisfy a constraint in mm, acute angular error in degrees."""
    if kind in ("parallel", "perpendicular"):
        degrees = float(np.degrees(np.arccos(np.clip(abs(unit(subject) @ unit(reference)), 0, 1))))
        return degrees if kind == "parallel" else 90 - degrees
    d = vec(reference) - vec(subject)
    if kind == "point":
        return d
    if kind in ("axis", "plane"):
        n = unit(direction)
        return n * (d @ n) if kind == "plane" else d - n * (d @ n)
    if kind == "inside":
        extent = vec(bounds) - radius
        if not np.isfinite(radius) or radius < 0 or min(extent) < 0:
            raise ValueError("no space for object")
        return d - np.clip(d, -extent, extent)
    if kind == "clearance":
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("invalid clearance")
        if np.linalg.norm(d) >= radius:
            return np.zeros(3)
        return -unit(d) * (radius - np.linalg.norm(d))
    raise ValueError("unknown constraint")


def widest_point(free, pitch_mm, radius_mm):
    """Candidate in a rectified binary aperture mask. Empty/unknown pixels must be false."""
    from scipy.ndimage import distance_transform_edt

    free = np.asarray(free, bool)
    if (
        free.ndim != 2
        or not free.any()
        or not np.isfinite([pitch_mm, radius_mm]).all()
        or pitch_mm <= 0
        or radius_mm < 0
    ):
        raise ValueError("invalid aperture")
    dist = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]
    ij = np.argwhere(dist == dist.max())
    i, j = ij[np.argmin(np.linalg.norm(ij - np.argwhere(free).mean(axis=0), axis=1))]
    margin = (dist[i, j] - np.sqrt(0.5)) * pitch_mm - radius_mm
    return dict(pixel=[int(j), int(i)], clearanceMM=float(margin))
