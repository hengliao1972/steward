"""Bounded two-frame RGB-D registration for one held X5 mug, in millimetres."""

from dataclasses import dataclass

import numpy as np

from .relations import relation
from .spatial_state import hand


@dataclass(frozen=True)
class Surface:
    """A registration candidate only. Even a good rim can have sparse handle edges."""

    step: int
    rim: np.ndarray
    basis: np.ndarray
    center: np.ndarray
    width: float
    fit: float
    arc: int
    edges: tuple[int, int]
    points: np.ndarray
    observer: np.ndarray


@dataclass(frozen=True)
class Frame:
    surface: Surface
    held: np.ndarray
    witness: np.ndarray
    gap: float
    capture: int | None
    outside: float
    lateral: float
    phase: str
    view: str

    @classmethod
    def read(cls, b, a, other, phase, k, surface):
        rel = relation(hand(b, a).world(surface.center), k["tip"], k["axis"])
        return cls(
            surface,
            b.tcp[a].copy(),
            b.tcp[other][:3, 3].copy(),
            b.gap[a],
            getattr(b, "capture", None),
            rel["outside_mm"],
            rel["lateral_mm"],
            phase,
            other,
        )


def register(old, current, *, tracking):
    """Map the old points to the current rim and handle axes, checking relative slip."""
    a, b = old.surface, current.surface
    moving = current.phase in ("centered", "after-pivot")
    if moving:
        if not tracking or old.phase not in ("observer", "centered", "after-pivot"):
            return None
    elif old.phase != "observer" or current.phase != "observer" or min(a.edges) >= 24:
        return None
    if (
        not 0 < b.step - a.step <= 14
        or current.view != old.view
        or np.array_equal(a.points, b.points)
        or (
            old.capture is not None
            and current.capture is not None
            and current.capture <= old.capture
        )
        or min(old.outside, current.outside) < 20
        or max(old.lateral, current.lateral) > 35
        or abs(current.gap - old.gap) > 0.75
        or not (1.5 < current.gap < 32 and 1.5 < old.gap < 32)
    ):
        return None

    def relative(f):
        return f.held[:3, :3].T @ (f.witness - f.held[:3, 3])

    baseline = 1000 * np.linalg.norm(relative(current) - relative(old))
    travel = 1000 * np.linalg.norm(old.held[:3, 3] - current.held[:3, 3])
    turn = np.linalg.norm(old.held[:3, :3] - current.held[:3, :3])
    rotation = b.basis @ a.basis.T
    slip = np.linalg.norm(b.rim - a.rim)
    degrees = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    if not (
        6 <= baseline <= 65
        and travel <= (32 if moving else 1)
        and turn <= (0.22 if moving else 0.015)
        and slip <= (4 if moving else 2)
        and degrees <= (6 if moving else 4)
        and abs(a.width - b.width) <= 3
        and np.linalg.norm(a.center - b.center) <= 6
    ):
        return None
    # Rim-relative coordinates already remove translation. The handle direction
    # resolves the roll which a circular rim alone cannot observe.
    p = np.vstack([b.points, a.points @ rotation.T])
    camera = np.r_[b.observer, a.observer]
    _, ix = np.unique(np.round(p / 0.65), axis=0, return_index=True)
    fresh = ix < len(b.points)
    if min(fresh.sum(), (~fresh).sum()) < 24:
        return None
    return (
        p[ix],
        camera[ix],
        dict(
            steps=[a.step, b.step],
            edges=[a.edges, b.edges],
            moving=moving,
            baselineMM=float(baseline),
            heldMM=float(travel),
            shiftMM=float(slip),
            rotationDeg=float(degrees),
            freshVoxels=int(fresh.sum()),
            historicalVoxels=int((~fresh).sum()),
        ),
    )
