"""Conservative X5 wrist/rod screening in TCP coordinates (mm)."""

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from .device import mm


def shaft_samples(hooks):
    rods = []
    for k in hooks:
        rods.append(k["tip"] - np.linspace(0, k["length"], 27)[:, None] * k["axis"])
    roots = np.array([r[-1] for r in rods])
    t = np.median(roots[:, :2], axis=0)
    pole = np.array([[*t, z] for z in np.arange(12, roots[:, 2].max() + 41, 4)])
    return np.concatenate(rods + [pole]), np.repeat([6.0, 13.0], [len(rods) * 27, len(pole)])


class ObservedRack(NamedTuple):
    """Calibrated X5 housing plus the initial unoccupied rack observation."""

    points: np.ndarray
    radii: np.ndarray


def observed_rack(hooks, rack):
    """Keep unsupported surfaces for avoidance without inventing target hooks."""
    samples, radii = shaft_samples(hooks)
    p = np.asarray(rack, float)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 75)]
    # Only remove surfaces already represented by a fitted shaft or post.
    dist, nearest = cKDTree(samples).query(p)
    p = p[dist > radii[nearest]]
    # A thin rod can have too few points to fit, yet still block a wrist.
    # Preserve measured surfaces with local support, including short fragments.
    if len(p):
        p = p[cKDTree(p).query_ball_point(p, 7, return_length=True) >= 3]
        _, indices = np.unique(np.floor(p / 3), axis=0, return_index=True)
        p = p[indices]
    return ObservedRack(np.vstack([samples, p]), np.r_[radii, np.full(len(p), 4.0)])


def rack_environment(b, hooks):
    observed = getattr(b, "rack_env", None)
    return observed if observed is not None else shaft_samples(hooks)


def wrist_clearance(pose, env):
    samples, radii = env
    tcp = (samples - mm(pose[:3, 3])) @ pose[:3, :3]
    # Swept jaw rail, palm, wrist camera and wrist housing envelopes.
    boxes = [
        [[-90, -90, -7], [-72, 90, 7]],
        [[-143, -39, -29], [-57, 39, 29]],
        [[-100, -36, 27], [-57, 36, 72]],
        [[-185, -32, -32], [-132, 32, 32]],
    ]
    if isinstance(env, ObservedRack):
        # Outer bounds of the X5 camera and bracket collision hulls in the
        # calibrated TCP frame. Retain the earlier envelope at the front.
        boxes[2] = [[-103, -46, 27], [-57, 46, 74]]
    margins = []
    for lo, hi in boxes:
        d = np.maximum(0, np.maximum(lo - tcp, tcp - hi))
        margins.append(round(float((np.linalg.norm(d, axis=1) - radii).min()), 2))
    return margins


def swept(poses, env):
    checks = []
    for i, P in enumerate(poses):
        if i:
            for w in (0.25, 0.5, 0.75):
                from .device import kin

                T = w * P + (1 - w) * poses[i - 1]
                T[:3, :3] = kin.slerp(poses[i - 1][:3, :3], P[:3, :3], w)
                checks.append(wrist_clearance(T, env))
        checks.append(wrist_clearance(P, env))
    return np.min(checks, axis=0)
