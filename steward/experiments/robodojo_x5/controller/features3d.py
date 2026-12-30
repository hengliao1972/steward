"""Independent depth observations. Camera points, landmarks and residuals in table mm."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .device import mm, world
from .relations import unit
from .vision import front_eye, handle_cloud, refine_rod, wrist_eye


@dataclass
class Sample:
    view: str
    method: str
    center: np.ndarray
    width: float
    sigma: float
    normal: np.ndarray | None = None

    def record(self):
        return dict(
            view=self.view,
            method=self.method,
            localMM=self.center,
            openingMM=self.width,
            sigmaMM=self.sigma,
            normal=self.normal,
        )


def project(b, view, x):
    c = b.cam[view]
    p = (world(x) - c.position) @ c.pose[:3, :3]
    if p[2] >= -1e-6:
        return None
    u = c.cx - c.fx * p[0] / p[2]
    v = c.cy + c.fy * p[1] / p[2]
    margin = min(u, v, c.width - 1 - u, c.height - 1 - v)
    depth = 0.0
    if margin >= 1 and hasattr(b, "depth"):
        i, j = int(round(v)), int(round(u))
        q = b.depth[view][i - 1 : i + 2, j - 1 : j + 2]
        z = q[(q > 0) & np.isfinite(q)]
        if len(z):
            depth = float(np.median(z))
    return dict(
        uv=[round(float(u), 2), round(float(v), 2)],
        edgePX=round(float(margin), 2),
        foregroundMM=round(float((-p[2] - depth) * 1000), 2) if depth else None,
    )


def shaft_mask(pts, k):
    u = unit(k["axis"])
    q = pts - k["tip"]
    s = -q @ u
    inside = (
        (s >= -3)
        & (s <= k["length"] + 4)
        & (np.linalg.norm(q + s[:, None] * u, axis=1) < k["radius"] + 3)
    )
    return inside


def remove_shaft(pts, k):
    return pts[~shaft_mask(pts, k)]


def fit_plane(points, center, h):
    n = unit(np.cross(h, [1.0, 0.0, 0.0]))
    v = points - center
    v = v[(abs(v @ n) < 13) & (v @ h > -6) & (v @ h < 24) & (abs(v[:, 0]) < 36)]
    if len(v) < 30 or min((v[:, 0] < -6).sum(), (v[:, 0] > 6).sum()) < 9:
        return None
    # Equal-area sampling avoids over-weighting the nearest part of a rim.
    v = np.unique(np.round(v, 0), axis=0)
    if len(v) < 20:
        return None
    _, s, axes = np.linalg.svd(v - np.median(v, axis=0), full_matrices=False)
    if s[1] / np.sqrt(len(v)) < 3 or s[2] > 0.65 * s[1] or abs(axes[-1] @ n) < 0.90:
        return None
    return axes[-1] if axes[-1] @ n >= 0 else -axes[-1]


def bands(points, prior, h):
    """Scan several radial slices for opposed edges of the same physical opening."""
    n = unit(np.cross(h, [1.0, 0.0, 0.0]))
    v = points - prior
    mask = (abs(v @ n) < 13) & (v[:, 0] > -38) & (v[:, 0] < 62)
    points = points[mask]
    radial = (points - prior) @ h
    choices = []
    for offset in (-6, 0, 6):
        q = points[abs(radial - offset) < 6]
        if len(q) < 22:
            continue
        bins = np.arange(-40, 65, 2.0)
        counts, _ = np.histogram(q[:, 0] - prior[0], bins)
        groups, num = ndimage.label(
            ndimage.binary_closing(counts >= max(2, 0.022 * max(counts)), iterations=1)
        )
        parts = []
        for idx in range(1, num + 1):
            edges = bins[:-1][groups == idx] + prior[0]
            part = q[(q[:, 0] >= edges[0]) & (q[:, 0] < edges[-1] + 2)]
            if len(part) >= 8:
                parts.append(part)
        for top, base in zip(parts, parts[1:]):
            gap = np.percentile(base[:, 0], 5) - np.percentile(top[:, 0], 95)
            if not 12 < gap < 49:
                continue
            p0, p1 = np.median(top, axis=0), np.median(base, axis=0)
            if abs((p1 - p0) @ n) > 9:
                continue
            mid = (p0 + p1) / 2
            mid[0] += min(4, 0.6 * np.ptp(np.percentile(base[:, 0], [5, 95])))
            if np.linalg.norm(mid - prior) > 40:
                continue
            choices.append((mid, float(gap), min(len(top), len(base))))
    if not choices:
        return None
    votes = [
        sum(np.linalg.norm(c[0] - d[0]) < 10 and abs(c[1] - d[1]) < 10 for d in choices)
        for c in choices
    ]
    j = max(range(len(choices)), key=lambda i: (votes[i], choices[i][2]))
    mid, gap, _ = choices[j]
    return mid, gap, (3.5 if votes[j] > 1 else 5.0)


def observe(b, a, m, k, prior, h, view):
    T = b.tcp[a]
    R = T[:3, :3]
    tcp = np.asarray(mm(T[:3, 3]))
    p = b.cloud(view).reshape(-1, 3)
    center = tcp + R @ prior
    local = p[
        (abs(p[:, 0] - center[0]) < 90)
        & (abs(p[:, 1] - center[1]) < 90)
        & (abs(p[:, 2] - center[2]) < 90)
    ]
    local = remove_shaft(local, k)
    points = (local - tcp) @ R
    samples = []
    if view == a:
        rgb_cloud = handle_cloud(b, a, m)
        clean = (remove_shaft(rgb_cloud @ R.T + tcp, k) - tcp) @ R
        for method, q, sigma in [("wrist", clean, 2.3), ("geometry", points, 3.2)]:
            try:
                eye, info = wrist_eye(q, prior, h)
            except RuntimeError:
                continue
            samples.append(Sample(view, method, eye, info["openingMM"], sigma))
    if view != a:
        # Ignore depth on the shaft when checking whether the aperture has a hole.
        valid = np.nonzero(np.max(np.abs(p - k["tip"]), axis=1) < 100)[0]
        mask = np.zeros(len(p), bool)
        mask[valid] = shaft_mask(p[valid], k)
        try:
            eye, info = front_eye(b, a, m, prior, view, mask.reshape(b.cloud(view).shape[:2]))
        except RuntimeError:
            pass
        else:
            samples.append(Sample(view, "contour", eye, info["openingMM"], 2.8, info["normal"]))
    z = bands(points, prior, h)
    if z:
        samples.append(Sample(view, "slices", *z))
    for s in samples:
        if s.normal is None:
            s.normal = fit_plane(points, s.center, h)
        uv = project(b, view, tcp + R @ s.center)
        if uv is None or uv["edgePX"] < 12:
            s.sigma *= 1.45
    return [s for s in samples if s.width > 2 * k["radius"] + 4 and np.isfinite(s.center).all()]


def shaft_observation(b, view, k):
    """Refine transverse shaft position and orientation. Retain initial axial tip prior."""
    p = b.cloud(view).reshape(-1, 3)
    t = k["tip"]
    p = p[(abs(p[:, 0] - t[0]) < 80) & (abs(p[:, 1] - t[1]) < 80) & (abs(p[:, 2] - t[2]) < 80)]
    q = p - t
    u = unit(k["axis"])
    z = q @ u
    p = p[
        (z < -6) & (z > -60) & (abs(np.linalg.norm(q - z[:, None] * u, axis=1) - k["radius"]) < 2.5)
    ]
    if len(p) < 40 or np.ptp((p - t) @ u) < 21:
        return None
    try:
        r = refine_rod(p[:: max(1, len(p) // 900)], k)
    except (ValueError, RuntimeError):
        return None
    if (
        np.linalg.norm(r["tip"] - t) > 3
        or abs(k["radius"] - r["radius"]) > 1.1
        or unit(k["axis"]) @ unit(r["axis"]) < 0.998
        or r["fitMM"] > 0.6
    ):
        return None
    return r


def rim_patch(b, a, view, k, center):
    """Metric rim patch in tool coordinates. Never include the shaft or aperture background."""
    from .spatial_state import hand

    T = hand(b, a)
    p = b.cloud(view).reshape(-1, 3)
    p = p[(abs(p - T.world(center)) < 50).all(axis=1)]
    p = (remove_shaft(p, k) - T.xyz) @ T.R
    radius = np.linalg.norm(p - center, axis=1)
    return np.unique(np.round(p[(radius > 7) & (radius < 31)], 1), axis=0)[
        :: max(1, len(p) // 2400)
    ]


def register(previous, current, center):
    """Trimmed translation ICP. Requires surviving depth on opposing sides of the feature."""
    from scipy.spatial import cKDTree

    if min(len(previous), len(current)) < 36:
        return None
    tree = cKDTree(current)
    delta = np.zeros(3)
    for _ in range(5):
        residual, j = tree.query(previous + delta)
        keep = residual < min(4, np.percentile(residual, 80) + 0.2)
        if keep.sum() < max(24, 0.55 * len(previous)):
            return None
        delta = np.median(current[j[keep]] - previous[keep], axis=0)
    q = previous[keep] - center
    if (
        np.linalg.norm(delta) > 4
        or np.median(residual[keep]) > 2
        or min((q[:, 0] < -5).sum(), (q[:, 0] > 5).sum()) < 6
        or np.linalg.svd(q - q.mean(0), compute_uv=False)[1] / np.sqrt(len(q)) < 4
    ):
        return None
    return center + delta


def corroborate(previous, current, center, *, age, rotation, gap_change, travel, phase):
    """Bridge one longer observer move using fresh, bidirectionally matching depth."""
    if not (14 < age <= 20 and 0 <= gap_change < 0.6 and 0 <= rotation < 1 and 0 <= travel <= 50):
        return None
    if phase == "observer-return":
        if travel > 1:
            return None
    elif phase != "at-tip":
        return None
    forward = register(previous, current, center)
    if forward is None or np.linalg.norm(forward - center) > 2:
        return None
    reverse = register(current, previous, center)
    if reverse is None or np.linalg.norm(reverse + forward - 2 * center) > 0.5:
        return None
    return forward
