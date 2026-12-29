"""Tabletop RGB-D component extraction with known table height (millimetres)."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .device import check
from .policy import fit_rim


def clusters(b, high=490):
    xyz = b.cloud()
    valid = (
        (xyz[:, :, 2] > 6)
        & (xyz[:, :, 2] < high)
        & (np.abs(xyz[:, :, 0]) < 600)
        & (np.abs(xyz[:, :, 1]) < 530)
    )
    pts = xyz[valid]
    ij = np.floor((pts[:, :2] + 600) / 3).astype(int)
    grid = np.zeros((401, 401), bool)
    grid[tuple(ij.T)] = True
    labels, n = ndimage.label(ndimage.binary_dilation(grid, iterations=2))
    ids = labels[tuple(ij.T)]
    for k, count in enumerate(np.bincount(ids)):
        if count > 320 and k:
            yield pts[ids == k], np.asarray(b.img["front"])[valid][ids == k]


def mugs(b):
    result = []
    for p, rgb in clusters(b, 118):
        if np.max(p[:, 2]) > 112:
            continue
        try:
            m = fit_rim(p)
        except RuntimeError:
            continue
        v = p[:, :2] - m["center"][:2]
        d = np.linalg.norm(v, axis=1)
        wall = max(m["radius"] - 3, np.percentile(d, 59))
        far = d > max(wall + 6, m["radius"] + 5)
        if far.sum() < 16:
            continue
        h = np.median(v[far], axis=0)
        if np.linalg.norm(h) < wall:
            continue
        h /= np.linalg.norm(h)
        reach = v @ h
        ext = np.percentile(reach[far], 98)
        height = np.percentile(p[far, 2], [3, 97]).mean()
        m.update(
            handle_dir=h,
            eye=np.r_[h * ((wall + ext) / 2), height - m["center"][2]],
            rgb=np.median(rgb, axis=0),
            handleRGB=np.median(rgb[far], axis=0),
        )
        result.append(m)
    return sorted(result, key=lambda m: m["center"][0])


def branches(b):
    # Fit the vertical post first, then separate protrusions in 3D.
    rack = max(
        (
            p
            for p, r in clusters(b)
            if np.ptp(p[:, 2]) > 275 and max(np.ptp(p[:, :2], axis=0)) < 270
        ),
        key=len,
    )
    tube = rack[(rack[:, 2] > 30) & (rack[:, 2] < 118), :2]
    x = least_squares(
        lambda x: np.linalg.norm(tube - x[:2], axis=1) - x[2], [*tube.mean(0), 12], loss="soft_l1"
    ).x
    check(7 < x[2] < 20, "rack post not visible")
    dist = np.linalg.norm(rack[:, :2] - x[:2], axis=1)
    p = rack[(dist > 29) & (rack[:, 2] > 75)]
    tree = cKDTree(p)
    n, labels = connected_components(tree.sparse_distance_matrix(tree, 12), directed=False)
    out = []
    for i in range(n):
        pts = p[labels == i]
        if len(pts) < 28:
            continue
        vec = pts[:, :2] - x[:2]
        d = np.linalg.norm(vec, axis=1)
        if np.ptp(d) < 22:
            continue
        u = np.median(vec / d[:, None], axis=0)
        u /= np.linalg.norm(u)
        axis = vec @ u
        slope, z = np.polyfit(axis, pts[:, 2], 1)
        if not 0.05 < slope < 0.8:
            continue
        length = np.percentile(axis, 99) - 1
        # Depth samples see mainly the upper/front surface of a narrow rod.
        center = z + length * slope - 3
        try:
            out.append(
                refine_rod(
                    pts,
                    dict(
                        tip=np.r_[x[:2] + u * length, center], axis=np.r_[u, slope], length=length
                    ),
                )
            )
        except RuntimeError:
            continue
    check(len(out) > 0, "no visible hooks")
    hooks = sorted(out, key=lambda m: m["tip"][2])
    if getattr(b, "rack_clearance", False):
        from .clearance import observed_rack

        b.rack_env = observed_rack(hooks, rack)
    return hooks


def refine_rod(pts, k):
    """Fit the visible cylindrical surface rather than its biased projected ridge."""
    u = k["axis"] / np.linalg.norm(k["axis"])
    w = np.cross(u, [0.0, 0.0, 1.0])
    w /= np.linalg.norm(w)
    R = np.array([u, w, np.cross(u, w)]).T
    q = (pts - k["tip"]) @ R
    q = q[(np.linalg.norm(q[:, 1:], axis=1) < 11) & (q[:, 0] < -5) & (q[:, 0] > -70)]
    check(len(q) >= 35, "too few visible shaft samples")

    def res(x):
        return np.linalg.norm(q[:, 1:] - x[:2] - q[:, :1] * x[2:4], axis=1) - x[4]

    x = least_squares(
        res, [0, 0, 0, 0, 5], loss="soft_l1", bounds=([-9, -9, -0.2, -0.2, 3], [9, 9, 0.2, 0.2, 7])
    ).x
    err = float(np.median(abs(res(x))))
    check(err < 0.8, "poor fit to rod")
    direction = u + R[:, 1:] @ x[2:4]
    return dict(
        k,
        tip=k["tip"] + R[:, 1:] @ x[:2],
        axis=direction / np.linalg.norm(direction[:2]),
        radius=x[4],
        fitMM=err,
    )


def handle_cloud(b, a, m, *, view=None):
    """Convert calibrated RGB-D to points in the holding TCP frame."""
    from .device import mm

    T = b.tcp[a]
    view = view or a
    p = b.cloud(view)
    rgb = np.asarray(b.img[view], float)
    tone = m["handleRGB"]
    d = np.linalg.norm(rgb / np.maximum(1, rgb.sum(2, keepdims=True)) - tone / tone.sum(), axis=2)
    # On a strongly single-channel handle, specular highlights in the initial
    # view can make the mean chromaticity overlap the wooden rod. Use the
    # channel ordering and local contrast rather than an absolute RGB ball.
    order = np.argsort(tone)
    similar = d < 0.17
    if tone[order[-1]] > 2 * tone[order[-2]] and tone[order[-2]] - tone[order[0]] < 36:
        similar = rgb[:, :, order[-1]] > 2 * np.maximum(rgb[:, :, order[0]], rgb[:, :, order[1]])
    keep = similar & (rgb.max(2) > 65) & np.isfinite(p).all(2)
    return (p[keep] - mm(T[:3, 3])) @ T[:3, :3]


def wrist_eye(points, prior, h):
    try:
        return rails(points, prior, h)
    except RuntimeError as err:
        # A same-colour body can bridge both sides of the opening. Restrict
        # the estimate to the outer radial band, keeping the same gap tests.
        if str(err) != "no distinct sides of handle opening in wrist depth":
            raise
        outer = points[(points - prior) @ h > -10]
        center, d = rails(outer, prior, h)
        d["radialFilter"] = True
        return center, d


def rails(points, prior, h):
    """Find both sides of a handle opening in the local finger approach frame."""
    v = points - prior
    n = np.cross(h, [1.0, 0.0, 0.0])
    keep = (abs(v @ n) < 17) & (abs(v @ h) < 24) & (v[:, 0] > -30) & (v[:, 0] < 60)
    p = points[keep]
    check(len(p) > 120, "handle is occluded or out of wrist view")
    # Separate the two rails of the loop by a depth gap, rejecting isolated speckles.
    bins = np.arange(-31, 63, 1)
    cnt, _ = np.histogram(p[:, 0] - prior[0], bins)
    mask = cnt > max(5, cnt.max() * 0.025)
    groups, num = ndimage.label(ndimage.binary_closing(mask, iterations=1))
    rails = []
    for j in range(1, num + 1):
        vals = bins[:-1][groups == j] + prior[0]
        segment = p[(p[:, 0] >= min(vals)) & (p[:, 0] < max(vals) + 1)]
        if len(segment) > 60:
            rails.append(segment)
    pairs = []
    for i, up in enumerate(rails):
        for down in rails[i + 1 :]:
            gap = np.percentile(down[:, 0], 5) - np.percentile(up[:, 0], 95)
            if 12 < gap < 46:
                pairs.append((min(len(up), len(down)), up, down, gap))
    check(pairs, "no distinct sides of handle opening in wrist depth")
    _, top, base, gap = max(pairs, key=lambda v: v[0])
    center = (np.median(top, axis=0) + np.median(base, axis=0)) / 2
    # A depth camera sees the near surfaces. Account for the rail radius along the jaw approach.
    center[0] += min(5, np.ptp(np.percentile(base[:, 0], [5, 95])) * 0.7)
    # Partial visibility truncates the outer bend. Bound radial correction to the observed loop.
    shift = center - prior
    center -= h * ((shift @ h) - np.clip(shift @ h, -8, 8))
    check(np.linalg.norm(center - prior) < 43, "grasp drift too large")
    return center, dict(
        samples=[len(top), len(base)],
        openingMM=round(float(gap), 2),
        centerTCP=center.round(2).tolist(),
        shiftMM=round(float(np.linalg.norm(center - prior)), 2),
    )


def front_eye(b, a, m, prior, view="front", exclude=None):
    """Recover a visible loop with head RGB-D when the wrist loses one edge."""
    from .device import mm

    T = b.tcp[a]
    rgb = np.asarray(b.img[view], float)
    tone = m["handleRGB"]
    difference = np.linalg.norm(
        rgb / np.maximum(1, rgb.sum(2, keepdims=True)) - tone / tone.sum(), axis=2
    )
    p = (b.cloud(view) - mm(T[:3, 3])) @ T[:3, :3]
    near = np.linalg.norm(p - prior, axis=2) < 45
    if exclude is not None:
        near &= ~exclude
    raw = near & (difference < 0.28) & (rgb.max(2) > 65)
    # Use closing only to find loops. All metric tests use original depth.
    surface = ndimage.binary_closing(raw, structure=np.ones((3, 3)), iterations=2)
    holes, count = ndimage.label(ndimage.binary_fill_holes(surface) & ~surface)
    options = []
    for j in range(1, count + 1):
        hole = holes == j
        if not 60 <= hole.sum() <= 1750:
            continue
        perimeter = ndimage.binary_dilation(hole, iterations=2) & raw
        q = p[perimeter]
        if len(q) < 40 or (difference[perimeter] < 0.17).sum() < 24:
            continue
        # Reject cup artwork and any interior filled by another nearby surface.
        if near[hole].mean() > 0.48:
            continue
        y, x = np.nonzero(hole)
        edges = np.column_stack(np.nonzero(perimeter)) - [y.mean(), x.mean()]
        az = np.arctan2(edges[:, 1], edges[:, 0])
        if np.histogram(az, bins=12, range=(-np.pi, np.pi))[0].min() < 1:
            continue
        origin = q.mean(0)
        _, _, basis = np.linalg.svd(q - origin, full_matrices=False)
        if np.percentile(abs((q - origin) @ basis[2]), 85) > 7:
            continue
        uv = (q - origin) @ basis[:2].T
        lo, hi = np.percentile(uv, [5, 95], axis=0)
        center = origin + ((lo + hi) * 0.5) @ basis[:2]
        gap = float(min(hi - lo) - 4)
        if not (14 < gap < 46 and max(hi - lo) < 61 and np.linalg.norm(center - prior) < 38):
            continue
        options.append(
            (
                center,
                dict(
                    sensor=view,
                    normal=basis[2],
                    samples=len(q),
                    openingMM=round(gap, 2),
                    centerTCP=center.round(2).tolist(),
                    shiftMM=round(float(np.linalg.norm(center - prior)), 2),
                ),
            )
        )
    check(len(options) == 1, "head RGB-D does not confirm one clear handle opening")
    return options[0]
