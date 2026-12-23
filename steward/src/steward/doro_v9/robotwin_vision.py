"""Tabletop measurements from a single calibrated RoboTwin head-camera exposure."""

import numpy as np
from scipy import ndimage

from steward.ego.perception import box_of
from steward.math3d import matrix_from_quat


def _groups(mask, cloud, rgb):
    """Describe up to fourteen visible components in descending order of pixel area."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    bounds = ndimage.find_objects(labels, max_label=count)
    sizes = np.bincount(labels.ravel())
    height, width = mask.shape
    result = []
    for label in sorted(range(1, count + 1), key=lambda i: -sizes[i]):
        if sizes[label] < 16:
            break
        rows, cols = bounds[label - 1]
        if min(rows.stop - rows.start, cols.stop - cols.start) < 3:
            continue
        region = labels[rows, cols] == label
        points = cloud[rows, cols][region]
        center, span, angle = box_of(points, trim=0.018)
        if span[0] > 0.55 or span[1] < 0.002:
            continue
        bottom, top = np.quantile(points[:, 2], [0.02, 0.98])
        center[2] = (top + bottom) / 2
        # Canonicalize rounded zeros so JSON coordinates survive a JavaScript round trip.
        result.append({
            "centerM": (np.round(center, 4) + 0.0).tolist(),
            "spanM": (np.round(span, 4) + 0.0).tolist(),
            "longYawDeg": round(float(np.rad2deg(angle)), 1) + 0.0,
            "topM": round(float(top), 4) + 0.0,
            "rgb": np.median(rgb[rows, cols][region], axis=0).astype(int).tolist(),
            "edge": rows.start == 0 or cols.start == 0 or rows.stop == height or cols.stop == width,
        })
        if len(result) == 14:
            break
    return result


def measure(frame, pose):
    """Return base-frame heights, raised regions and flat markings, or {} without a support plane."""
    depth, rgb = frame["depth"], frame["rgb"]
    height, width = depth.shape
    focal = height / (2 * np.tan(np.deg2rad(frame["fovy"]) / 2))
    y, x = np.indices(depth.shape)
    rays = np.stack([np.ones_like(x), ((width - 1) / 2 - x) / focal, ((height - 1) / 2 - y) / focal], axis=2)
    valid = (depth > 0.05) & (depth < 3)
    if not valid.any():
        return {}
    cloud = (np.where(valid, depth, 0)[:, :, None] * rays) @ matrix_from_quat(pose["q"]).T + pose["p"]
    z = cloud[:, :, 2]
    bins, counts = np.unique(np.round(z[valid] / 0.004), return_counts=True)
    plane = valid & (abs(z - bins[counts.argmax()] * 0.004) < 0.006)
    if plane.sum() < height * width * 0.08:
        return {}
    table = np.median(z[plane])
    paint = np.median(rgb[plane], axis=0)
    raised = valid & (z > table + 0.005)
    contrast = valid & (abs(z - table) < 0.005) & (np.linalg.norm(rgb - paint, axis=-1) > 55)
    return {"surfaceZ": round(float(table), 4) + 0.0,
            "raised": _groups(raised, cloud, rgb), "markings": _groups(contrast, cloud, rgb)}
