"""Visible surfaces, directed ends and rim candidates in the estimated Ego map."""

import numpy as np
from scipy.ndimage import find_objects, label

from steward.assembly_profile import enabled as assembly_enabled
from steward.ego.perception import PerceptionConfig
from steward.ego.support_holes import detect_region, unproject


def _coordinates(values, decimals=4):
    """Round metric vectors without emitting a negative zero rejected by lossless JSON."""
    rounded = np.round(values, decimals)
    rounded[rounded == 0] = 0
    return rounded.tolist()


def _sample(points, uv, colors):
    return {"mapM": _coordinates(np.median(points, axis=0)),
            "uv": np.median(uv, axis=0).round(3).tolist(),
            "rgb": np.rint(np.median(colors, axis=0)).astype(int).tolist()}


def _support_patch(points):
    """Bound the visible part of a broad level surface. Interior clutter still needs inspection."""
    z = np.median(points[:, 2])
    xy = points[np.abs(points[:, 2] - z) < .008, :2]
    if len(xy) < max(80, len(points) / 3) or np.ptp(xy, axis=0).min() < .25:
        return None
    angles = np.arange(16) * np.pi / 8
    # Extreme samples in cyclic directions form an inscribed polygon even at a cropped edge.
    indices = np.argmax(xy @ np.stack([np.cos(angles), np.sin(angles)]), axis=0)
    outline = _coordinates(xy[list(dict.fromkeys(indices))])
    if len(outline) >= 3:
        return {"zM": round(float(z), 4), "outlineXYM": outline}


def _face(points, frame, pose, instance, collars):
    """Measure visible horizontal spans independently of an object's upright pose template."""
    origin = np.median(points, axis=0)
    xy = points[:, :2] - origin[:2]
    axes = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2]
    projected = np.c_[xy @ axes.T, points[:, 2]]
    low, high = np.quantile(projected, [.01, .99], axis=0)
    span = high - low
    centre = (low + high) / 2
    centre[:2] = origin[:2] + centre[:2] @ axes
    face = {"spanM": _coordinates(span), "centreM": _coordinates(centre),
            "faceYawDeg": round(float(np.rad2deg(np.arctan2(axes[0, 1], axes[0, 0]))), 1) + 0.}
    if span[0] > max(1.35 * span[1], 1.1 * span[2]):
        face["horizontalAxis"] = _coordinates(axes[0], 5)
    top_z = np.quantile(points[:, 2], .75)
    band = points[points[:, 2] >= top_z - .004]
    if len(band) >= 12:
        edge = np.quantile(band[:, :2], [.02, .98], axis=0)
        face["topM"] = _coordinates(np.r_[edge.mean(axis=0), top_z])
    if min(span[:2]) < .018 or len(points) < 80:
        return face
    def horizontal(calibrated):
        return [{"mapM": _coordinates(h["point"]), "normal": _coordinates(h["normal"]),
                 "radiusM": round(h["radiusM"], 4), "uncertaintyM": round(h["uncertaintyM"], 4),
                 "depth": h["depthEvidence"]}
                for h in detect_region(frame, pose, frame["mask"] == instance, calibrated=calibrated)
                if h["normal"][2] > .95]

    # A fin or a strut can stand above the mounting plane. Check the local rim
    # normals independently of the overall maximum height of the part.
    rims = horizontal(False)
    if len(rims) < 2 and span[0] > 1.35 * span[1]:
        calibrated = horizontal(True)
        if len(calibrated) > len(rims):
            rims = calibrated
        if len(rims) < len(collars) <= 2:
            rims = collars
    if rims:
        face["upRims"] = sorted(rims, key=lambda r: r["mapM"])[:4]
    if len(rims) == 2:
        a, b = rims
        delta = np.subtract(b["mapM"], a["mapM"])
        distance = float(np.linalg.norm(delta[:2]))
        radii = [r["radiusM"] for r in rims]
        if (distance > 1.5 * sum(radii) and abs(delta[2]) < .005 and min(radii) > .6 * max(radii)
                and np.dot(a["normal"], b["normal"]) > .98):
            face["rimPair"] = {"spacingM": round(distance, 4), "heightDeltaM": round(abs(float(delta[2])), 4),
                               "orientation": "up", "identity": "unverified"}
    return face


def _caps(points, axis, ends):
    """Locate the terminal cross sections of a shaft, including a tip narrower than the handle."""
    along = points @ axis
    for sign, end in zip((-1, 1), ends, strict=True):
        distances = sign * along
        tip = np.quantile(distances, .998)
        cap = points[(distances >= tip - .002) & (distances <= tip + .001)]
        if len(cap) < 6:
            continue
        centre = np.median(cap, axis=0)
        across = cap - centre - np.outer((cap - centre) @ axis, axis)
        end["capM"] = _coordinates(centre)
        end["widthM"] = round(2 * float(np.quantile(np.linalg.norm(across, axis=1), .9)), 4)


def _resting_axis(item, points):
    """Estimate a short stepped shaft's slope from the radius difference on a level support."""
    ends = item["ends"]
    if not all("widthM" in end for end in ends):
        return
    thin, wide = sorted(range(2), key=lambda i: ends[i]["widthM"])
    width = ends[thin]["widthM"]
    length, across, height = item["spanM"]
    if not (width < height < length < 3 * across and ends[thin]["capM"][2] < ends[wide]["capM"][2]):
        return
    xy = points[:, :2]
    direction = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2][0]
    delta = np.subtract(ends[wide]["capM"], ends[thin]["capM"])
    if direction @ delta[:2] < 0:
        direction *= -1
    run = np.linalg.norm(delta[:2])
    if run < width:
        return
    # The broad end's upper contour is higher than its axis. Use the support tangencies instead.
    slope = (height - width) / (2 * run)
    item["restingAxis"] = {"thinEnd": thin, "towardWide": _coordinates(np.r_[direction, slope] / np.hypot(1, slope), 5)}


def _stepped_profile(item, points, uv, colors):
    """Estimate the direction of a resting shaft when the wider end obscures its end plane."""
    if "restingAxis" in item or "horizontalAxis" not in item:
        return
    length, width, height = item["spanM"]
    if not (.5 * width < height < length < min(.035, 3 * width)):
        return
    axis = np.array(item["horizontalAxis"])
    along = (points[:, :2] - item["centreM"][:2]) @ axis
    across = points[:, :2] @ [-axis[1], axis[0]]
    ends = []
    for sign in (-1, 1):
        band = sign * along > length / 4
        if band.sum() < 12:
            return
        low, high = np.quantile(across[band], [.02, .98])
        end = _sample(points[band], uv[band], colors[band])
        end["widthM"] = round(float(high - low), 4)
        ends.append(end)
    thin, wide = sorted(range(2), key=lambda i: ends[i]["widthM"])
    small, large = ends[thin]["widthM"], ends[wide]["widthM"]
    if not (width / 4 < small < large * .75 and large > width * .75):
        return
    if ends[thin]["mapM"][2] >= ends[wide]["mapM"][2]:
        return
    slope = (large - small) / (2 * length)
    direction = axis if wide else -axis
    item["ends"] = ends
    item["restingAxis"] = {"thinEnd": thin, "towardWide": _coordinates(np.r_[direction, slope] / np.hypot(1, slope), 5)}


def _collar(uv, z, core, core_depth, pose, intrinsics):
    """Check an enclosed mark against its local plane when a narrow bracket occludes the wider ring."""
    if len(uv) < 24 or len(core) < 24:
        return
    origin = np.mean(core, axis=0)
    fit = np.c_[uv - origin, np.ones(len(uv))]
    coef = np.linalg.lstsq(fit, 1 / z, rcond=None)[0]
    good = np.abs(1 / (fit @ coef) - z) < .004
    if np.mean(good) < .85 or not np.all(np.isfinite(core_depth) & (core_depth > .05)):
        return
    coef = np.linalg.lstsq(fit[good], 1 / z[good], rcond=None)[0]
    basis = np.array([origin, origin + [1, 0], origin + [0, 1]])
    centre, right, down = unproject(basis, 1 / np.c_[basis - origin, np.ones(3)].dot(coef), pose, intrinsics)
    normal = np.cross(right - centre, down - centre)
    normal /= max(1e-12, np.linalg.norm(normal))
    if abs(normal[2]) < .95:
        return
    if normal[2] < 0:
        normal *= -1
    projected = 1 / np.c_[core - origin, np.ones(len(core))].dot(coef)
    if np.median(projected - core_depth) > .003:
        return
    offsets = unproject(core, projected, pose, intrinsics) - centre
    radii = np.linalg.svd(offsets, compute_uv=False)[:2] * (2 / np.sqrt(len(core)))
    if radii[1] < .75 * radii[0] or not .002 < radii.mean() < .015:
        return
    return {"mapM": _coordinates(centre), "normal": _coordinates(normal),
            "radiusM": round(float(radii.mean()), 4), "uncertaintyM": round(float(radii.max()), 4),
            "depth": "local_plane_candidate"}


def _dark_marks(region, rgb, depth, origin, pose, intrinsics, collars):
    """Locate enclosed dark patches at the depth of their visible surrounding surface."""
    gray = rgb.mean(axis=2)
    groups, _ = label(region & (gray < min(np.median(gray[region]) * .5, 65)))
    marks = []
    size = region.sum()
    for index, (ys, xs) in enumerate(find_objects(groups), 1):
        height, width = ys.stop - ys.start, xs.stop - xs.start
        if min(width, height) < 2 or max(width, height) > 4 * min(width, height):
            continue
        if ys.start == 0 or xs.start == 0 or ys.stop == region.shape[0] or xs.stop == region.shape[1]:
            continue
        dy, dx = np.nonzero(groups[ys, xs] == index)
        if not 4 <= len(dx) <= .18 * size:
            continue
        ring = np.s_[ys.start - 1:ys.stop + 1, xs.start - 1:xs.stop + 1]
        border = np.ones_like(region[ring])
        border[1:-1, 1:-1] = False
        valid = border & region[ring] & np.isfinite(depth[ring]) & (depth[ring] > 0)
        if valid.sum() < .8 * border.sum():
            continue
        pixel = np.array([dx.mean() + xs.start, dy.mean() + ys.start]) + origin
        point = unproject([pixel], np.array([np.median(depth[ring][valid])]), pose, intrinsics)[0]
        if collars is not None and len(dx) >= 24:
            ry, rx = np.nonzero(valid)
            collar = _collar(np.c_[rx + xs.start - 1, ry + ys.start - 1] + origin, depth[ring][valid],
                             np.c_[dx + xs.start, dy + ys.start] + origin, depth[ys, xs][dy, dx], pose, intrinsics)
            if collar:
                collars.append(collar)
        uv = pixel / [intrinsics["width"] - 1, intrinsics["height"] - 1]
        marks.append({"uv": uv.round(3).tolist(), "rimMapM": _coordinates(point), "areaPx": len(dx)})
    return sorted(marks, key=lambda mark: -mark["areaPx"])[:8]


def surface_landmarks(frame, pose, *, assembly=assembly_enabled(), cloud=None):
    """Back-project anonymous masked RGB-D pixels. End order has no semantic meaning."""
    depth, mask, rgb = frame["depth"], frame["mask"], frame["rgb"]
    height, width = depth.shape
    regions = []
    result = {"frame": "ego-map", "uv": "image fractions from top left", "regions": regions}
    if mask is None or min(height, width) < 2:
        return result
    scale = np.array([width - 1, height - 1])
    intrinsics = {"width": width, "height": height, "fovy": frame["fovy"]}
    max_depth = PerceptionConfig().max_range
    for instance, box in enumerate(find_objects(mask), 1):
        if box is None:
            continue
        ys, xs = box
        x0, x1, y0, y1 = xs.start, xs.stop - 1, ys.start, ys.stop - 1
        large = (x1 - x0 + 1) * (y1 - y0 + 1) > width * height * .5
        if large and not assembly:
            continue
        region = mask[box] == instance
        y, x = np.nonzero(region)
        x += x0
        y += y0
        distances = depth[y, x]
        valid = np.flatnonzero(np.isfinite(distances) & (distances > .05) & (distances < max_depth))
        if len(valid) < 12:
            continue
        sample = valid[np.linspace(0, len(valid) - 1, min(len(valid), 3000), dtype=int)]
        pixels = np.c_[x[sample], y[sample]]
        points = (unproject(pixels, distances[sample], pose, intrinsics) if cloud is None
                  else cloud[y[sample], x[sample]])
        spread = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        inliers = spread <= np.quantile(spread, .99)
        sample_points = points
        points = sample_points[inliers]
        uv = pixels[inliers] / scale
        colors = rgb[y[sample], x[sample]][inliers]
        item = _sample(points, uv, colors) if cloud is None else {"instanceId": instance}
        item["boxUV"] = (np.array([x0, y0, x1, y1]) / np.tile(scale, 2)).round(3).tolist()
        item["clipped"] = x0 == 0 or y0 == 0 or x1 == width - 1 or y1 == height - 1
        collars = [] if assembly and not item["clipped"] and len(points) >= 80 else None
        marks = _dark_marks(region, rgb[box], depth[box], [x0, y0], pose, intrinsics, collars) if not large else []
        if assembly and len(points) >= 24:
            if np.ptp(points, axis=0).max() >= .45:
                patch = _support_patch(points)
                if patch:
                    item["supportPatch"] = patch
            elif not item["clipped"]:
                item.update(_face(points, frame, pose, instance, collars))
        if large:
            if "supportPatch" in item:
                regions.append(item)
            continue
        centred = points - points.mean(axis=0)
        _, spans, axes = np.linalg.svd(centred, full_matrices=False)
        if spans[0] > 1.8 * max(spans[1], 1e-7):
            along = centred @ axes[0]
            low, high = np.quantile(along, [.06, .94])
            item["ends"] = [_sample(points[end], uv[end], colors[end]) for end in (along <= low, along >= high)]
            if "spanM" in item:
                _caps(sample_points, axes[0], item["ends"])
                _resting_axis(item, points)
        if assembly:
            _stepped_profile(item, points, uv, colors)
        if marks:
            item["darkMarks"] = marks
        regions.append(item)
    return result
