"""RSI camera objects measured in one exposure, before JPEG encoding."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from steward.assembly_profile import enabled as assembly_enabled
from steward.rsi_v9 import ROBOTWIN
from steward.rsi_v11 import ROBOCASA
from steward.ego.perception import box_of
from steward.ego.surface_landmarks import surface_landmarks
from steward.math3d import matrix_from_quat


def _cloud(depth, fovy, pose):
    """Project pixel centres once. Invalid depth stays outside all measurements."""
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    v, u = np.indices((h, w))
    rays = np.stack((np.ones_like(u), ((w - 1) / 2 - u) / f, ((h - 1) / 2 - v) / f), axis=2)
    return (rays * depth[:, :, None]) @ matrix_from_quat(pose["q"]).T + pose["p"]


def _expand(mask, shape, stride):
    """Map perception pixels onto their original blocks, leaving cropped margins empty."""
    if mask.shape == shape:
        return mask
    expanded = np.zeros(shape, dtype=mask.dtype)
    h, w = mask.shape
    expanded[:h * stride, :w * stride] = mask.repeat(stride, 0).repeat(stride, 1)
    return expanded


def _table(cloud, valid, panda, support_z=0.):
    """Find the dominant level plane in the calibrated workspace."""
    z = cloud[:, :, 2]
    flat = valid & (abs(z - support_z) < .09) if panda else valid
    minimum = 100 if panda else int(.08 * z.size)
    if not flat.any() or flat.sum() < minimum:
        return None
    bins, counts = np.unique(np.rint(z[flat] / .004), return_counts=True)
    plane = flat & (abs(z - bins[counts.argmax()] * .004) < .006)
    if not plane.any() or plane.sum() < minimum:
        return None
    height = float(np.median(z[plane]))
    raised = valid & (z > height + .005)
    if panda:
        raised &= z < height + .38
    return height, plane, raised


def _components(mask, depth, panda):
    """Label contiguous regions, splitting Panda surfaces at abrupt depth changes."""
    if not panda:
        return ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))[0]
    pixels = np.arange(depth.size).reshape(depth.shape)
    edges = []
    for axis in (0, 1):
        linked = mask & np.roll(mask, 1, axis) & (abs(depth - np.roll(depth, 1, axis)) < .024)
        linked.swapaxes(0, axis)[0] = False
        edges.append([pixels[linked], np.roll(pixels, 1, axis)[linked]])
    a, b = np.concatenate(edges, axis=1)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(depth.size, depth.size))
    _, labels = connected_components(graph, directed=False)
    return np.where(mask, labels.reshape(depth.shape) + 1, 0)


def _partition(mask, valid, table, depth, rgb, panda):
    """Assign each valid pixel to one instance or one residual depth region."""
    owners = np.where(valid, mask, 0).astype(np.int32)
    kinds = {}
    if table is None:
        return owners, kinds, None
    height, plane, raised = table
    paint = np.median(rgb[plane], axis=0)
    markings = plane & ~raised & (np.linalg.norm(rgb - paint, axis=-1) > 55)
    # Expose missed objects and coloured patches covered by a broad table mask.
    total = np.bincount(owners.ravel())
    level = np.bincount(owners[plane], minlength=len(total))
    supports = np.flatnonzero((level > .6 * total) & (level > .08 * plane.size))
    for i in supports:
        if i:
            owners[(owners == i) & (raised | markings)] = 0
            kinds[int(i)] = "support"

    next_id = int(mask.max()) + 1
    for kind, pixels in (("object", raised), ("marking", markings)):
        if not pixels.any():
            continue
        groups = _components(pixels, depth, panda)
        sizes = np.bincount(groups.ravel())
        occupied = pixels & (owners != 0)
        covered = np.bincount(groups[occupied], minlength=len(sizes))
        minimum = 7 if panda else 16
        # A component straddling two masks never merges them. Complete one partial
        # mask only when it covers most of the component and has no competitor.
        first = np.full(len(sizes), next_id, dtype=np.int32)
        last = np.zeros(len(sizes), dtype=np.int32)
        np.minimum.at(first, groups[occupied], owners[occupied])
        np.maximum.at(last, groups[occupied], owners[occupied])
        majority = (sizes >= minimum) & (covered > sizes / 2)
        single = majority & (first == last)
        for index in np.unique(first[single]):
            kinds[int(index)] = kind
        free = pixels & (owners == 0)
        fringe = free & single[groups]
        owners[fringe] = first[groups[fringe]]
        # A small overlap can divide the unclaimed area into separate objects.
        if ((covered > 0) & ~majority & (sizes - covered >= minimum)).any():
            groups = _components(free & ~majority[groups], depth, panda)
            sizes = np.bincount(groups.ravel())
        else:
            sizes[covered > 0] = 0
        sizes[0] = 0
        candidates = np.flatnonzero(sizes >= minimum)
        extension = np.zeros(len(sizes), dtype=np.int32)
        for i in sorted(candidates, key=lambda i: -sizes[i])[:20 if panda else 14]:
            extension[i] = next_id
            kinds[next_id] = kind
            next_id += 1
        free = pixels & (owners == 0)
        owners[free] = extension[groups[free]]
    return owners, kinds, round(height, 4) + 0.


def _vector(values):
    return (np.round(values, 4) + 0.).tolist()


def camera_objects(frame, full, pose, estimator, *, embodiment=None, mount=None, landmarks=False):
    """Build one object list. IDs are local to the given camera and exposure."""
    camera = full["camera"]
    mount = frame.get("_mount_in_base", mount)
    panda = mount is not None
    calibrated = panda or (embodiment == ROBOTWIN and camera == "head_camera")
    pose = mount if panda else pose
    depth, rgb = full["depth"], full["rgb"]
    h, w = depth.shape
    result = {"frame": "base" if calibrated else "ego-map", "sizeWH": [w, h], "objects": []}
    valid = np.isfinite(depth) & (depth > .05) & (depth < (3 if calibrated else 6))
    if not valid.any():
        return result
    cloud = _cloud(np.where(valid, depth, 0), full["fovy"], pose)
    mask = frame["mask"]
    stride = frame.get("_stride", h // mask.shape[0])
    mask = _expand(mask, depth.shape, stride)
    workspace = valid
    if panda:
        # Apply the calibrated tabletop bounds equally to masks and unlabelled depth.
        x, y = cloud[:, :, 0], cloud[:, :, 1]
        workspace = valid & (x > .16) & (x < .94) & (abs(y) < .48)
    support_z = .92 if embodiment == ROBOCASA else 0.
    table = _table(cloud, workspace, panda, support_z) if calibrated else None
    owners, kinds, height = _partition(mask, workspace, table, depth, rgb, panda)
    if height is not None:
        result["surfaceZ"] = height
    details = {}
    if landmarks:
        regions = surface_landmarks(dict(full, mask=owners), pose, cloud=cloud)["regions"]
        details = {r.pop("instanceId"): r for r in regions}
    labels = frame.get("labels") or {}
    last_mask = int(mask.max())
    mask_sizes = np.bincount(mask.ravel())
    invalid = np.bincount(mask[~valid], minlength=len(mask_sizes))
    for index, bounds in enumerate(ndimage.find_objects(owners), 1):
        if bounds is None:
            continue
        rows, cols = bounds
        y, x = np.nonzero(owners[bounds] == index)
        y += rows.start
        x += cols.start
        source = index if index <= last_mask else None
        kind = kinds.get(index, "object")
        if len(y) < (7 if panda else 12):
            continue
        points = cloud[y, x]
        info = details.get(index, {})
        # Assembly fits require the measured face axes and its calibrated contact point.
        if "centreM" in info:
            center = np.array(info.pop("centreM"))
            size = np.array(info.pop("spanM"))
            yaw = info.pop("faceYawDeg")
            if "topM" in info:
                info["faceTopM"] = info.pop("topM")
        else:
            center, size, angle = box_of(points, trim=.015 if panda else .018)
            yaw = round(float(np.rad2deg(angle)), 1) + 0.
        low, top = np.quantile(points[:, 2], [.02, .98])
        if source is None and not panda and (size[0] > .55 or size[1] < .002):
            continue
        if not assembly_enabled():
            center[2] = (low + top) / 2
            size[2] = top - low
        colors = rgb[y, x]
        semantics = labels.get(source)
        category, confidence = "unknown", 0.
        if source is not None and (semantics or frame.get("labels") is None):
            invalid_fraction = float(invalid[source] / mask_sizes[source])
            probs = estimator.category_probs(size, float(low), colors.mean(axis=0) / 255.,
                                             invalid_fraction, True, semantics)
            if probs:
                category = max(probs, key=probs.get)
                confidence = round(float(probs[category]), 3)
        if semantics:
            name = max(semantics, key=semantics.get)
            info["semantic"] = {"category": name, "score": round(float(semantics[name]), 4)}
        rim = points[points[:, 2] >= top - .012, :2]
        info.pop("clipped", None)
        result["objects"].append({
            "id": f"{camera}:{index}", "maskId": source, "kind": kind,
            "category": category, "confidence": confidence,
            "centerM": _vector(center), "sizeM": _vector(size), "yawDeg": yaw,
            "bottomM": round(float(low), 4) + 0., "topM": round(float(top), 4) + 0.,
            "topXY": _vector((rim.min(0) + rim.max(0)) / 2),
            "pixelUV": [round(float(x.mean())), round(float(y.mean()))],
            "rangeM": round(float(np.median(depth[y, x])), 3),
            "rgb": np.median(colors, axis=0).astype(int).tolist(),
            "clipped": rows.start == 0 or cols.start == 0 or rows.stop == h or cols.stop == w,
            **info,
        })
    return result


def add_view(inventory, camera, view, stamp):
    """Keep camera metadata once for every view in a multi-camera sensor read."""
    inventory["views"][camera] = {"t": stamp, **{k: v for k, v in view.items() if k != "objects"}}
    inventory["objects"].extend(dict(obj, camera=camera) for obj in view["objects"])
