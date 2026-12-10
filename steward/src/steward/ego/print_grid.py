"""Register observed square tiles against a same-scale reference print on a tabletop."""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from steward.ego.perception import box_of, top_face_array
from steward.math3d import matrix_from_quat


def _surfaces(frame, pose, side, width):
    """Measure complete, nearly horizontal square faces from one anonymous RGB-D mask."""
    depth, mask = frame["depth"], frame["mask"]
    h, w = depth.shape
    f = h / (2 * math.tan(math.radians(frame["fovy"]) / 2))
    rot = matrix_from_quat(pose["q"])
    pitch = width / side
    for instance in np.unique(mask):
        if not instance:
            continue
        v, u = np.nonzero(mask == instance)
        if len(v) < 32:
            continue
        z = depth[v, u]
        good = np.isfinite(z) & (z > 0.05)
        if good.sum() < 32:
            continue
        d = z[good]
        points = (
            np.stack((d, ((w - 1) / 2 - u[good]) * d / f, ((h - 1) / 2 - v[good]) * d / f), axis=1) @ rot.T
            + pose["p"]
        )
        # The top of a supporting table may fill the frame and its legs may also be visible.
        top = float(np.quantile(points[:, 2], 0.85))
        surface_points = points[np.abs(points[:, 2] - top) < pitch * 0.08]
        if len(surface_points) > 100 and len(surface_points) > len(points) * 0.28:
            lo, hi = np.quantile(surface_points[:, :2], [0.003, 0.997], axis=0)
            if min(hi - lo) > width * 1.7 and max(hi - lo) > width * 2.7:
                yield "support", {"lo": lo, "hi": hi, "z": top}
                continue
        # An open rim has pixels at the top near its edges and a visible hole in its centre.
        high = float(np.quantile(points[:, 2], 0.98))
        rim_points = points[np.abs(points[:, 2] - high) < pitch * 0.10]
        if len(rim_points) >= 24:
            rc, rs, ry = box_of(rim_points[:: max(1, len(rim_points) // 1300)])
            if width * 0.97 < min(rs[:2]) <= max(rs[:2]) < width * 1.5:
                sample = frame | {"depth": np.where(mask == instance, depth, 0)}
                face = top_face_array(sample, pose, rc, rs, ry, high, 12, depth_tol=pitch * 0.14)
                if np.isfinite(face[3:-3, 3:-3, 0]).mean() < 0.15:
                    rc[2] = high
                    yield "rim", {"p": rc, "width": float(min(rs[:2]))}
        if min(v.min(), u.min()) == 0 or v.max() == h - 1 or u.max() == w - 1:
            continue
        top = float(np.median(points[:, 2]))
        if np.quantile(np.abs(points[:, 2] - top), 0.8) > pitch * 0.18:
            continue
        plane = points[np.abs(points[:, 2] - top) < pitch * 0.13]
        if len(plane) < 16:
            continue
        centre, size, yaw = box_of(plane[:: max(1, len(plane) // 2500)], trim=0.006)
        is_ref = width * 0.95 <= min(size[:2]) and max(size[:2]) <= width * 1.55
        if not is_ref and not (min(size[:2]) >= pitch * 0.78 and max(size[:2]) <= pitch * 1.18):
            continue
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        span = width if is_ref else pitch
        px = 16 * side if is_ref else 16
        # Other instances at the same depth must not fill an occluded part of the print.
        surface = frame | {"depth": np.where(mask == instance, depth, 0)}
        face = top_face_array(surface, pose, centre, [span, span], yaw, top, px, depth_tol=pitch * 0.30)
        coverage = np.isfinite(face[..., 0]).mean()
        if coverage < 0.82:
            continue
        centre[2] = top
        yield (
            "reference" if is_ref else "tile",
            {
                "p": centre,
                "width": float(min(size[:2])),
                "yaw": yaw,
                "face": face,
                "quality": float(coverage * len(v)),
            },
        )


def _score(face, target):
    # Exclude tile borders, where perspective and depth errors can sample the bevel.
    a, b = face[2:-2, 2:-2], target[2:-2, 2:-2]
    valid = np.isfinite(a).all(axis=2) & np.isfinite(b).all(axis=2)
    if valid.mean() < 0.70:
        return -1.0
    a, b = a[valid], b[valid]
    da, db = a - a.mean(axis=0), b - b.mean(axis=0)
    norm = np.linalg.norm(da) * np.linalg.norm(db)
    corr = float((da * db).sum() / norm) if norm else 0.0
    return 0.8 * corr + 0.2 * (1 - min(1.0, float(np.abs(a - b).mean()) / 64))


def read_grid(frames, previous, side, width):
    """Return image-based cell assignments and the reference sample retained for this episode."""
    if (
        type(side) is not int
        or not 2 <= side <= 6
        or type(width) not in (int, float)
        or not 0.01 <= width <= 1
    ):
        raise ValueError(
            "Supply the number of tiles along one side (2–6) and the measured full picture width in metres."
        )
    key = (side, width)
    reference = previous[1] if previous and previous[0] == key else None
    tiles, candidates, supports, rims = [], [], [], []
    for full, pose in frames:
        for kind, item in _surfaces(full, pose, side, width):
            if kind == "rim":
                rims.append(item["p"].round(4).tolist())
            elif kind == "support":
                supports.append(item)
            elif kind == "reference":
                if np.nanstd(item["face"], axis=(0, 1)).mean() >= 10:
                    candidates.append(item)
            else:
                tiles.append(item)
    if candidates:
        sharper = max(candidates, key=lambda r: r["quality"])
        if reference is None:
            reference = sharper
        elif (
            sharper["quality"] > reference["quality"] * 1.2
            and _score(sharper["face"], reference["face"]) > 0.55
        ):
            # Preserve the original lid position and registered orientation when refreshing detail.
            reference = reference | {"quality": sharper["quality"], "face": sharper["face"]}
    retained = (key, reference) if reference is not None else previous
    ordered = []
    for tile in sorted(tiles, key=lambda r: -r["quality"]):
        if not any(np.linalg.norm(tile["p"] - other["p"]) < width / side / 2 for other in ordered):
            ordered.append(tile)
    out = {
        "observedRims": rims,
        "visibleTiles": len(ordered),
        "side": side,
        "pitchM": width / side,
        "tiles": [],
    }
    if reference is None:
        return out | {
            "status": "need_reference",
            "hint": "Face the entire printed lid with a camera; keep its border visible.",
        }, retained
    out["referenceSampleAt"] = np.round(reference["p"], 4).tolist()
    out["referenceWidthM"] = round(reference["width"], 4)
    out["referenceVisibleAt"] = [np.round(r["p"], 4).tolist() for r in candidates]
    below = [
        s
        for s in supports
        if 0 <= reference["p"][2] - s["z"] < width
        and np.all(s["lo"] - width / 2 <= reference["p"][:2])
        and np.all(s["hi"] + width / 2 >= reference["p"][:2])
    ]
    if below:
        support = max(below, key=lambda s: np.prod(s["hi"] - s["lo"]))
        out["tabletop"] = {
            "lo": support["lo"].round(4).tolist(),
            "hi": support["hi"].round(4).tolist(),
            "z": round(support["z"], 4),
        }
    plain = []
    printed = []
    for tile in ordered:
        interior = tile["face"][2:-2, 2:-2].reshape(-1, 3)
        pixels = interior[np.isfinite(interior).all(axis=1)]
        # A plain back can have nonzero RGB spread from its colour and illumination.
        colours = len(np.unique(pixels.astype(int) // 16, axis=0))
        if colours <= 5 and float(pixels.std(axis=0).mean()) < 9:
            plain.append({"source": tile["p"].round(4).tolist(), "interiorColors": colours})
        else:
            printed.append(tile)
    out["plainFaces"] = plain
    ordered = printed
    if not ordered:
        return out | {
            "status": "need_faces" if plain else "need_tiles",
            "hint": "Turn a plain face over and inspect again."
            if plain
            else "Reference retained. Uncover and observe the tiles.",
        }, retained
    cells = [
        reference["face"][r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16]
        for r in range(side)
        for c in range(side)
    ]
    scores = np.array(
        [[[_score(np.rot90(t["face"], k), cell) for k in range(4)] for cell in cells] for t in ordered]
    )
    rows, cols = linear_sum_assignment(-scores.max(axis=2))
    for i, j in zip(rows, cols):
        k = int(scores[i, j].argmax())
        score = float(scores[i, j, k])
        alternatives = scores[i].copy()
        alternatives[j, k] = -np.inf
        out["tiles"].append(
            {
                "row": int(j // side),
                "col": int(j % side),
                "source": np.round(ordered[i]["p"], 4).tolist(),
                "turnDeg": round((90 * k - math.degrees(ordered[i]["yaw"]) + 180) % 360 - 180, 2),
                "score": round(score, 3),
                "margin": round(score - float(alternatives.max()), 3),
            }
        )
    out["tiles"].sort(key=lambda t: (t["row"], t["col"]))
    return out | {"status": "matched"}, retained
