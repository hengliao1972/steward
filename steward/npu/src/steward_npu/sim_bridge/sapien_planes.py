"""Material and depth ties for the optional SAPIEN 3 raster path."""

from pathlib import Path

import numpy as np


# Empirical linear-light coverage for coincident overlays, not file opacity.
_OVERLAY_COVERAGE = 13 / 16


def planar_rows(vertices, faces, model, offset):
    """Recover source coordinates before the FP32 weld and retain the draw transform."""
    points = vertices[faces]
    ids = np.flatnonzero((np.ptp(points, axis=1) < 1e-8).any(axis=1))
    if not len(ids):
        return []
    local = (points[ids] - model[:3, 3]) @ np.linalg.inv(model[:3, :3]).T
    matrices = np.broadcast_to(model.astype(np.float32), (len(ids), 4, 4))
    return [((ids + offset).astype(np.int32), local.astype(np.float32), matrices)]


def _source_draw(ids, points, fields):
    """A triangle subset can share a draw only when its local transforms agree."""
    if fields is not None and "plane_ids" in fields:
        keys = fields["plane_ids"]
        rows = np.searchsorted(keys, ids)
        if (rows < len(keys)).all() and np.array_equal(keys[rows], ids):
            matrices = fields["plane_models"][rows]
            if np.all(matrices == matrices[0]):
                return ids, points, (fields["plane_xyz"][rows], matrices[0])
    return ids, points, None


def _draw_positions(points, model, pose, camera):
    pose = pose.astype(np.float32)
    camera = camera.astype(np.float32)
    if model is not None:
        pose = pose @ model
    mv = np.linalg.inv(camera) @ pose
    return points.astype(np.float32, copy=False) @ mv[:3, :3].T + mv[:3, 3]


def _clip_near(ids, xyz, near):
    """Clip the two competing surfaces independently. Keep draw IDs on fan triangles."""
    if xyz[..., 2].min() >= near:
        return ids, xyz
    faces, keys = [], []
    for key, tri in zip(ids, xyz):
        polygon = []
        prev = tri[-1]
        for point in tri:
            if (prev[2] < near) != (point[2] < near):
                a, b = (prev, point) if prev[2] < near else (point, prev)
                if b[2] > near:
                    vertex = a + (b - a) * ((near - a[2]) / (b[2] - a[2]))
                    vertex[2] = near
                    polygon.append(vertex)
            if point[2] >= near:
                polygon.append(point)
            prev = point
        for i in range(1, len(polygon) - 1):
            faces.append([polygon[0], polygon[i], polygon[i + 1]])
            keys.append(key)
    return np.asarray(keys, dtype=ids.dtype), np.asarray(faces, dtype=xyz.dtype).reshape(-1, 3, 3)


def _decal_sheet(xyz, normal, uv, base, tb, ids, tex, new_slot, full=None):
    """Extend an affine RGBA decal over its uniform coplanar backing."""

    points = xyz[ids]
    axis = int(np.ptp(points.reshape(-1, 3), axis=0).argmin())
    plane = points[0, 0, axis]
    if np.max(np.abs(points[:, :, axis] - plane)) > 1e-8:
        return None
    direction = normal[ids[0], 0, axis]
    if abs(direction) < .999 or not np.allclose(normal[ids], normal[ids[0], 0], atol=1e-5):
        return None
    at_plane = np.max(np.abs(xyz[:, :, axis] - plane), axis=1) <= 1e-8
    support = np.flatnonzero(at_plane & (tb < 0) & ((normal[:, :, axis] * direction) > .999).all(1))
    if not len(support) or not np.allclose(base[support], base[support[0]]):
        return None

    xy = np.delete(xyz, axis, axis=2)
    local = xy[ids].reshape(-1, 2).astype(np.float64)
    coords = uv[ids].reshape(-1, 2)
    if len(np.unique(coords, axis=0)) != 4 or not np.isin(coords, (0., 1.)).all():
        return None
    design = np.column_stack((local, np.ones(len(local))))
    transform, _, rank, _ = np.linalg.lstsq(design, coords, rcond=None)
    if rank != 3 or not np.allclose(design @ transform, coords, atol=1e-5):
        return None
    # Preserve a border of opaque substrate around the periodic sampler.
    faces = np.r_[ids, support]
    mapped = xy[faces] @ transform[:2] + transform[2]
    lo = np.floor(mapped.min((0, 1)) - .01).astype(int)
    hi = np.ceil(mapped.max((0, 1)) + .01).astype(int)
    w, h = tex.size
    width, height = (hi - lo) * (w, h)
    if min(width, height) <= 0 or int(width) * int(height) > 4194304:
        return None
    bg = base[support[0]].clip(0, 1)
    srgb = np.where(bg <= .0031308, bg * 12.92, 1.055 * np.power(bg, 1 / 2.4) - .055)
    sheet = np.empty((height, width, 3), dtype=np.uint8)
    sheet[:] = np.rint(255 * srgb).astype(np.uint8)
    x, y = -lo * (w, h)
    mask = np.asarray(tex.getchannel("A")) > 0
    # The native depth tie can expose either surface. Use partial coverage only
    # for unresolved overlaps, retaining true alpha holes and opaque borders.
    rgb = np.asarray(tex.convert("RGB"))
    if full is not None:
        opaque = sheet.copy()
        opaque[y:y + h, x:x + w][mask] = rgb[mask]
        full.append(opaque)
    pixels = _coverage_mix(rgb, bg, _OVERLAY_COVERAGE)
    sheet[y:y + h, x:x + w][mask] = pixels[mask]
    uv[faces] = (mapped - lo) / (hi - lo)
    tb[faces] = new_slot
    return sheet


def apply_decals(geometry, entities, textures, tb, uv, base, cn, source, records=None, fields=None, aliases=None):
    """Restrict coplanar projection to small rigid parts with file-backed sRGB decals."""
    from PIL import Image

    def compatible(indices):
        if fields is None:
            return False
        for name in ("rough", "metal", "spec", "emis", "tr", "tm", "tn", "te"):
            data = fields[name][indices]
            if not np.all(data == data[0]):
                return False
            if name in ("tr", "tm", "tn", "te") and np.any(data >= 0):
                return False
        return True

    v, f = geometry
    extra = {}
    offset = 0
    for owner, obj in enumerate(entities):
        stop = offset + obj["tris"]
        sl = slice(offset, stop)
        offset = stop
        if obj["tris"] > 65536 or obj.get("opacity", 1) != 1:
            continue
        slots = tb[sl]
        originals = np.unique(slots[slots >= 0])
        if not len(originals):
            continue
        if obj["tris"] <= 8192:
            _overlap_images(v[f[sl]], slots, uv[sl].reshape(-1, 3, 2), base[sl],
                            cn[sl].reshape(-1, 3, 3), textures, source, extra, records, owner, sl.start, compatible, fields, aliases, len(f))
        if not (slots < 0).any():
            continue
        for slot in originals:
            meta = textures[slot]
            path = meta.get("file")
            if not path or not meta.get("srgb") or not str(path).lower().endswith(".png"):
                continue
            indices = np.flatnonzero(slots == slot)
            if not 2 <= len(indices) <= 128 or not Path(path).is_file():
                continue
            with Image.open(path) as tex:
                if "A" not in tex.getbands() or tex.getchannel("A").getextrema() != (0, 255):
                    continue
                xyz = v[f[sl]]
                normals = cn[sl].reshape(-1, 3, 3)
                # A single material can appear on multiple planes and opposite windings.
                n = normals[indices, 0]
                h = np.sum(n * xyz[indices, 0], axis=-1)
                _, groups = np.unique(np.column_stack((n, h)).round(7), axis=0, return_inverse=True)
                for group in np.unique(groups):
                    ids = indices[groups.ravel() == group]
                    full = [] if aliases is not None else None
                    sheet = _decal_sheet(
                        xyz, normals, uv[sl].reshape(-1, 3, 2), base[sl], slots, ids,
                        tex, len(textures), full)
                    if sheet is not None:
                        support = np.setdiff1d(np.flatnonzero(slots == len(textures)), ids)
                        if (records is not None and 0 < len(support) <= 64 and ids.min() > support.max()
                                and compatible(np.r_[support, ids] + sl.start)):
                            # The backing carries a weaker copy when the patch loses the D32 tie.
                            variant = ()
                            if aliases is not None:
                                start = len(f) + sum(len(v[0]) for v in aliases)
                                variant = (start,)
                                aliases.append((ids + sl.start, len(textures)))
                                aliases.append((support + sl.start, -1))
                                extra[f"tex_{len(textures)}"] = full[0]
                                textures.append(dict(shape=list(full[0].shape), mips=1, srgb=True))
                                slots[support] = len(textures)
                            records.append(("decal", owner,
                                            _source_draw(ids + sl.start, xyz[ids], fields),
                                            _source_draw(support + sl.start, xyz[support], fields), *variant))
                            weak = _coverage_mix(sheet, base[sl][support[0]], 11 / 13)
                            extra[f"tex_{len(textures)}"] = weak
                            textures.append(dict(shape=list(weak.shape), mips=1, srgb=True))
                            slots[ids] = len(textures)
                        extra[f"tex_{len(textures)}"] = sheet
                        textures.append(dict(shape=list(sheet.shape), mips=1, srgb=True))
    return extra


def contact_planes(pack, entities, fields=None):
    """Small planar patches potentially competing with a box behind transparent geometry."""
    supports, patches = [], []
    offset = 0
    for owner, obj in enumerate(entities):
        start = offset
        offset += obj["tris"]
        if obj["opacity"] < 1 or not 2 <= obj["tris"] <= 8192:
            continue
        is_box = obj.get("vis_types") == ["RenderShapeBox"]
        if not is_box and obj.get("kind") != "link":
            continue
        tri = pack["V"][pack["F"][start:offset]]
        for axis in range(3):
            h = tri[..., axis]
            for sign in (-1, 1):
                bound = h.max() if sign > 0 else h.min()
                ids = np.flatnonzero((np.abs(h - bound) < 1e-7).all(1))
                if not len(ids):
                    continue
                points = tri[ids].astype(np.float64)
                n = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                keep = n[:, axis] * (sign if is_box else -sign) > 1e-10
                if (is_box and keep.sum() == 2) or (not is_box and 4 <= keep.sum() <= 64):
                    record = (owner, *_source_draw(ids[keep] + start, points[keep], fields))
                    (supports if is_box else patches).append(record)
    return (supports, patches) if supports and patches else ()


def _project(record, poses, view):
    owner, ids, points = record[:3]
    pose = poses[owner]
    camera = view.world_from_camera
    p = (points @ pose[:3, :3].T + pose[:3, 3] - camera[:3, 3]) @ camera[:3, :3]
    if p[..., 2].min() <= view.near:
        return None
    fx, fy, cx, cy = view.intrinsics
    screen = p[..., :2] / p[..., 2:] * [fx, fy] + [cx, cy]
    return ids, screen, p[..., 2]


def _weights(screen):
    a, b = screen[:, 1] - screen[:, 0], screen[:, 2] - screen[:, 0]
    if np.any(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] >= -1e-6):
        return None
    return np.linalg.inv(np.concatenate((screen, np.ones_like(screen[:, :, :1])), axis=2))


def _window_depth(depth, near, far):
    """FP32 clip transform and reciprocal at the vertex, before screen interpolation."""
    z = depth.astype(np.float32)
    clip = _clip_z(z, near, far)
    return clip * np.reciprocal(z)


def _prepare_tie(support, patch, view, device, draws=None):
    import torch

    support_ids, uv, z = support
    ids, xy, depths = patch
    # Retain silhouettes, unrelated occluders and the original front surface.
    l, t = np.maximum(0, np.floor(xy.min((0, 1)))).astype(int)
    r, b = np.minimum([view.width, view.height], np.ceil(xy.max((0, 1)))).astype(int)
    if l >= r or t >= b or (r - l) * (b - t) * len(ids) > 2000000:
        return
    body, ground = _weights(xy), _weights(uv)
    if body is None or ground is None:
        return
    base = _window_depth(z, view.near, view.far)
    if base.min() <= 0 or base.max() >= 1:
        return
    window = _window_depth(depths, view.near, view.far)
    # Evaluate relative to the support to preserve sub-ULP plane gradients.
    delta = (window - base.flat[0]) / np.spacing(base.flat[0])
    oblique = np.ptp(base) != 0
    if oblique:
        # At long ranges a single depth increment exceeds the contact gap.
        # Keep the geometric ordering if neither plane can be resolved reliably.
        planes = _oblique_depth(ground, z, view)
        at_patch = (xy - .5) @ planes[:, :2].mean(0) + planes[:, 2].mean()
        if np.max(np.abs(window - at_patch)) < 2 * np.spacing(base.flat[0]):
            return
    elif np.abs(delta).max() > 2:
        return
    # Prepare only the bounded tie candidates. Keep visibility, ownership and
    # all material lookups on device, without reading the framebuffer back.
    x = np.arange(l, r, dtype=np.float32)
    y = np.arange(t, b, dtype=np.float32)[:, None]

    def evaluate(coeff, center=False):
        a, b, c = coeff.astype(np.float32).T[:, :, None, None]
        if center:
            return a * (x + .5) + b * (y + .5) + c
        return a * x + b * y + c

    weights = np.concatenate((body, ground))
    inside = np.ones((len(weights), b - t, r - l), dtype=bool)
    for axis in range(3):
        inside &= evaluate(weights[:, :, axis], True) >= 0
    first = np.where(inside[:-2], ids.astype(np.int32)[:, None, None], -1).max(0)
    second = np.where(inside[-2:], support_ids.astype(np.int32)[:, None, None], -1).max(0)
    exact = None
    if oblique and draws is not None:
        support_z, patch_z = (_draw_depth(c, view, x, y) for c in draws)
        if support_z is not None and patch_z is not None:
            first[(support_z >= 1) | (patch_z >= 1)] = -1
            exact = patch_z <= support_z
    if exact is not None:
        win = exact
        oblique = False
    elif oblique:
        a = view.far / (view.far - view.near)
        zz = np.concatenate((depths, z))
        planes = np.einsum("nij,nj->ni", weights, a - a * view.near / zz)
        projected = evaluate((planes - planes[-1]) / np.spacing(base.flat[0]), True)
        backing = np.where(inside[-2:], projected[-2:], np.inf).min(0)
        estimate = ((projected[:-2] <= backing + 1.) & inside[:-2]).any(0)
        values = evaluate(_oblique_depth(weights, zz, view))
        support_z = np.where(inside[-2:], values[-2:], 1.).min(0)
        win = ((values[:-2] <= support_z) & inside[:-2]).any(0)
    else:
        slopes = np.einsum("nij,nj->ni", body, delta)
        slopes[:, 2] = np.rint(slopes[:, 2] + .5 * (slopes[:, 0] + slopes[:, 1]))
        dx, dy, dz = slopes.astype(np.float32).T[:, :, None, None]
        win = ((np.rint(dx * x) + np.rint(dy * y) + dz <= 0) & inside[:-2]).any(0)
    target = np.where(win, first, second)
    data = [first, second, np.where((first >= 0) & (second >= 0), target, -1)]
    if oblique:
        data.append(np.where(estimate != win, np.where(estimate, first, second), 2147483647))
    return torch.as_tensor(np.stack(data), device=device), l, t, r, b


def _apply_tie(payload, l, t, r, b, tid, visible):
    import torch

    original = tid[t:b, l:r]
    valid = visible[t:b, l:r] & (payload[2] >= 0) & ((original == payload[0]) | (original == payload[1]))
    original.copy_(torch.where(valid, payload[2], original))
    if len(payload) == 4:
        return slice(t, b), slice(l, r), torch.where(valid, payload[3], 2147483647)


def _oblique_depth(weights, depth, view):
    """FP32 depth plane through projected vertices, referenced to the first pixel center."""
    z = depth.astype(np.float32)
    a = np.float32(view.far / (view.far - view.near))
    b = np.float32(view.near * view.far / (view.far - view.near))
    window = (a * z - b) / z
    coeff = np.einsum("nij,nj->ni", weights, window)
    coeff[:, 2] += .5 * (coeff[:, 0] + coeff[:, 1])
    return coeff.astype(np.float32)


def _contact_pairs(contacts, poses):
    """Find almost touching parallel patches once per frame, in world space."""
    def planes(recs):
        for record in recs:
            owner, ids, points = record[:3]
            pose = poses[owner]
            world = points @ pose[:3, :3].T + pose[:3, 3]
            yield record, world

    supports, patches = contacts
    moving = list(planes(patches))
    for support, tri in planes(supports):
        a, b, c = tri[0]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length <= 1e-10:
            continue
        normal /= length
        for patch, points in moving:
            if patch[0] == support[0]:
                continue
            # Only resolve micrometre-scale surface contacts, never separated objects.
            distances = (points - a) @ normal
            if np.max(np.abs(distances)) <= 1e-5:
                yield support, patch


def _view_key(view):
    q = getattr(view, "q_ros", None)
    return (view.width, view.height, tuple(view.intrinsics), view.near, view.far,
            view.world_from_camera.tobytes(), None if q is None else np.asarray(q).tobytes())


def _contact_payload(rec, patch, frame, view, raw_poses, device):
    support = _project(rec, frame.poses, view)
    other = _project(patch, frame.poses, view)
    if support is None or other is None:
        return None
    draws = None
    if (raw_poses is not None and len(rec) > 3 and len(patch) > 3
            and rec[3] is not None and patch[3] is not None):
        eye = _draw_view(view)
        if eye is not None:
            draws = [_draw_project(*r[3], raw_poses[r[0]], eye, view) for r in (rec, patch)]
    return _prepare_tie(support, other, view, device, draws)


def resolve_contacts(contacts, frame, active, ids, visible, raw_poses=None, cache=None):
    """Reuse only projected planes. Always recheck live visibility and face ownership."""
    alternate = []
    for rec, patch in _contact_pairs(contacts, frame.poses):
        owners = [rec[0], patch[0]]
        state = (frame.poses[owners].tobytes(), None if raw_poses is None else np.asarray(raw_poses)[owners].tobytes())
        for row, camera in enumerate(active):
            view = frame.views[camera]
            if not view.far or not view.near or view.far <= view.near:
                continue
            key = (id(rec), id(patch), state, _view_key(view), ids.device)
            if cache is not None and key in cache:
                payload = cache[key]
            else:
                payload = _contact_payload(rec, patch, frame, view, raw_poses, ids.device)
                if cache is not None:
                    if len(cache) >= 16:
                        del cache[next(iter(cache))]
                    cache[key] = payload
            if payload is not None:
                sample = _apply_tie(*payload, ids[row], visible[row])
                if sample is not None:
                    alternate.append((row, *sample))
    return alternate


def transparent_bounds(pack, spans):
    """Conservative local AABBs for homogeneous transparent triangle runs."""
    boxes = []
    for _, lo, hi, _ in spans:
        xyz = pack["V"][pack["F"][lo:hi]].reshape(-1, 3)
        low, high = xyz.min(0), xyz.max(0)
        boxes.append(np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T)
    return np.asarray(boxes, dtype=np.float64)


def visible_runs(bounds, spans, frame):
    """Keep a run whenever a view could see part of the transformed box."""
    poses = frame.poses[[s[0] for s in spans]]
    world = bounds @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
    keep = np.zeros(len(bounds), dtype=bool)
    for view in frame.views:
        cam = view.world_from_camera
        xyz = (world - cam[:3, 3]) @ cam[:3, :3]
        x, y, z = xyz.transpose(2, 0, 1)
        fx, fy, cx, cy = view.intrinsics
        reject = ((z.max(1) < (view.near or 0) - .0001)
                  | ((cx + 2) * z + fx * x < -.1).all(1)
                  | ((view.width + 2 - cx) * z - fx * x < -.1).all(1)
                  | ((cy + 2) * z + fy * y < -.1).all(1)
                  | ((view.height + 2 - cy) * z - fy * y < -.1).all(1))
        keep |= ~reject
    return [run for run, active in zip(spans, keep) if active]


def _coverage_mix(rgb, substrate, coverage):
    """Combine two unresolved coplanar surfaces in linear color space."""
    color = rgb.astype(np.float32) / 255.
    linear = np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055) ** 2.4)
    mixed = linear * coverage + substrate * (1 - coverage)
    srgb = np.where(mixed <= .0031308, mixed * 12.92, 1.055 * mixed ** (1 / 2.4) - .055)
    return np.rint(255 * np.clip(srgb, 0, 1)).astype(np.uint8)


def _overlap_images(xyz, tb, uv, base, cn, textures, source, extra, records=None, owner=0, start=0,
                    compatible=None, fields=None, aliases=None, total=0):
    """Isolate exactly repeated textured faces with a coincident flat-colored substrate."""
    for slot in np.unique(tb[tb >= 0]):
        meta = textures[slot]
        if not meta.get("srgb", True) or meta.get("mips") != 1 or not meta.get("file"):
            continue
        if Path(meta["file"]).suffix.lower() not in (".jpg", ".jpeg"):
            continue
        indices = np.flatnonzero(tb == slot)
        if not 2 <= len(indices) <= 8192:
            continue
        plain = (base[indices] == 1).all(1)
        if plain.all() or not plain.any():
            continue
        key = np.ascontiguousarray(xyz[indices], dtype=np.float32).reshape(-1, 3)
        _, labels = np.unique(key.view("V12"), return_inverse=True)
        labels = labels.reshape(-1, 3)
        order = (labels.argmin(1)[:, None] + np.arange(3)) % 3
        faces = np.take_along_axis(labels, order, 1)
        _, groups, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
        groups = groups.ravel()
        pair = np.full((len(counts), 2), -1, int)
        pair[groups, plain.astype(int)] = np.arange(len(indices))
        pair = pair[(counts == 2) & (pair >= 0).all(1)]
        if not len(pair):
            continue
        a, b = pair.T

        def aligned(data, which):
            return data[indices[which, None], order[which]]

        same = ((aligned(uv, a) == aligned(uv, b)).all((1, 2))
                & (np.abs(aligned(cn, a) - aligned(cn, b)) < 1e-4).all((1, 2)))
        pair = pair[same]
        if not len(pair):
            continue
        backing = base[indices[pair[:, 0]]]
        if not np.allclose(backing, backing[0]) or not np.all((0 <= backing[0]) & (backing[0] <= 1)):
            continue
        rgb = source[f"tex_{slot}"]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size > 3 * 1024 * 1024:
            continue
        coverage = _OVERLAY_COVERAGE
        if records is not None:
            cyclic = order[pair[:, 0], 0] != order[pair[:, 1], 0]
            matched = indices[pair[cyclic]]
            if (len(matched) and np.ptp(matched) <= 8192 and compatible is not None
                    and compatible(matched.ravel() + start)):
                points = xyz[matched[:, 0]].astype(float)
                norm = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                length = np.linalg.norm(norm, axis=1)
                if length.min() > 1e-12:
                    pair_ids = matched + start
                    draw = _source_draw(pair_ids.ravel(), None, fields)[2]
                    variant = ()
                    if draw is not None and aliases is not None:
                        # Alias numbering uses the complete face table.
                        variant = (draw, total + sum(len(v[0]) for v in aliases), {})
                        aliases.append((pair_ids[:, 0], -1))
                        aliases.append((pair_ids[:, 1], slot))
                    records.append(("rim", owner, pair_ids, points.mean(1), norm / length[:, None], *variant))
                    coverage = 7 / 16
                    strong = _coverage_mix(rgb, backing[0], 7 / 8)
                    tb[matched[:, 1]] = len(textures)
                    extra[f"tex_{len(textures)}"] = strong
                    textures.append(dict(shape=list(strong.shape), mips=1, srgb=True))
        image = _coverage_mix(rgb, backing[0], coverage)
        affected = matched[:, 0] if coverage != _OVERLAY_COVERAGE else indices[pair[:, 0]]
        tb[affected] = len(textures)
        extra[f"tex_{len(textures)}"] = image
        textures.append(dict(shape=list(image.shape), mips=1, srgb=True))


def _decal_depth(ids, xy, z, view):
    """D32 derivatives relative to the first pixel center, with vertex reciprocal rounding."""
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    keep = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < -1e-6
    if not keep.any():
        return None
    xy = xy[keep] - .5
    inverse = np.linalg.inv(np.concatenate((xy, np.ones_like(xy[..., :1])), axis=2))
    coeff = np.einsum("nij,nj->ni", inverse, _window_depth(z[keep], view.near, view.far))
    return ids[keep], inverse.transpose(0, 2, 1), coeff


def _draw_rotation(quaternion):
    """Match the single-rounded multiply-add terms of the FP32 draw rotation."""
    f = np.float32
    w, x, y, z = np.asarray(quaternion, dtype=f)

    def term(a, b, c, d):
        return 2 * f(float(a) * float(b) + float(c * d))

    return np.array([
        [1 - 2 * (y * y + z * z), term(x, y, -w, z), term(x, z, w, y)],
        [term(x, y, w, z), 1 - term(x, x, z, z), term(y, z, -w, x)],
        [term(x, z, -w, y), term(y, z, w, x), 1 - term(x, x, y, y)],
    ], dtype=f)


def _pitch_view(camera):
    """Recover a level rig's pitch when the supplied matrix lost quaternion precision."""
    gl = camera[:3, :3] * np.array([1, -1, -1], dtype=np.float32)
    if not (np.array_equal(gl[0], [1, 0, 0]) and np.array_equal(gl[:, 0], [1, 0, 0])):
        return None
    cs = np.round(gl[1:, 1:].astype(float), 6)
    if np.max(np.abs(cs - gl[1:, 1:])) > np.finfo(np.float32).eps or abs(np.linalg.det(cs) - 1) > 1e-8:
        return None
    w, x = np.sqrt(np.maximum(0, np.array([1 + cs[0, 0], 1 - cs[0, 0]], dtype=np.float32) * .5))
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = _draw_rotation([w, np.copysign(x, cs[1, 0]), 0, 0]).T
    view[1:3] *= -1
    view[:3, 3] = -view[:3, :3] @ camera[:3, 3]
    return view


def _draw_view(view):
    """Reproduce the FP32 ROS-to-GL quaternion product and affine inverse."""
    camera = view.world_from_camera.astype(np.float32)
    pitch = _pitch_view(camera)
    q = getattr(view, "q_ros", None)
    if pitch is not None or q is None:
        return pitch
    w, x, y, z = np.asarray(q, dtype=np.float32) * np.float32(.5)
    rotation = _draw_rotation([w - x + y + z, w + x - y + z, -w + y + z + x, -w + z - x - y])
    # A stale pose must not override the raster camera supplied by the caller.
    if not np.allclose(rotation, camera[:3, :3] * [1, -1, -1], rtol=0, atol=2e-6):
        return None

    def dot(a, b):
        ab = (a[..., 0].astype(float) * b[0] + a[..., 1] * b[1]).astype(np.float32)
        return (a[..., 2].astype(float) * b[2] + ab).astype(np.float32)

    # The affine inverse expands along the first row. Round the subtracted
    # product before the fused multiply-subtract, then apply the checkerboard.
    a, b = rotation[[1, 0, 0]], rotation[[2, 2, 1]]
    minors = (a[:, [1, 0, 0]].astype(float) * b[:, [2, 2, 1]]
              - a[:, [2, 2, 1]] * b[:, [1, 0, 0]]).astype(np.float32)
    minors[1] *= -1
    minors[:, 1] *= -1
    eye = np.eye(4, dtype=np.float32)
    eye[:3, :3] = minors.T * np.reciprocal(dot(minors[0], rotation[0]))
    eye[1:3] *= -1
    eye[:3, 3] = -dot(eye[:3, :3], camera[:3, 3])
    return eye


def _draw_project(vertices, model, pose, eye, view):
    """Compose rigid transforms before applying the vertex shader's FP32 dot order."""
    obj = np.eye(4, dtype=np.float32)
    obj[:3, :3] = _draw_rotation(pose[3:])
    obj[:3, 3] = pose[:3]
    # Keep the translation in the same fused order as the affine inverse.
    local = model[:3, 3]
    rot = obj[:3, :3]
    xy = (rot[:, 0].astype(float) * local[0] + rot[:, 1] * local[1]).astype(np.float32)
    offset = (rot[:, 2].astype(float) * local[2] + xy).astype(np.float32)
    obj = obj @ model
    obj[:3, 3] = offset + pose[:3]
    mv = (eye[:, 3:] * obj[3] + eye[:, 2:3] * obj[2]) + eye[:, 1:2] * obj[1] + eye[:, :1] * obj[0]
    xyz = ((mv[:3, 3] + vertices[..., 2:] * mv[:3, 2]) + vertices[..., 1:2] * mv[:3, 1]
           + vertices[..., :1] * mv[:3, 0])
    half = np.array([view.width, view.height], dtype=np.float32) * .5
    focal, center = np.asarray(view.intrinsics, dtype=np.float32).reshape(2, 2)
    z = xyz[..., 2:]
    clip = np.concatenate((xyz[..., :2] * (focal / half) + z * (center / half - 1),
                           _clip_z(z, view.near, view.far), z), axis=2)
    return clip


def _clip_z(z, near, far):
    return np.float32(far / (far - near)) * z - np.float32(near * far / (far - near))


def _window_faces(clip, view):
    """Clip the draw in homogeneous coordinates and keep its original triangle index."""
    half = np.array([view.width, view.height], dtype=np.float32) * .5
    # Unclipped vertices use a fused viewport transform. Intersections go
    # through the scalar viewport path with a rounded product.
    if (np.all(np.abs(clip[..., :2]) <= clip[..., 3:]) and np.all(clip[..., 2] >= 0)
            and np.all(clip[..., 2] <= clip[..., 3])):
        ndc = clip[..., :3] * np.reciprocal(clip[..., 3:])
        xy = (ndc[..., :2].astype(float) * half + half).astype(np.float32)
        return np.arange(len(clip)), xy, ndc[..., 2]
    inside = ((np.abs(clip[..., :2]) <= clip[..., 3:]).all((1, 2))
              & (clip[..., 2] >= 0).all(1) & (clip[..., 2] <= clip[..., 3]).all(1))
    triangles, indices = [], []
    for index, triangle in enumerate(clip):
        if inside[index]:
            triangles.append(triangle)
            indices.append(index)
            continue
        polygon = list(triangle)
        for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
            if not polygon:
                break
            out = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                da = a[2] if axis == 2 and sign == 1 else a[3] + np.float32(sign) * a[axis]
                db = b[2] if axis == 2 and sign == 1 else b[3] + np.float32(sign) * b[axis]
                if da >= 0:
                    out.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    if abs(da) > abs(db):
                        a, b, da, db = b, a, db, da
                    out.append(a + (b - a) * (da / (da - db)))
            polygon = out
        for i in range(2, len(polygon)):
            triangles.append((polygon[0], polygon[i - 1], polygon[i]))
            indices.append(index)
    if not triangles:
        return None
    pts = np.asarray(triangles)
    ndc = pts[..., :3] * np.reciprocal(pts[..., 3:])
    ids = np.asarray(indices)
    xy = ndc[..., :2] * half + half
    direct = inside[ids]
    xy[direct] = ndc[direct, :, :2].astype(float) * half + half
    return ids, xy, ndc[..., 2]


def _draw_depth(clip, view, x, y, start=None):
    faces = _window_faces(clip, view)
    if faces is None:
        return None
    indices, xy, depth = faces
    p = xy - .5
    a, b, c = p.transpose(1, 2, 0)
    u, v = b - a
    h, k = c - a
    area = u * k - v * h
    keep = area < -1e-6
    if not keep.all():
        if not keep.any():
            return None
        indices, p, depth, area = indices[keep], p[keep], depth[keep], area[keep]
        a, u, v, h, k = a[:, keep], u[keep], v[keep], h[keep], k[keep]
    inv = 1 / area
    e, f = depth[:, 1] - depth[:, 0], depth[:, 2] - depth[:, 0]
    dx = e * (k * inv) - f * (v * inv)
    dy = f * (u * inv) - e * (h * inv)
    origin = depth[:, 0] - (dx * a[0] + dy * a[1])
    weights = np.linalg.inv(np.concatenate((p.astype(float), np.ones_like(depth[..., None])), 2))
    inside = np.ones((len(p), len(y), len(x)), dtype=bool)
    for edge in weights.transpose(2, 1, 0):
        ax, ay, bias = edge.astype(np.float32)[:, :, None, None]
        inside &= ax * x + ay * y + bias >= 0
    # Emulate two successive FP32 FMAs without a dependence on host BLAS.
    row = (dx[:, None, None].astype(float) * x + origin[:, None, None]).astype(np.float32)
    values = (dy[:, None, None].astype(float) * y + row).astype(np.float32)
    z = np.where(inside, values, 1.)
    nearest = z.min(0)
    if start is None:
        return nearest
    return nearest, (start + indices[z.argmin(0)]).astype(np.int32)


def _select_decal(record, poses, view, image, raw_poses=None):
    """Select the material of a coincident sheet inside the overlap only."""
    import torch

    _, owner, front, back, *aliases = record
    if not view.near or not view.far or view.far <= view.near:
        return

    pose = poses[owner].astype(np.float32)
    camera = view.world_from_camera.astype(np.float32)
    rotation = camera[:3, :3].T
    translation = rotation @ pose[:3, 3] - rotation @ camera[:3, 3]

    def local(group):
        return group[1].astype(np.float32) @ (rotation @ pose[:3, :3]).T + translation

    positions = local(front), local(back)
    clipped = min(xyz[..., 2].min() for xyz in positions) < view.near

    eye = None if raw_poses is None else _draw_view(view)

    draws = []

    def project(group, xyz):
        ids, _, *source = group
        if eye is not None and source and source[0] is not None:
            clip = _draw_project(*source[0], raw_poses[owner], eye, view)
            draws.append(clip)
        if eye is not None and source and source[0] is not None and not clipped:
            half = np.array([view.width, view.height], dtype=np.float32) * .5
            xy = (clip[..., :2] * np.reciprocal(clip[..., 3:])).astype(float) * half + half
            return ids, xy.astype(np.float32).astype(float), clip[..., 3]
        if clipped and source and source[0] is not None:
            # Near-plane intersections magnify the welding error of a separate draw.
            vertices, model = source[0]
            xyz = _draw_positions(vertices, model, pose, camera)
        ids, xyz = _clip_near(ids, xyz, np.float32(view.near))
        if not len(ids):
            return None
        fx, fy, cx, cy = view.intrinsics
        xy = xyz[..., :2] / xyz[..., 2:] * [fx, fy] + [cx, cy]
        return ids, xy, xyz[..., 2]

    a = project(front, positions[0])
    b = project(back, positions[1])
    if a is None or b is None:
        return
    left, top = np.maximum(0, np.floor(a[1].min((0, 1)))).astype(int)
    right, bottom = np.minimum([view.width, view.height], np.ceil(a[1].max((0, 1)))).astype(int)
    if right <= left or bottom <= top:
        return
    fg = _decal_depth(*a, view)
    bg = _decal_depth(*b, view)
    if fg is None or bg is None:
        return
    n = len(fg[0])
    if (right - left) * (bottom - top) * (n + len(bg[0])) > 1000000:
        return
    dest = image[top:bottom, left:right]
    ids, weights, planes = (np.concatenate(pair) for pair in zip(fg, bg))
    keys = torch.as_tensor(ids.astype(np.int32), device=image.device)[:, None, None]
    if aliases and len(draws) == 2:
        xx = np.arange(left, right, dtype=np.float32)
        yy = np.arange(top, bottom, dtype=np.float32)[:, None]
        patch = _draw_depth(draws[0], view, xx, yy, aliases[0])
        backing = _draw_depth(draws[1], view, xx, yy, aliases[0] + len(front[0]))
        if patch is not None and backing is not None:
            selected = np.where(patch[0] <= backing[0], patch[1], backing[1])
            selected[np.minimum(patch[0], backing[0]) >= 1.] = -1
            target = torch.as_tensor(selected, device=image.device)
            valid = (target >= 0) & (dest == keys).any(0)
            dest.copy_(torch.where(valid, target, dest))
            return
    data = torch.as_tensor(np.concatenate((weights, planes[:, None]), 1).astype(np.float32), device=image.device)
    x = torch.arange(int(left), int(right), dtype=torch.float32, device=image.device)
    y = torch.arange(int(top), int(bottom), dtype=torch.float32, device=image.device)
    if eye is not None:
        values = ((data[:, :, 2, None, None] + data[:, :, 1, None, None] * y[:, None])
                  + data[:, :, 0, None, None] * x)
    else:
        values = ((data[:, :, 2, None, None] + data[:, :, 0, None, None] * x)
                  + data[:, :, 1, None, None] * y[:, None])
    inside = (values[:, :3] >= 0).all(1)
    depth = torch.where(inside, values[:, 3], 2.)
    patch, support = depth[:n].amin(0), depth[n:].amin(0)
    valid = (patch < 1) & (support < 1) & ((dest == keys) & inside).any(0)
    chosen = torch.where(inside & (depth == torch.minimum(patch, support)), keys, -1).amax(0)
    dest.copy_(torch.where(valid, chosen, dest))


def _rim_window(draw, view, pose):
    """Resolve small clipped portions of cyclically reordered coplanar faces."""
    eye = _draw_view(view)
    if eye is None or not view.near or not view.far:
        return None
    vertices, model = draw
    clip = _draw_project(vertices, model, pose, eye, view).reshape(-1, 2, 3, 4)
    w = clip[:, 0, :, 3:]
    side = np.concatenate((clip[:, 0, :, :2], -clip[:, 0, :, :2]), axis=2)
    outside = side > w
    if not outside.any() or (w <= 0).any():
        return None
    keep = np.flatnonzero(~outside.all(1).any(1))
    if not len(keep):
        return None
    clip = clip[keep]
    size = np.array([view.width, view.height])
    xy = (clip[:, 0, :, :2] / clip[:, 0, :, 3:] + 1) * (.5 * size)
    l, t = np.maximum(0, np.floor(xy.min((0, 1)))).astype(int)
    r, b = np.minimum(size, np.ceil(xy.max((0, 1)))).astype(int)
    if r <= l or b <= t or (r - l) * (b - t) * len(keep) > 250000:
        return None
    x = np.arange(l, r, dtype=np.float32)
    y = np.arange(t, b, dtype=np.float32)[:, None]
    a, d = (_draw_depth(c, view, x, y, 0) for c in clip.transpose(1, 0, 2, 3))
    if a is None or d is None:
        return None
    valid = (a[1] == d[1]) & (np.maximum(a[0], d[0]) < 1)
    return (slice(t, b), slice(l, r)), keep[a[1]], d[0] <= a[0], valid


def _select_rim(record, poses, cameras, image, views=(), raw_poses=None):
    """At grazing incidence cyclically permuted copies have less stable depth ties."""
    import torch

    _, owner, pairs, centers, normals, *variant = record
    pose = poses[owner]
    eyes = (cameras[:, :3, 3] - pose[:3, 3]) @ pose[:3, :3]
    rays = eyes[:, None, :] - centers
    cos = np.abs((rays * normals).sum(-1)) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-8)
    lo, hi = int(pairs.min()), int(pairs.max())
    if hi - lo > 8192:
        return
    lut = np.full((len(cameras), hi - lo + 1), -1, dtype=np.int32)
    target = np.where(cos < .5, pairs[:, 0], pairs[:, 1])
    for side in pairs.T:
        lut[:, side - lo] = target
    index = (image.long() - lo).clamp(0, hi - lo)
    selected = torch.as_tensor(lut, device=image.device).gather(1, index.flatten(1)).reshape_as(image)
    valid = (image >= lo) & (image <= hi) & (selected >= 0)
    image.copy_(torch.where(valid, selected, image))
    if not variant or raw_poses is None:
        return
    draw, first, windows = variant
    pose = np.asarray(raw_poses[owner])
    for i, view in enumerate(views):
        key = (pose.tobytes(), _view_key(view), image.device)
        if key not in windows:
            if len(windows) >= 16:
                del windows[next(iter(windows))]
            region = _rim_window(draw, view, pose)
            windows[key] = None
            if region is not None:
                rect, row, plain, covered = region
                chosen = first + row + plain * len(pairs)
                values = np.stack((pairs[row, 0], pairs[row, 1], np.where(covered, chosen, -1)))
                windows[key] = rect, torch.as_tensor(values.astype(np.int32), device=image.device)
        if windows[key] is not None:
            rect, values = windows[key]
            dst = image[i].reshape(view.height, view.width)[rect]
            use = ((dst == values[0]) | (dst == values[1])) & (values[2] >= 0)
            dst.copy_(torch.where(use, values[2], dst))


def shading_faces(records, poses, cameras, views, ids, raw_poses=None):
    """Resolve only shader inputs. Keep depth, segmentation and the raster output immutable."""
    result = ids.clone()
    for record in records:
        if record[0] == "decal":
            for i, view in enumerate(views):
                _select_decal(record, poses, view, result[i].reshape(view.height, view.width), raw_poses)
        else:
            _select_rim(record, poses, cameras, result, views, raw_poses)
    return result
