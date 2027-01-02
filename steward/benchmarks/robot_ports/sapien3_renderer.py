"""Live SAPIEN 3 scene exporter and Ascend NPU T2/T3 renderer sidecar (ManiSkill3 & RoboTwin).

Exports visual geometry, UVs, vertex/face normals, PBR material factors/textures, and scene lights
from any live SAPIEN 3 ``sapien.Scene`` and serves:
  - ``npu_tex`` (T2): Ascend NPU textured clay via ``proxy2real_render.loaders.sapien`` (SAPIEN3)
  - ``t4``: fused PBR with embedded glTF roughness and metallic channel selection.
  - ``tex_lit`` (T3): Ascend NPU visibility + SAPIEN 3 PBR deferred lit shader (trilinear mip
    textures, roughness/metallic/normal maps, directional/point lights, GGX specular, gamma 1/2.2)
"""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import select
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid

import numpy as np

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _pmat(pose) -> np.ndarray:
    return np.asarray(pose.to_transformation_matrix(), np.float64)


def _texture_image(tex):
    """Extract uint8 RGB/single-channel texture array + metadata from a SAPIEN 3 RenderTexture."""
    fn = getattr(tex, "filename", None)
    srgb = bool(getattr(tex, "is_srgb", True))
    mips = int(getattr(tex, "mipmap_levels", 1) or 1)
    if fn and os.path.isfile(fn):
        from PIL import Image

        with Image.open(fn) as im:
            img = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
        return img, fn, srgb, mips
    raw = np.asarray(tex.download())
    img = raw.reshape(raw.shape[0], raw.shape[1], -1)
    if np.issubdtype(raw.dtype, np.floating):
        img = np.clip(img * 255.0 + 0.5, 0.0, 255.0)
    elif raw.dtype != np.uint8:
        img = img / (np.iinfo(raw.dtype).max / 255.0)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    img = np.ascontiguousarray(img[..., :3].astype(np.uint8))
    return img, None, srgb, mips


def _gltf_scalar_maps(roughness, metallic):
    """Recreate the G and B image views that SAPIEN downloads as one unswizzled glTF texture."""
    r, m = _texture_image(roughness), _texture_image(metallic)
    if not r[1] and not m[1] and np.array_equal(r[0], m[0]):
        return tuple((np.repeat(r[0][..., i:i + 1], 3, axis=2), None, False, tex[3])
                     for i, tex in ((1, r), (2, m)))
    return r, m


def _shape_parts(vs, frames=None):
    """Convert one SAPIEN 3 render shape into parts: ``(V_local, F, uv, cn, material)``."""
    import trimesh

    tn = type(vs).__name__
    L = _pmat(vs.local_pose)
    parts_raw = []
    if tn in ("RenderShapeTriangleMesh", "RenderShapeBox") and hasattr(vs, "parts"):
        sc = np.asarray(vs.scale if tn == "RenderShapeTriangleMesh" else vs.half_size, np.float64)
        for part in vs.parts:
            v = np.asarray(part.vertices, np.float64) * sc
            f = np.asarray(part.triangles, np.int64)
            if not len(f):
                continue
            uv = vn = None
            for fn_name in ("get_vertex_uv", "get_uv"):
                if hasattr(part, fn_name):
                    try:
                        uv = np.asarray(getattr(part, fn_name)(), np.float64)
                    except Exception:
                        uv = None
                    break
            for fn_name in ("get_vertex_normal", "get_normal"):
                if hasattr(part, fn_name):
                    try:
                        vn = np.asarray(getattr(part, fn_name)(), np.float64)
                    except Exception:
                        vn = None
                    break
            if frames is not None and getattr(part.material, "normal_texture", None) is not None:
                from steward_npu.sim_bridge.normal_frame import glb_orientation

                frames[len(parts_raw)] = glb_orientation(
                    getattr(vs, "filename", None), np.asarray(part.vertices), f, uv, vn,
                )
            parts_raw.append((v, f, uv, vn, sc, part.material))
    else:
        if tn == "RenderShapeBox":
            m = trimesh.creation.box(extents=2.0 * np.asarray(vs.half_size, np.float64))
        elif tn == "RenderShapeSphere":
            m = trimesh.creation.icosphere(subdivisions=3, radius=float(vs.radius))
        elif tn in ("RenderShapeCapsule", "RenderShapeCylinder"):
            r_, hl = float(vs.radius), float(vs.half_length)
            m = (trimesh.creation.capsule(height=2.0 * hl, radius=r_, count=[16, 16])
                 if tn == "RenderShapeCapsule"
                 else trimesh.creation.cylinder(radius=r_, height=2.0 * hl, sections=48))
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
        elif tn == "RenderShapePlane":
            s = np.asarray(vs.scale, np.float64)
            v = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1]], np.float64) * s
            m = trimesh.Trimesh(vertices=v, faces=[[0, 1, 2], [0, 2, 3]], process=False)
        else:
            return [], tn
        parts_raw.append((np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64),
                          None, None, np.ones(3, np.float64), vs.material))

    out = []
    for v, f, uv, vn, sc, mt in parts_raw:
        if uv is None or uv.shape != (len(v), 2):
            uv = np.zeros((len(v), 2), np.float64)
        fnrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fnrm = fnrm / (np.linalg.norm(fnrm, axis=1, keepdims=True) + 1e-30)
        if vn is None or vn.shape != v.shape or not np.isfinite(vn).all() or (np.linalg.norm(vn, axis=1) < 0.5).any():
            if tn == "RenderShapeSphere":
                cn = v[f] / (np.linalg.norm(v[f], axis=2, keepdims=True) + 1e-30)
            else:
                cn = np.repeat(fnrm[:, None], 3, axis=1)
        else:
            cn = (vn / np.where(np.abs(sc) > 1e-12, sc, 1.0))[f]
            cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        vw = v @ L[:3, :3].T + L[:3, 3]
        cn = cn @ L[:3, :3].T
        cn = cn / (np.linalg.norm(cn, axis=2, keepdims=True) + 1e-30)
        out.append((vw, f, uv[f].astype(np.float32), cn.astype(np.float32), mt))
    return out, tn


def _entity_poses(handles) -> np.ndarray:
    if not handles:
        return np.zeros((0, 7), dtype=np.float64)
    return np.stack([
        np.concatenate([np.asarray(e.pose.p, np.float64), np.asarray(e.pose.q, np.float64)])
        for e in handles
    ])


def _double_sided_parts(filename, parts, *, faceforward=False, generated=None):
    """Recover glTF sidedness when the imported triangle layout is unambiguous."""
    path = Path(filename)
    if not path.is_file():
        return parts
    with path.open("rb") as stream:
        if path.suffix.lower() == ".glb":
            header = stream.read(20)
            if len(header) != 20:
                raise ValueError(f"Truncated GLB header in {path}")
            magic, version, length, size, tag = struct.unpack("<4sIII4s", header)
            if magic != b"glTF" or version != 2 or tag != b"JSON" or size > length - 20:
                raise ValueError(f"Invalid GLB header in {path}")
            doc = json.loads(stream.read(size))
        else:
            doc = json.load(stream)
    sides, missing = {}, {}
    for mesh in doc.get("meshes", ()):
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            index = primitive.get("indices", primitive["attributes"]["POSITION"])
            count = doc["accessors"][index]["count"] // 3
            material = doc["materials"][primitive["material"]] if "material" in primitive else {}
            sides.setdefault(count, set()).add(material.get("doubleSided", False))
            attrs = primitive["attributes"]
            missing.setdefault(count, set()).add(
                "TANGENT" not in attrs and "NORMAL" in attrs and "TEXCOORD_0" in attrs
                and "normalTexture" in material and not primitive.get("extensions")
                and material["normalTexture"].get("texCoord", 0) == 0
            )
    result = []
    for v, f, uv, cn, mt in parts:
        if sides.get(len(f)) == {True}:
            if generated is not None and missing.get(len(f)) == {True}:
                from steward_npu.sim_bridge.normal_frame import generated_axes

                ids, axes = generated_axes(v, f, uv, cn)
                if len(ids):
                    generated[id(v)] = (np.r_[ids, ids + len(f)], np.concatenate((axes, axes[:, ::-1])))
            f = np.concatenate((f, f[:, ::-1]))
            uv = np.concatenate((uv, uv[:, ::-1]))
            # Vulkan applies faceforward after the normal texture. Negating N
            # alone here reflects tangent-space detail on the second winding.
            back = cn[:, ::-1] if faceforward else -cn[:, ::-1]
            cn = np.concatenate((cn, back))
        result.append((v, f, uv, cn, mt))
    return result


def _material_groups(parts, layered):
    """Keep whole material parts together so a second pass can hide translucent surfaces."""
    if not layered:
        return {1.0: parts}
    groups = {}
    for part, gltf in parts:
        mt = part[-1]
        rgba = mt.base_color
        # SAPIEN substitutes the sampled albedo for the constant color when textured.
        alpha = 1.0
        if len(rgba) > 3 and getattr(mt, "base_color_texture", None) is None:
            alpha = int(np.clip(float(rgba[3]), 0, 1) * 255) / 255
        if alpha > 0:
            groups.setdefault(alpha, []).append((part, gltf))
    return groups


def _prefer_textured_faces(v, f, tb, uv, cn):
    """Resolve coincident opaque faces with one unambiguous textured overlay per winding."""
    if not (tb >= 0).any() or not (tb < 0).any():
        return 0
    xyz = np.ascontiguousarray(v[f], dtype=np.float32)
    xyz[xyz == 0] = 0
    # Cyclic permutation preserves winding. Reversed faces may carry a different material.
    _, labels = np.unique(xyz.reshape(-1, 3).view("V12"), return_inverse=True)
    labels = labels.reshape(-1, 3)
    rotation = np.argmin(labels, axis=1)
    order = (rotation[:, None] + np.arange(3)) % 3
    keys = np.take_along_axis(labels, order, axis=1)
    _, inv, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    dst = np.flatnonzero((count[inv] == 2) & (tb < 0))
    if not len(dst):
        return 0
    partner = np.full(len(count), -1, int)
    partner[inv[tb >= 0]] = np.flatnonzero(tb >= 0)
    dst = dst[partner[inv[dst]] >= 0]
    src = partner[inv[dst]]
    ix = (np.arange(3) + (rotation[src] - rotation[dst])[:, None]) % 3
    matched = (np.abs(cn[dst] - cn[src[:, None], ix]) < 1e-4).all((1, 2))
    uv[dst[matched]] = uv[src[matched, None], ix[matched]]
    tb[dst[matched]] = tb[src[matched]]
    return int(matched.sum())


def _cutout_quad(part):
    """Tessellate the half-coverage contour of a flat, full-UV rectangular decal."""
    v, f, uv, cn, material = part
    if len(f) != 2 or not np.isin(uv, (0., 1.)).all():
        return part
    tex = getattr(material, "base_color_texture", None)
    filename = getattr(tex, "filename", "")
    if not filename or not os.path.isfile(filename) or getattr(material, "normal_texture", None) is not None:
        return part
    from PIL import Image

    with Image.open(filename) as image:
        if "A" not in image.getbands() or max(image.size) > 2048:
            return part
        mask = np.asarray(image.getchannel("A")) >= 128
    if mask.all() or not mask.any():
        return part
    corners = uv.reshape(6, 2).astype(np.float64)
    if len(np.unique(corners, axis=0)) != 4 or not np.allclose(cn, cn[0, 0], atol=1e-5):
        return part
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    design = np.column_stack((corners, np.ones(6)))
    points = v[f].reshape(6, 3)
    transform = np.linalg.lstsq(design, points, rcond=None)[0]
    if det.prod() != 1 or not np.allclose(design @ transform, points, atol=1e-8, rtol=0):
        return part
    # Each horizontal run becomes one quad. No additional per-frame texture fetch.
    ys, xs = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    if len(xs) > 32768:
        return part
    u = xs.reshape(-1, 2)[:, (0, 1, 1, 0)]
    w = ys[::2, None] + np.array([0, 0, 1, 1])
    coords = (np.stack((u, w), axis=-1).reshape(-1, 2) / mask.shape[::-1]).astype(np.float32)
    pos = coords @ transform[:2] + transform[2]
    faces = np.arange(len(coords), dtype=np.int32).reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    if det[0] < 0:
        faces = faces[:, ::-1]
    return pos, faces, coords[faces], np.broadcast_to(cn[:1], (len(faces), 3, 3)), material


def _index_positions(vertices, faces):
    """Weld identical packed XYZ inside one rigid part. UVs/normals are per corner."""
    if len(vertices) < 512 or len(vertices) < 2 * len(faces):
        return vertices, faces
    xyz = np.ascontiguousarray(vertices, dtype=np.float32)
    # Bound temporary sort storage on large triangle soups. Preserve even signed zero.
    offsets = np.empty(len(xyz), dtype=np.int32)
    blocks = []
    start = 0
    for i in range(0, len(xyz), 65536):
        raw = xyz[i:i + 65536].view("V12").ravel()
        unique, inverse = np.unique(raw, return_inverse=True)
        offsets[i:i + len(raw)] = inverse.reshape(-1) + start
        blocks.append(unique.view(np.float32).reshape(-1, 3))
        start += len(unique)
    return np.concatenate(blocks), offsets[faces]


def _opacity_spans(entities):
    """Store sparse translucent triangle intervals without a lookup per opaque triangle."""
    spans = []
    start = 0
    for index, entry in enumerate(entities):
        stop = start + entry["tris"]
        if entry.get("opacity", 1.0) < 1:
            spans.append((index, start, stop, entry["opacity"]))
        start = stop
    return spans


def _visible_layers(tids, spans):
    """Return opacity maps and camera indices needing an opaque pass."""
    import torch

    alpha = torch.ones_like(tids, dtype=torch.float32)
    for _, lo, hi, value in spans:
        alpha.masked_fill_((tids >= lo) & (tids < hi), value)
    visible = (alpha < 1).flatten(1).any(dim=1).tolist()
    return alpha, [i for i, hit in enumerate(visible) if hit]


def _later_cap(triangles):
    """Recognize a thin, extruded pane with two matching, double-sided planar caps.

    Vulkan depth writes retain the earlier cap only when the later one is
    nearest. Exclude the rim and open, coincident or unmatched surfaces.
    """
    extent = np.ptp(triangles.reshape(-1, 3), axis=0)
    axis = int(np.argmin(extent))
    thickness = extent[axis]
    if thickness <= 0 or thickness > 0.1 * np.delete(extent, axis).min():
        return None
    h = triangles[:, :, axis]
    flat = np.ptp(h, axis=1) <= 1e-5 * thickness
    a = np.flatnonzero(flat & (h[:, 0] <= h.min() + 1e-5 * thickness))
    b = np.flatnonzero(flat & (h[:, 0] >= h.max() - 1e-5 * thickness))
    if len(a) < 2 or len(a) != len(b) or flat.sum() == len(h):
        return None
    if b[-1] < a[0]:
        a, b = b, a
    if a[-1] >= b[0]:
        return None
    xy = np.delete(triangles, axis, axis=2)
    def footprint(ids):
        points = xy[ids].reshape(-1, 2)
        return np.unique(points, axis=0)
    if not np.array_equal(footprint(a), footprint(b)):
        return None
    for ids in (a, b):
        x, y, z = xy[ids].transpose(1, 0, 2)
        area = (y - x)[:, 0] * (z - x)[:, 1] - (y - x)[:, 1] * (z - x)[:, 0]
        if not (area.min() < 0 < area.max()) or abs(area.sum()) > abs(area).sum() * 1e-5:
            return None
    return b


def _pane_faces(renderer, spans):
    """Check the geometry once, on the first transmitted ray, never per camera."""
    import torch

    scene = renderer.scene
    groups = [scene["Fg"][lo:hi] for _, lo, hi, _ in spans]
    faces = torch.cat(groups).long().flatten()
    points = scene["V"].index_select(0, faces).reshape(-1, 3, 3).cpu().numpy()
    offset = 0
    ids = []
    for _, lo, hi, _ in spans:
        cap = _later_cap(points[offset:offset + hi - lo])
        if cap is not None:
            ids.extend((lo + cap).tolist())
        offset += hi - lo
    return ids


def _background(rgb, triangle_ids, clear):
    """Apply the camera shader’s clear color only where geometry was missed."""
    import torch

    return torch.where((triangle_ids == np.iinfo(np.int32).max).unsqueeze(-1), clear, rgb)


def _clip_minimal_frames(frames, views):
    """Clear distant hits on the copied RGB-D pair, before conversion to signed millimetres."""
    for name, (rgb, depth) in frames.items():
        view = views[name]
        far = view.get("far")
        if view.get("black_clear") and far is not None:
            outside = depth >= far
            if outside.any():
                rgb[outside] = 0
                depth[outside] = 0
    return frames


def _opaque_poses(poses, spans):
    opaque = poses.copy()
    opaque[[e[0] for e in spans], :3, :] = 0
    return opaque


def _camera_index(active):
    """Avoid device index tensors for consecutive cameras, including a single view."""
    if active and active[-1] - active[0] + 1 == len(active):
        return slice(active[0], active[-1] + 1)
    return active


def _layer_visibility(renderer, frame, episode, frame_type, raw_poses=None):
    """Return front visibility plus an optional sparse batch of transmitted samples."""
    import torch

    spans = episode.opacity_spans
    episode.captures += 1
    views = frame.views
    def buffers(images):
        return (torch.stack([im.depth_raw_bits for im in images]),
                torch.stack([im.triangle_raw for im in images]))

    inputs = renderer.prepare_views(frame)
    def opaque_buffers(batch):
        if getattr(episode, "retain_geometry", False):
            return renderer.visibility_batch(batch)
        return buffers(renderer.render(batch, skip_color=True))

    if not spans and os.getenv("SAPIEN3_NPU_RASTER") == "1":
        z, tid = renderer.visibility_batch(inputs)
        return z, tid, None, []
    if episode.compact:
        # Rasterize the full opaque scene once, then just the transparent triangles.
        opaque = frame_type(frame.step, _opaque_poses(frame.poses, spans), views)
        bz, bt = opaque_buffers(renderer.prepare_views(opaque))
        images, lookup = renderer.render_subset(inputs, [(lo, hi) for _, lo, hi, _ in spans])
        gz, gt = buffers(images)
        valid = (gt >= 0) & (gt < len(lookup))
        indices = gt.clamp(0, len(lookup) - 1).long().flatten()
        ids = lookup.index_select(0, indices).reshape_as(gt)
        front = valid & ((bt == 2147483647) | (gz < bz) | ((gz == bz) & (ids < bt)))
        if getattr(episode, "caps", None) is not None and os.getenv("SAPIEN3_NPU_RASTER") == "1":
            # With coincident surfaces, SAPIEN composites glass after the opaque pass.
            front |= valid & (gz <= bz + 4)
        z, tid = torch.where(front, gz, bz), torch.where(front, ids, bt)
        alpha = episode.layer_alpha.index_select(0, indices).reshape_as(gt)
        alpha = torch.where(front, alpha, 1.)
        active = [i for i, hit in enumerate(front.flatten(1).any(dim=1).tolist()) if hit]
        if not active:
            return z, tid, None, []
        index = _camera_index(active)
        bz, bt = bz[index], bt[index]
    else:
        z, tid = opaque_buffers(inputs)
        if not spans:
            return z, tid, None, []
        candidates = spans
        if getattr(episode, "layer_bounds", None) is not None:
            from steward_npu.sim_bridge.sapien_planes import visible_runs

            candidates = visible_runs(episode.layer_bounds, spans, frame)
            if not candidates:
                return z, tid, None, []
        alpha, active = _visible_layers(tid, candidates)
        if not active:
            return z, tid, None, []
        subset = tuple(views[j] for j in active)
        back = frame_type(frame.step, _opaque_poses(frame.poses, spans), subset)
        batch = renderer.prepare_views(back)
        bg = renderer.render(batch, skip_color=True) if len(active) == len(views) else renderer.render_samples(batch)
        bz, bt = buffers(bg)
        if episode.glass_hits == 0 and not getattr(episode, "retain_geometry", False):
            caps = _pane_faces(renderer, spans)
            if caps:
                mask = np.zeros(len(renderer.scene["Fg"]) + 1, dtype=bool)
                mask[caps] = True
                episode.caps = torch.as_tensor(mask, device=tid.device)
        episode.glass_hits += 1
        if episode.glass_hits == 2 and episode.captures <= 6:
            weights = np.concatenate([np.full(hi - lo, a, np.float32) for _, lo, hi, a in spans])
            episode.layer_alpha = torch.as_tensor(weights, device=tid.device)
            episode.compact = True
    # Uncovered background pixels do not need shading. Empty tiles exit the fused kernel early.
    visible = alpha[_camera_index(active)] < 1
    if getattr(episode, "contacts", ()):
        from steward_npu.sim_bridge.sapien_planes import resolve_contacts

        alternate = resolve_contacts(episode.contacts, frame, active, bt, visible, raw_poses, episode.tie_cache)
        # Up to one additional sparse sample per view, still in one PBR call.
        rows = sorted({item[0] for item in alternate})
        if rows:
            other = torch.full_like(bt[:len(rows)], 2147483647)
            for row, y, x, target in alternate:
                if row in rows:
                    other[rows.index(row), y, x] = target
            episode.alternate = rows, other
    bt = torch.where(visible, bt, 2147483647)
    return torch.cat((z, bz)), torch.cat((tid, bt)), alpha, active


def _blend_front(front, back, alpha, *, pane=None, opacity_depth=True):
    """Blend in linear light. Only RoboTwin multiplies Position.z by camera opacity."""
    import torch

    rgb, z = front
    a = alpha.reshape(z.shape)
    # A thin pane has nearly equal radiance on both caps. Only color
    # accumulates. SAPIEN reports the nearest surface's own opacity in z.
    color_alpha = a if pane is None else torch.where(pane, a * (2 - a), a)
    w = color_alpha.unsqueeze(-1)
    linear = (rgb.float() / 255).pow(2.2) * w + (back.float() / 255).pow(2.2) * (1 - w)
    mixed = (linear.clamp(0, 1).pow(1 / 2.2) * 255).round().to(rgb.dtype)
    return torch.where(w < 1, mixed, rgb), (z * a if opacity_depth else z)


class Sapien3LiveExport:
    """Snapshot of a live SAPIEN 3 scene's geometry, materials, textures, and lights."""

    def __init__(self, scene, *, hidden_ids=(), skip_names=(), near: float = 0.01, gltf_materials=False, layered=False, normal_frames=False):
        import sapien

        hidden = set(int(x) for x in hidden_ids)
        skip = set(skip_names)
        self.scene = scene
        self.near = float(near)
        self.handles = []
        self.entities = []
        self.textures = []  # list of (img_u8, fn, srgb, mips)
        self.notes = []
        tex_index = {}

        def _add_tex(tex, default_srgb: bool) -> int:
            if tex is None:
                return -1
            try:
                img, fn, srgb, mips = _texture_image(tex)
            except Exception as exc:
                self.notes.append(f"texture download failed: {exc!r}")
                return -1
            return _store_tex(img, fn, srgb if default_srgb else False, mips)

        def _store_tex(img, fn, srgb_use, mips):
            key = (fn or hashlib.md5(img.tobytes()).hexdigest(), srgb_use, img.shape, mips)
            if key not in tex_index:
                tex_index[key] = len(self.textures)
                self.textures.append((img, fn, srgb_use, mips))
            return tex_index[key]

        V, F, vobj, tobj, base_all, uv_all, cn_all = [], [], [], [], [], [], []
        tb_all, tr_all, tm_all, tn_all, te_all = [], [], [], [], []
        rough_all, metal_all, spec_all, emis_all = [], [], [], []
        nv = offset = 0
        self.corner_data = {}
        plane_rows = []
        frame_ids, frame_axes = [], []
        source = -1

        for e in scene.entities:
            if e.name in skip or int(e.per_scene_id) in hidden:
                continue
            rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
            if rb is None or float(getattr(rb, "visibility", 1.0)) <= 0:
                continue
            parts, kinds = [], set()
            local_models = {}
            frame_bits = {}
            generated = {} if normal_frames and os.getenv("SAPIEN3_NPU_RASTER") == "1" else None
            for vs in rb.render_shapes:
                frames = {} if normal_frames and gltf_materials else None
                ps, tn = _shape_parts(vs, frames) if frames is not None else _shape_parts(vs)
                kinds.add(tn)
                if not ps:
                    self.notes.append(f"skipped {tn} on {e.name}")
                gltf = gltf_materials and str(getattr(vs, "filename", "")).lower().endswith((".glb", ".gltf"))
                if layered and not gltf and os.getenv("SAPIEN3_NPU_RASTER") == "1":
                    if tn in ("RenderShapeTriangleMesh", "RenderShapeBox"):
                        scale = np.asarray(vs.scale if tn == "RenderShapeTriangleMesh" else vs.half_size)
                        if np.all(np.abs(scale) > 1e-10) and hasattr(vs, "parts"):
                            model = _pmat(vs.local_pose).copy()
                            model[:3, :3] *= scale
                            for vertices, faces, *_ in ps:
                                if len(faces) <= 65536:
                                    local_models[id(vertices)] = (vertices, model)
                    ps = [_cutout_quad(part) for part in ps]
                if layered and gltf:
                    ps = _double_sided_parts(vs.filename, ps, faceforward=normal_frames, generated=generated)
                if frames:
                    for i, bits in frames.items():
                        v, f = ps[i][:2]
                        if bits is None:
                            self.notes.append(f"normal frame unavailable: {e.name} part={i}")
                            continue
                        if len(f) == 2 * len(bits):
                            bits = np.tile(bits, 2)
                        frame_bits[id(v)] = bits
                        counts = np.bincount(bits, minlength=4).tolist()
                        self.notes.append(f"normal frame {e.name} part={i} unchanged/R/G/RG={counts}")
                parts.extend((part, gltf) for part in ps)
            if not parts:
                continue
            source += 1
            for opacity, group in _material_groups(parts, layered).items():
                k = len(self.entities)
                ntri = 0
                preserve = local_models and opacity == 1 and sum(len(part[1]) for part, _ in group) <= 65536
                for (v, f, cuv, cn, mt), gltf in group:
                    n = len(f)
                    rgba = np.asarray(mt.base_color, np.float32).reshape(-1)
                    if rgba.size == 3:
                        rgba = np.append(rgba, 1.0)
                    rgba = rgba[:4]
                    emis = np.asarray(getattr(mt, "emission", [0.0, 0.0, 0.0]), np.float32).reshape(-1)[:3]
                    if emis.size < 3:
                        emis = np.zeros(3, np.float32)
                    ib = _add_tex(getattr(mt, "base_color_texture", None), True)
                    rt, mt_tex = getattr(mt, "roughness_texture", None), getattr(mt, "metallic_texture", None)
                    if gltf and rt is not None and mt_tex is not None and rt != mt_tex:
                        ir, im = (_store_tex(img, fn, False, levels)
                                  for img, fn, _, levels in _gltf_scalar_maps(rt, mt_tex))
                    else:
                        ir = _add_tex(rt, False)
                        im = _add_tex(mt_tex, False)
                    bits = frame_bits.get(id(v))
                    normal_tex = getattr(mt, "normal_texture", None)
                    if bits is None or not bits.any():
                        normal_ids = np.full(n, _add_tex(normal_tex, False), np.int16)
                    else:
                        from steward_npu.sim_bridge.normal_frame import oriented_image

                        img, fn, _, levels = _texture_image(normal_tex)
                        normal_ids = np.empty(n, np.int16)
                        for code in np.unique(bits):
                            oriented = oriented_image(img, code) if code else img
                            normal_ids[bits == code] = _store_tex(oriented, None if code else fn, False, levels)
                    if generated and id(v) in generated and bits is None and (normal_ids >= 0).all():
                        ids, axes = generated[id(v)]
                        frame_ids.append(ids + offset)
                        frame_axes.append(axes)
                        self.notes.append(f"generated normal frame {e.name} triangles={len(ids)}")
                    if preserve and id(v) in local_models:
                        # Save pre-weld coordinates only for possible planar ties.
                        from steward_npu.sim_bridge.sapien_planes import planar_rows

                        plane_rows.extend(planar_rows(v, f, local_models[id(v)][1], offset))
                    offset += n
                    ie = _add_tex(getattr(mt, "emission_texture", None), True)

                    if layered:
                        v, f = _index_positions(v, f)
                    V.append(v)
                    F.append(f + nv)
                    nv += len(v)
                    vobj.append(np.full(len(v), k, np.int32))
                    tobj.append(np.full(n, k, np.int32))
                    base_all.append(np.repeat(rgba[None], n, axis=0))
                    uv_all.append(cuv)
                    cn_all.append(cn)
                    tb_all.append(np.full(n, ib, np.int16))
                    tr_all.append(np.full(n, ir, np.int16))
                    tm_all.append(np.full(n, im, np.int16))
                    tn_all.append(normal_ids)
                    te_all.append(np.full(n, ie, np.int16))
                    rough_all.append(np.full(n, float(getattr(mt, "roughness", 0.5)), np.float32))
                    metal_all.append(np.full(n, float(getattr(mt, "metallic", 0.0)), np.float32))
                    spec_all.append(np.full(n, float(getattr(mt, "specular", 0.5)), np.float32))
                    emis_all.append(np.repeat(emis[None], n, axis=0))
                    ntri += n

                is_link = e.find_component_by_type(sapien.physx.PhysxArticulationLinkComponent) is not None
                self.entities.append(dict(
                    name=e.name, kind="link" if is_link else "actor",
                    sim_id=int(e.per_scene_id), tris=int(ntri), vis_types=sorted(kinds),
                ))
                if layered:
                    self.entities[-1].update(source=source, opacity=opacity)
                self.handles.append(e)

        if frame_ids:
            self.corner_data = dict(corner_ids=np.concatenate(frame_ids).astype(np.int32),
                                    corner_axes=np.concatenate(frame_axes))
        if plane_rows:
            ids, points, models = zip(*plane_rows)
            self.corner_data.update(plane_ids=np.concatenate(ids), plane_xyz=np.concatenate(points),
                                    plane_models=np.concatenate(models))
        if V:
            self.V = np.concatenate(V)
            self.F = np.concatenate(F).astype(np.int32)
            self.vobj = np.concatenate(vobj).astype(np.int32)
            self.tri_obj = np.concatenate(tobj).astype(np.int32)
            self.base = np.concatenate(base_all).astype(np.float32)
            self.uv = np.concatenate(uv_all).astype(np.float32)
            self.cn = np.concatenate(cn_all).astype(np.float32)
            self.tb = np.concatenate(tb_all).astype(np.int16)
            self.tr = np.concatenate(tr_all).astype(np.int16)
            self.tm = np.concatenate(tm_all).astype(np.int16)
            self.tn = np.concatenate(tn_all).astype(np.int16)
            self.te = np.concatenate(te_all).astype(np.int16)
            self.rough = np.concatenate(rough_all).astype(np.float32)
            self.metal = np.concatenate(metal_all).astype(np.float32)
            self.spec = np.concatenate(spec_all).astype(np.float32)
            self.emis = np.concatenate(emis_all).astype(np.float32)
            if layered and os.getenv("SAPIEN3_NPU_RASTER") == "1":
                start = 0
                for obj in self.entities:
                    stop = start + obj["tris"]
                    region = slice(start, stop)
                    start = stop
                    if obj["tris"] > 65536 or obj["opacity"] < 1 or (self.tn[region] >= 0).any():
                        continue
                    resolved = _prefer_textured_faces(
                        self.V, self.F[region], self.tb[region], self.uv[region], self.cn[region])
                    if resolved:
                        self.notes.append(f"resolved textured overlays {obj['name']} triangles={resolved}")
        else:
            self.V = np.zeros((0, 3), dtype=np.float64)
            self.F = np.zeros((0, 3), dtype=np.int32)
            self.vobj = np.zeros((0,), dtype=np.int32)
            self.tri_obj = np.zeros((0,), dtype=np.int32)
            self.base = np.zeros((0, 4), dtype=np.float32)
            self.uv = np.zeros((0, 3, 2), dtype=np.float32)
            self.cn = np.zeros((0, 3, 3), dtype=np.float32)
            self.tb = np.zeros((0,), dtype=np.int16)
            self.tr = np.zeros((0,), dtype=np.int16)
            self.tm = np.zeros((0,), dtype=np.int16)
            self.tn = np.zeros((0,), dtype=np.int16)
            self.te = np.zeros((0,), dtype=np.int16)
            self.rough = np.zeros((0,), dtype=np.float32)
            self.metal = np.zeros((0,), dtype=np.float32)
            self.spec = np.zeros((0,), dtype=np.float32)
            self.emis = np.zeros((0, 3), dtype=np.float32)

        self.lights = []
        for e in scene.entities:
            for comp in e.components:
                ltn = type(comp).__name__
                if "Light" not in ltn:
                    continue
                pm = _pmat(comp.pose) if hasattr(comp, "pose") else _pmat(e.pose)
                entry = dict(
                    type=ltn,
                    color=np.asarray(comp.color, np.float64)[:3].tolist(),
                    direction_world=(pm[:3, :3] @ np.array([1.0, 0.0, 0.0])).tolist(),
                    position_world=pm[:3, 3].tolist(),
                    shadow=bool(getattr(comp, "shadow", False)),
                    shadow_half_size=float(getattr(comp, "shadow_half_size", 0.0) or 0.0),
                )
                self.lights.append(entry)
        self.ambient = np.asarray(scene.ambient_light, np.float64)[:3].tolist()

    def poses(self) -> np.ndarray:
        return _entity_poses(self.handles)

    def write(self, root: Path, task: str, name: str, cam_name: str,
              width: int, height: int, K: np.ndarray, cam2world_cv: np.ndarray) -> tuple[Path, Path, str]:
        pairs = root / "pairs"
        scenes = root / "scenes"
        ep_id = f"{task}/{name}"
        ep_dir = pairs / ep_id
        sc_dir = scenes / task
        ep_dir.mkdir(parents=True, exist_ok=True)
        sc_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            ep_dir / "pack.npz",
            V=self.V, F=self.F, vobj=self.vobj, tri_obj=self.tri_obj,
            tri_albedo=self.base[:, :3],
            obj_inst=np.arange(len(self.entities), dtype=np.int32),
            near=np.float64(self.near),
        )
        np.save(ep_dir / "ent_pose.npy", self.poses()[None].astype(np.float32))

        tex_dict = {f"tex_{i}": img for i, (img, _fn, _srgb, _mips) in enumerate(self.textures)}
        np.savez(sc_dir / "template.npz", base=self.base, uv=self.uv, tb=self.tb, **tex_dict)
        np.savez(
            sc_dir / "lit_extra.npz",
            cn=self.cn, tr=self.tr, tm=self.tm, tn=self.tn, te=self.te,
            rough=self.rough, metal=self.metal, spec=self.spec, emis=self.emis, **self.corner_data,
        )
        tri0 = np.cumsum([0] + [e["tris"] for e in self.entities])[:-1]
        tmpl = dict(
            task=task,
            entities=[dict(name=e["name"], tris=e["tris"], tri0=int(t0)) for e, t0 in zip(self.entities, tri0)],
            textures=[dict(srgb=srgb, mips=mips, file=fn, shape=list(img.shape))
                      for img, fn, srgb, mips in self.textures],
        )
        (sc_dir / "template.json").write_text(json.dumps(tmpl))
        (sc_dir / "lights.json").write_text(json.dumps(dict(lights=self.lights, ambient=self.ambient)))

        K = np.asarray(K, np.float64)
        c2w_gl = np.asarray(cam2world_cv, np.float64) @ GL_TO_CV
        meta = dict(
            format="bench_pairs-maniskill3-1", task=task, name=name, num_frames=1,
            entities=self.entities,
            cam=dict(name=cam_name, width=int(width), height=int(height), K=K.tolist(), near=self.near),
            frames=[dict(cam2world_gl=c2w_gl.tolist(), K=K.tolist())],
            tris=int(len(self.F)), verts=int(len(self.V)), notes=self.notes,
        )
        (ep_dir / "meta.json").write_text(json.dumps(meta))
        return pairs, scenes, ep_id


# ------------------------------------------------------------------ framed pickle IPC
def _send(stream, obj) -> None:
    raw = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack("<Q", len(raw)) + raw)
    stream.flush()


def _recv(stream, *, read=None):
    read = stream.read if read is None else read
    head = read(8)
    if not head:
        return None
    if len(head) < 8:
        raise EOFError("Truncated SAPIEN3 renderer packet header")
    length, = struct.unpack("<Q", head)
    data = read(length)
    if len(data) != length:
        raise EOFError("Truncated SAPIEN3 renderer packet")
    return pickle.loads(data)


def _request(proc: subprocess.Popen, msg: dict, timeout: float):
    deadline = time.monotonic() + timeout
    in_fd, out_fd = proc.stdin.fileno(), proc.stdout.fileno()
    raw = pickle.dumps(msg, protocol=4)
    packet = memoryview(struct.pack("<Q", len(raw)) + raw)
    while packet:
        if not select.select([], [in_fd], [], max(0.0, deadline - time.monotonic()))[1]:
            raise TimeoutError(f"SAPIEN 3 NPU worker did not accept {msg['op']} within {timeout:g}s")
        try:
            packet = packet[os.write(in_fd, packet):]
        except BlockingIOError:
            continue

    def read(n):
        data = bytearray()
        while len(data) < n:
            if not select.select([out_fd], [], [], max(0.0, deadline - time.monotonic()))[0]:
                raise TimeoutError(f"SAPIEN 3 NPU worker did not answer {msg['op']} within {timeout:g}s")
            try:
                chunk = os.read(out_fd, min(n - len(data), 65536))
            except BlockingIOError:
                continue
            if not chunk:
                break
            data.extend(chunk)
        return data

    return _recv(proc.stdout, read=read)


def _worker_main() -> None:
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    shm_cache = None
    try:
        from collections import OrderedDict
        import gc

        from steward_npu.renderer_tex import paths
        from steward_npu.sim_bridge import DeferredPBRShader, ShmWriterCache, build_directional_shadow_camera

        sys.path.insert(0, str(paths.t2_source_dir()))
        import torch
        import torch_npu  # noqa: F401
        from proxy2real_render.ascrip_kernels.layout import BATCH_MAX_VIEWS
        from proxy2real_render.loaders.sapien import Episode
        from proxy2real_render.pipeline import Renderer
        from proxy2real_render.scene import CameraView, Frame, pose7_to_mat

        init = _recv(sys.stdin.buffer)
        if init is None:
            return
        vendor = Path(init["vendor"])
        if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
            raise RuntimeError(f"Compiled operators not found in {vendor}")
        if torch.npu.device_count() != 1:
            raise ValueError("Expected exactly one visible assigned Ascend device")
        torch.npu.set_device(0)
        torch.set_num_threads(2)

        int32_max = np.iinfo(np.int32).max
        max_scenes = max(1, int(os.environ.get("SAPIEN3_NPU_MAX_SCENES", "1")))
        scenes: OrderedDict = OrderedDict()
        shm_cache = ShmWriterCache()
        active_key: str | None = None

        def _load_scene(req: dict) -> dict:
            nonlocal active_key
            mode = str(req.get("mode", "npu_tex"))
            cull = float(req.get("cull", 1.0))
            cache_key = str(req.get("scene_key") or f"{req['pairs_root']}:{req['episode_id']}:{mode}")
            full_key = f"{cache_key}|{mode}|{cull:.6g}"
            if full_key in scenes:
                scenes.move_to_end(full_key)
                episode, _renderer, lit_shader, render_mode, _cull = scenes[full_key]
                active_key = full_key
                return {
                    "ready": True,
                    "mode": mode,
                    "device": "npu:0",
                    "render_mode": render_mode,
                    "physical_card": os.environ.get("NPU_DEVICE"),
                    "worker_scene_hit": True,
                    "using_ascendc": bool(lit_shader.using_ascendc) if lit_shader is not None else False,
                    "full_key": full_key,
                }
            while len(scenes) >= max_scenes:
                old_key = next(iter(scenes))
                old_val = scenes[old_key]
                if old_val[2] is not None:
                    old_val[2].close()
                old_val[1].close()
                del scenes[old_key], old_val
                gc.collect()
                torch.npu.empty_cache()

            episode = Episode(
                Path(req["pairs_root"]), Path(req["scenes_root"]), req["episode_id"], benchmark="maniskill3"
            )
            episode.opacity_spans = []
            episode.compact = False
            episode.caps = None
            episode.captures = 0
            episode.glass_hits = 0
            episode.clear_rgb = None
            episode.retain_geometry = bool(req.get("layered") and mode == "tex_lit"
                                           and os.getenv("SAPIEN3_NPU_RASTER") == "1")
            episode.contacts = ()
            episode.tie_cache = {}
            if req.get("layered"):
                entities = json.loads(episode.meta_path.read_text())["entities"]
                episode.opacity_spans = _opacity_spans(entities)
            from contextlib import ExitStack

            with ExitStack() as stack:
                if episode.retain_geometry:
                    from concurrent.futures import ThreadPoolExecutor

                    from steward_npu.sim_bridge.sapien_materials_io import load_materials, stage_rows

                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=5))
                    episode.geometry_read = pool.submit(load_materials, episode.geometry)
                    decoded = {k: pool.submit(load_materials, episode.scene.parent / k)
                               for k in ("lit_extra.npz", "template.npz")}
                    staged = pool.submit(stage_rows, decoded, pool)
                renderer = Renderer(episode, vendor, geometry_only=(mode == "tex_lit"))
                if episode.retain_geometry:
                    from proxy2real_render.loaders.sapien_cull import reduce_mesh

                    pack = episode.host_geometry
                    reduction = pool.submit(reduce_mesh, pack["V"], pack["F"], pack["vobj"],
                                            [entity["tris"] for entity in entities])
                lit_shader = (
                    DeferredPBRShader(
                        None,
                        episode.scene.parent,
                        torch.device("npu:0"),
                        shared_geometry=renderer.scene,
                        host_scene=(episode.host_geometry, entities, decoded, staged) if episode.retain_geometry else None,
                        vendor=vendor,
                        cann_path=renderer.cann_path,
                    )
                    if mode == "tex_lit"
                    else None
                )
            if req.get("layered") and lit_shader is not None:
                if os.getenv("SAPIEN3_NPU_RASTER") == "1":
                    renderer.prepare_culling(episode, [e["tris"] for e in entities], reduction=reduction)
                    spans = episode.opacity_spans
                    from steward_npu.sim_bridge.sapien_planes import contact_planes, transparent_bounds

                    episode.contacts = (contact_planes(episode.host_geometry, entities, decoded["lit_extra.npz"].result())
                                        if spans else ())
                    if spans:
                        episode.layer_bounds = transparent_bounds(episode.host_geometry, spans)
                    del episode.geometry_read, episode.host_geometry
                    caps = _pane_faces(renderer, spans) if spans else []
                    if caps:
                        mask = np.zeros(len(renderer.scene["Fg"]) + 1, dtype=bool)
                        mask[caps] = True
                        episode.caps = torch.as_tensor(mask, device=renderer.device)
                        weights = np.concatenate([np.full(hi - lo, a, np.float32) for _, lo, hi, a in spans])
                        episode.layer_alpha = torch.as_tensor(weights, device=renderer.device)
                        episode.compact = True
                episode.clear_rgb = (lit_shader.ambient.clamp(0, 1).pow(1 / 2.2) * 255).to(torch.uint8)
            render_mode = f"{episode.render_mode}_{mode.upper()}" if mode != "npu_tex" else episode.render_mode
            scenes[full_key] = (episode, renderer, lit_shader, render_mode, cull)
            active_key = full_key
            return {
                "ready": True,
                "mode": mode,
                "device": "npu:0",
                "render_mode": render_mode,
                "physical_card": os.environ.get("NPU_DEVICE"),
                "worker_scene_hit": False,
                "using_ascendc": bool(lit_shader.using_ascendc) if lit_shader is not None else False,
                "full_key": full_key,
            }

        # Support both persistent (op=="init") and legacy (immediate scene init) handshakes
        if init.get("op") == "init":
            _send(protocol, {"ready": True, "device": "npu:0", "physical_card": os.environ.get("NPU_DEVICE")})
        else:
            _send(protocol, _load_scene(init))

        index = 0
        while True:
            msg = _recv(sys.stdin.buffer)
            if msg is None:
                return
            op = msg.get("op", "render")
            if op == "load":
                _send(protocol, _load_scene(msg))
                continue

            scene_key = msg.get("scene_key") or active_key
            if scene_key not in scenes:
                if "load_req" in msg and msg["load_req"] is not None:
                    _load_scene(msg["load_req"])
                else:
                    raise KeyError(f"Scene {scene_key!r} is not loaded in worker")
            episode, renderer, lit_shader, _render_mode, cull = scenes[scene_key]
            poses = pose7_to_mat(np.asarray(msg["poses"], dtype=np.float64), normalize=False)
            views_in = msg["views"]
            fused = bool(views_in and lit_shader is not None)
            shm_name = msg.get("shm_name")
            shm_layout = msg.get("shm_layout")
            use_shadows = bool(msg.get("shadows", False))
            shadow_size = int(msg.get("shadow_size", 1024))
            shadow_bias = float(msg.get("shadow_bias", 0.008))
            shadow_strength = float(msg.get("shadow_strength", 1.0))
            shadow_half_extent = float(msg.get("shadow_half_extent", 2.0))

            # One batch shares resolution and clear color, including any transparent layers.
            by_size = {}
            for name, entry in views_in.items():
                key = (int(entry["H"]), int(entry["W"]), entry.get("black_clear", False))
                by_size.setdefault(key, []).append((name, entry))

            out_frames = {}
            with torch.no_grad():
                shadow_map = None
                light_vp = None
                shadow_light_idx = -1
                if (
                    lit_shader is not None
                    and use_shadows
                    and shadow_size >= 3
                    and lit_shader.primary_shadow_light_idx >= 0
                    and lit_shader.primary_shadow_dir_world is not None
                ):
                    focus_pts = []
                    for _cname, centry in views_in.items():
                        twc_c = np.asarray(centry["Twc"], dtype=np.float64)
                        focus_pts.append(twc_c[:3, 3] + 0.7 * twc_c[:3, 2])
                    scene_center = np.mean(focus_pts, axis=0) if focus_pts else np.zeros(3, dtype=np.float64)
                    twc_l, k_l, near_l, light_vp = build_directional_shadow_camera(
                        lit_shader.primary_shadow_dir_world,
                        scene_center,
                        half_extent=shadow_half_extent,
                        shadow_size=shadow_size,
                    )
                    shadow_view = CameraView(
                        "__shadow_dir0__",
                        k_l,
                        twc_l,
                        shadow_size,
                        shadow_size,
                        cull=0.0,
                        near=near_l,
                        cull_exempt=True,
                    )
                    shadow_img = renderer.render_shadow(renderer.prepare_views(Frame(index, poses, (shadow_view,))))
                    shadow_map = DeferredPBRShader.depth_bits_to_float(shadow_img.depth_raw_bits)
                    shadow_light_idx = lit_shader.primary_shadow_light_idx

                for (h, w, black_clear), items in by_size.items():
                    for i in range(0, len(items), BATCH_MAX_VIEWS):
                        chunk = items[i:i + BATCH_MAX_VIEWS]
                        cviews = tuple(
                            CameraView(
                                name,
                                tuple(float(v) for v in entry["K"]),
                                np.asarray(entry["Twc"], dtype=np.float64),
                                h,
                                w,
                                cull=cull,
                                far=entry.get("far"),
                                q_ros=entry.get("q_ros"),
                                near=float(entry.get("near", episode.near if hasattr(episode, "near") else 0.01)),
                            )
                            for name, entry in chunk
                        )
                        frame = Frame(index, poses, cviews)
                        if lit_shader is not None:
                            episode.alternate = None
                            zbuf_batch, tid_batch, alpha, active = _layer_visibility(renderer, frame, episode, Frame, msg["poses"])
                            twc_batch = np.stack([np.asarray(entry["Twc"], dtype=np.float32) for _, entry in chunk])
                            k_batch = tuple(tuple(float(v) for v in entry["K"]) for _, entry in chunk)
                            samples = active
                            if episode.alternate is not None:
                                rows, other_ids = episode.alternate
                                samples = active + [active[j] for j in rows]
                                tid_batch = torch.cat((tid_batch, other_ids))
                                zbuf_batch = torch.cat((zbuf_batch, zbuf_batch[len(chunk):][_camera_index(rows)]))
                            if samples:
                                twc_batch = np.concatenate((twc_batch, twc_batch[samples]))
                                k_batch += tuple(k_batch[j] for j in samples)
                            before = lit_shader.ascendc_batches
                            rgb_all, depth_all = lit_shader.shade_batch(
                                zbuf_batch, tid_batch, poses, twc_batch, k_batch, h, w,
                                raw_poses=msg["poses"],
                                camera_views=cviews + tuple(cviews[j] for j in samples),
                                shadow_map=shadow_map, light_vp=light_vp, shadow_light_idx=shadow_light_idx,
                                shadow_bias=shadow_bias, shadow_strength=shadow_strength,
                            )
                            fused = fused and lit_shader.ascendc_batches == before + 1
                            if episode.clear_rgb is not None:
                                rgb_all = _background(rgb_all, tid_batch, 0 if black_clear else episode.clear_rgb)
                            count = len(chunk)
                            lit_rgb_b, lit_depth_b = rgb_all[:count], depth_all[:count]
                            if active:
                                selection = _camera_index(active)
                                front = lit_rgb_b[selection], lit_depth_b[selection]
                                pane = None
                                if episode.caps is not None:
                                    ids = tid_batch[:count][selection].clamp(0, len(episode.caps) - 1)
                                    pane = episode.caps.index_select(0, ids.long().flatten()).reshape_as(ids)
                                    if os.getenv("SAPIEN3_NPU_RASTER") == "1":
                                        opaque_z = zbuf_batch[count:count + len(active)]
                                        pane &= (opaque_z == 0) | (opaque_z > zbuf_batch[:count][selection] + 4)
                                back = rgb_all[count:count + len(active)]
                                if episode.alternate is not None:
                                    primary = back[_camera_index(rows)]
                                    other = rgb_all[count + len(active):]
                                    mix = torch.lerp(primary.float(), other.float(), .5).round().to(back.dtype)
                                    use = (other_ids != 2147483647).reshape(*primary.shape[:-1], 1)
                                    back[_camera_index(rows)] = torch.where(use, mix, primary)
                                    episode.alternate = None
                                rgb, depth = _blend_front(
                                    front, back, alpha[selection], pane=pane, opacity_depth=msg.get("opacity_depth", True),
                                )
                                lit_rgb_b[selection], lit_depth_b[selection] = rgb, depth
                            if shm_name and shm_layout and os.getenv("SAPIEN3_NPU_RASTER") == "1":
                                lit_rgb_b = lit_rgb_b.cpu().numpy()
                                lit_depth_b = lit_depth_b.cpu().numpy()
                            else:
                                renderer.synchronize()
                            for vi, (name, _entry) in enumerate(chunk):
                                if shm_name and shm_layout:
                                    _lh, _lw, rgb_off, depth_off = shm_layout[name]
                                    shm_cache.write_frame(shm_name, rgb_off, depth_off, lit_rgb_b[vi], lit_depth_b[vi], h, w)
                                else:
                                    rgb = lit_rgb_b[vi].cpu().numpy().reshape(h, w, 3)
                                    depth = lit_depth_b[vi].cpu().numpy().reshape(h, w)
                                    out_frames[name] = (
                                        (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                                        (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
                                    )
                        else:
                            images = renderer.render(renderer.prepare_views(frame))
                            depths_dev = [
                                torch.where(
                                    img.triangle_raw != int32_max,
                                    DeferredPBRShader.depth_bits_to_float(img.depth_raw_bits),
                                    torch.zeros((h, w), device=img.rgb.device, dtype=torch.float32),
                                )
                                for img in images
                            ]
                            renderer.synchronize()
                            for (name, _entry), img, depth_dev in zip(chunk, images, depths_dev, strict=True):
                                if shm_name and shm_layout:
                                    _lh, _lw, rgb_off, depth_off = shm_layout[name]
                                    shm_cache.write_frame(shm_name, rgb_off, depth_off, img.rgb, depth_dev, h, w)
                                else:
                                    rgb = img.rgb.cpu().numpy().reshape(h, w, 3)
                                    depth = depth_dev.cpu().numpy().reshape(h, w)
                                    out_frames[name] = (
                                        (np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(), "u1", rgb.shape),
                                        (np.ascontiguousarray(depth, dtype=np.float32).tobytes(), "<f4", depth.shape),
                                    )
            response = {"ok": True} if shm_name else {"frames": out_frames}
            response["using_ascendc"] = fused
            response["shadows_active"] = shadow_map is not None
            _send(protocol, response)
            index += 1
    except Exception:
        traceback.print_exc()
        try:
            _send(protocol, {"error": traceback.format_exc()[-3000:]})
        except Exception:
            pass
        raise SystemExit(1)
    finally:
        for _val in locals().get("scenes", {}).values():
            if len(_val) > 2 and _val[2] is not None:
                try:
                    _val[2].close()
                except Exception:
                    pass
            try:
                _val[1].close()
            except Exception:
                pass
        if shm_cache is not None:
            shm_cache.close()


_WORKER_LOCK = threading.RLock()
_RESIDENT_WORKERS: dict[tuple[str, str, str, str], tuple[subprocess.Popen, int]] = {}


def _reset_workers_after_fork() -> None:
    global _WORKER_LOCK
    _WORKER_LOCK = threading.RLock()
    _RESIDENT_WORKERS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_workers_after_fork)


def _shutdown_resident_workers() -> None:
    my_pid = os.getpid()
    with _WORKER_LOCK:
        for proc, owner_pid in list(_RESIDENT_WORKERS.values()):
            if owner_pid == my_pid:
                _terminate_proc(proc)
        _RESIDENT_WORKERS.clear()


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.stdin and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except Exception:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout and not proc.stdout.closed:
        try:
            proc.stdout.close()
        except Exception:
            pass


atexit.register(_shutdown_resident_workers)


class Sapien3Renderer:
    """Host-side handle for SAPIEN 3 NPU T2 (``npu_tex``) and T3 (``tex_lit``) rendering."""

    def __init__(self, scene, first_cam: dict, *, mode: str = "npu_tex",
                 hidden_ids=(), skip_names=(), cull: float = 1.0,
                 task: str = "live", name: str = "live_000", workdir: str | None = None,
                 shadows: bool | None = None, shadow_size: int | None = None,
                 shadow_bias: float | None = None, shadow_strength: float | None = None,
                 shadow_half_extent: float | None = None, opacity_depth: bool = True):
        self.opacity_depth = opacity_depth
        self._owner_pid = os.getpid()
        self._render_lock = threading.RLock()
        self._proc = None
        self._request_timeout = float(os.environ.get("SAPIEN3_NPU_REQUEST_TIMEOUT_S", "180"))
        if not math.isfinite(self._request_timeout) or self._request_timeout <= 0:
            raise ValueError("SAPIEN3_NPU_REQUEST_TIMEOUT_S must be positive and finite")
        self.mode = mode
        if mode == "t4":
            mode = "tex_lit"
        self._resident = os.environ.get("SAPIEN3_NPU_RESIDENT_WORKER", "1") != "0"
        self.shadows = (
            os.environ.get("SAPIEN3_NPU_SHADOWS", "0") not in ("", "0", "false", "False")
            if shadows is None
            else bool(shadows)
        )
        self.shadow_size = int(os.environ.get("SAPIEN3_NPU_SHADOW_SIZE", "1024")) if shadow_size is None else int(shadow_size)
        self.shadow_bias = float(os.environ.get("SAPIEN3_NPU_SHADOW_BIAS", "0.008")) if shadow_bias is None else float(shadow_bias)
        self.shadow_strength = float(os.environ.get("SAPIEN3_NPU_SHADOW_STRENGTH", "1.0")) if shadow_strength is None else float(shadow_strength)
        self.shadow_half_extent = float(os.environ.get("SAPIEN3_NPU_SHADOW_HALF_EXTENT", "2.0")) if shadow_half_extent is None else float(shadow_half_extent)

        npu_src = os.environ.get("STEWARD_NPU_SRC")
        vendor = os.environ.get("STEWARD_NPU_TEX_VENDOR")
        if not npu_src:
            cand = Path(__file__).resolve().parents[2] / "npu" / "src"
            if cand.is_dir():
                npu_src = str(cand)
        if npu_src and npu_src not in sys.path:
            sys.path.insert(0, npu_src)
        if not npu_src or not vendor:
            import steward_npu
            from steward_npu.renderer_tex import paths

            npu_src = npu_src or str(Path(steward_npu.__file__).resolve().parents[1])
            vendor = vendor or str(paths.vendor_dir())

        from steward_npu.sim_bridge import SceneCache, ShmFrameBuffer, compute_fast_sapien_key

        self._shm = ShmFrameBuffer()
        cache_base = Path(workdir or os.environ.get("SAPIEN3_NPU_RENDER_WORK") or tempfile.gettempdir())
        cache_dir = Path(os.environ.get("SAPIEN3_NPU_CACHE_DIR") or (cache_base / "sapien3_scene_cache"))
        cache = SceneCache(cache_dir)
        near = float(first_cam.get("near", 0.01))
        include_lit = (mode == "tex_lit")
        fast_key, fast_handles = compute_fast_sapien_key(
            scene, hidden_ids=hidden_ids, skip_names=skip_names, near=near, include_lit=include_lit
        )
        layered = self.mode == "t4" and os.getenv("SAPIEN3_NPU_MATERIALS") == "1"
        normal_frames = self.mode == "t4" and os.getenv("SAPIEN_NPU_NORMAL_FRAMES") == "1"
        if self.mode == "t4" and fast_key is not None:
            namespace = "sapien-materials-v2" if layered else "t4-gltf-v1"
            if normal_frames:
                namespace += "-normal-frames-v2"
            if os.getenv("SAPIEN3_NPU_RASTER") == "1":
                namespace += "-raster-v2"
            fast_key = hashlib.sha256(f"{namespace}:{fast_key}".encode()).hexdigest()
        can_refresh = fast_key is not None
        if layered and can_refresh:
            # Each logical layer shares its source object's pose on cache hits too.
            meta = cache.root / fast_key / "shared" / "meta_base.json"
            can_refresh = meta.is_file()
            if can_refresh:
                entries = json.loads(meta.read_text())["entities"]
                fast_handles = [fast_handles[e["source"]] for e in entries]
        ep_slot_name = f"{name}_p{os.getpid()}_{uuid.uuid4().hex[:8]}"
        episode_args = dict(
            task=task, name=ep_slot_name, cam_name=first_cam["name"], width=first_cam["W"], height=first_cam["H"],
            K=first_cam["K_mat"], cam2world_cv=first_cam["Twc"], include_lit=include_lit,
        )
        fast_hit = (
            cache.refresh_episode(fast_key, poses=_entity_poses(fast_handles), **episode_args)
            if can_refresh
            else None
        )
        py = os.environ.get("STEWARD_NPU_PYTHON") or sys.executable
        cann = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/cann-8.5.2"
        driver_lib = os.environ.get("ASCEND_DRIVER_LIB_PATH", "/usr/local/Ascend/driver/lib64")
        card = os.environ.get("NPU_DEVICE")
        if card is None or card == "":
            raise RuntimeError("NPU_DEVICE must name one physical NPU card index")

        backend = "ascendc" if self.mode == "t4" else os.environ.get("STEWARD_NPU_PBR_BACKEND", "")
        worker_key = (str(card), str(vendor), str(py), backend)
        my_pid = os.getpid()

        def launch():
            cmd = (
                "set -eo pipefail; "
                "unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD VK_ICD_FILENAMES MUJOCO_GL PYOPENGL_PLATFORM ASCEND_VISIBLE_DEVICES; "
                f"source {shlex.quote(cann + '/set_env.sh')}; "
                f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(str(card))}; "
                f"export LD_LIBRARY_PATH={shlex.quote(str(Path(py).resolve().parents[1] / 'lib'))}:${{LD_LIBRARY_PATH:-}}:{shlex.quote(driver_lib)}; "
                f"export PYTHONPATH={shlex.quote(npu_src + ':' + str(Path(__file__).resolve().parent))}${{PYTHONPATH:+:$PYTHONPATH}}; "
                "export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1; "
                f"source {shlex.quote(vendor + '/bin/set_env.bash')}; "
                f"exec {shlex.quote(py)} -u {shlex.quote(str(Path(__file__).resolve()))} --worker"
            )
            return subprocess.Popen(
                ["bash", "-c", cmd], env=dict(os.environ, STEWARD_NPU_PBR_BACKEND=backend),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
            )

        # The worker imports the device runtime before reading its first request.
        # On a cache miss overlap those imports with host-only mesh extraction.
        pending = None
        try:
            if fast_hit is None and layered and os.getenv("SAPIEN3_NPU_RASTER") == "1":
                with _WORKER_LOCK:
                    if not self._resident or worker_key not in _RESIDENT_WORKERS:
                        pending = launch()
            if fast_hit is not None:
                pairs, scenes, ep_id, cache_key, from_cache = fast_hit
                # Lightweight pose-only proxy avoids 35s CPU mesh re-extraction on cache hits!
                class _CachedExportProxy:
                    def __init__(self, handles, near_val, meta_path: Path):
                        self.handles = handles
                        self.near = near_val
                        meta = json.loads(meta_path.read_text())
                        self.entities = meta.get("entities", [])
                        self.notes = meta.get("notes", [])
                        self.F = np.empty((int(meta.get("tris", 0)), 3), dtype=np.int32)
                        self.textures = [None] * len(json.loads((scenes / task / "template.json").read_text()).get("textures", []))

                    def poses(self) -> np.ndarray:
                        return _entity_poses(self.handles)

                self.export = _CachedExportProxy(fast_handles, near, pairs / ep_id / "meta.json")
            else:
                self.export = Sapien3LiveExport(
                    scene, hidden_ids=hidden_ids, skip_names=skip_names, near=near, gltf_materials=self.mode == "t4",
                    layered=layered, normal_frames=normal_frames,
                )
                pairs, scenes, ep_id, cache_key, from_cache = cache.get_or_write(
                    self.export, override_key=fast_key, **episode_args,
                )
            self.root = pairs.parent
            self._private_ep_dir: Path | None = pairs / ep_id
            self._scene_key = f"{cache_key}|{mode}|{float(cull):.6g}"
            self._load_req = {
                "op": "load",
                "pairs_root": str(pairs),
                "scenes_root": str(scenes),
                "episode_id": ep_id,
                "scene_key": cache_key,
                "layered": layered,
                "mode": mode,
                "cull": float(cull),
                "vendor": vendor,
            }

            with _WORKER_LOCK:
                entry = _RESIDENT_WORKERS.get(worker_key) if self._resident else None
                proc = None
                if entry is not None:
                    cand_proc, owner_pid = entry
                    if owner_pid == my_pid and cand_proc.poll() is None:
                        proc = cand_proc
                    else:
                        _RESIDENT_WORKERS.pop(worker_key, None)

                if proc is None:
                    proc = pending if pending is not None else launch()
                    pending = None
                    try:
                        os.set_blocking(proc.stdin.fileno(), False)
                        os.set_blocking(proc.stdout.fileno(), False)
                        init_resp = _request(proc, {"op": "init", "vendor": vendor}, self._request_timeout)
                        if not init_resp or "error" in init_resp or not init_resp.get("ready"):
                            raise RuntimeError(f"SAPIEN 3 NPU worker failed to start: {init_resp}")
                    except BaseException:
                        _terminate_proc(proc)
                        raise
                    if self._resident:
                        _RESIDENT_WORKERS[worker_key] = (proc, my_pid)

                self._proc = proc
                self._worker_key = worker_key
                resp = _request(proc, self._load_req, self._request_timeout)
                if not resp or "error" in resp or not resp.get("ready"):
                    raise RuntimeError(f"SAPIEN 3 NPU renderer failed to initialize: {resp}")
        except BaseException:
            self.close(force_kill=True)
            raise
        finally:
            _terminate_proc(pending)
        resp["disk_cache_hit"] = from_cache
        self.runtime = resp
        if os.getenv("STEWARD_RENDER_PIPELINE") == "t6":
            self.runtime.update(pipeline="t6", layered=self._load_req["layered"],
                                normal_frames=os.getenv("SAPIEN_NPU_NORMAL_FRAMES") == "1",
                                raster=os.getenv("SAPIEN3_NPU_RASTER") == "1")

    def render_views(self, views: dict) -> dict:
        """Render ``{cam: {K: (fx,fy,cx,cy), Twc: 4x4, H: int, W: int, near: float, far: float | None}}`` -> ``{cam: (rgb, depth_m)}``."""
        if os.getpid() != self._owner_pid:
            raise RuntimeError("Cannot render with an inherited SAPIEN 3 NPU renderer after fork")
        with self._render_lock:
            if self._proc is None:
                raise RuntimeError("SAPIEN 3 NPU renderer is closed")
            poses = self.export.poses()
            shm_name, shm_layout = self._shm.ensure_layout(views)
            with _WORKER_LOCK:
                try:
                    resp = _request(self._proc, {
                        "op": "render",
                        "scene_key": self._scene_key,
                        "load_req": self._load_req,
                        "poses": poses,
                        "opacity_depth": self.opacity_depth,
                        "views": views,
                        "shm_name": shm_name,
                        "shm_layout": shm_layout,
                        "shadows": self.shadows,
                        "shadow_size": self.shadow_size,
                        "shadow_bias": self.shadow_bias,
                        "shadow_strength": self.shadow_strength,
                        "shadow_half_extent": self.shadow_half_extent,
                    }, self._request_timeout)
                    if not resp or "error" in resp or not resp.get("ok"):
                        raise RuntimeError(f"SAPIEN 3 NPU renderer error: {resp}")
                    if self.mode == "t4" and resp["using_ascendc"] is not True:
                        raise RuntimeError("T4 requires SapienBatchPbrShade on every capture")
                    self.runtime.update(
                        using_ascendc=resp["using_ascendc"],
                        shadows_active=resp["shadows_active"],
                    )
                    count = "ascendc_captures" if resp["using_ascendc"] else "other_captures"
                    self.runtime[count] = self.runtime.get(count, 0) + 1
                except BaseException:
                    self.close(force_kill=True)
                    raise
            return _clip_minimal_frames(self._shm.read_frames(shm_layout), views)

    def close(self, *, force_kill: bool = False) -> None:
        """Release this handle and stop its worker when requested."""
        if os.getpid() != self._owner_pid:
            return
        with self._render_lock:
            with _WORKER_LOCK:
                proc = self._proc
                self._proc = None
                if proc is not None and (force_kill or not self._resident):
                    if self._resident:
                        entry = _RESIDENT_WORKERS.get(self._worker_key)
                        if entry is not None and entry[0] is proc:
                            del _RESIDENT_WORKERS[self._worker_key]
                    _terminate_proc(proc)
            self._shm.close()
            ep_dir = getattr(self, "_private_ep_dir", None)
            self._private_ep_dir = None
            if ep_dir is not None:
                try:
                    shutil.rmtree(ep_dir, ignore_errors=True)
                except Exception:
                    pass


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
