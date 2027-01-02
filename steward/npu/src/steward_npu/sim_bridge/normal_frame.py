"""Map a verified imported tangent frame to the UV derivatives used by the fused shader."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def orientation(xyz, uv, tangents, bitangents):
    """Two bits per triangle: reverse tangent (R), bitangent (G). Reject ambiguous frames."""
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    p, q = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    t = p * b[:, 1:] - q * a[:, 1:]
    s = q * a[:, :1] - p * b[:, :1]

    def alignment(axis, basis):
        avg = basis.mean(axis=1)
        denom = np.linalg.norm(axis, axis=1) * np.linalg.norm(avg, axis=1)
        return (axis * avg).sum(axis=1) * np.sign(det) / np.maximum(denom, 1e-30)

    dt, db = alignment(t, tangents), alignment(s, bitangents)
    valid = (np.abs(det) > 1e-12) & (np.abs(dt) > 0.5) & (np.abs(db) > 0.5)
    return np.where(valid, (dt < 0).astype(np.uint8) + 2 * (db < 0), 0).astype(np.uint8)


def oriented_image(image, code):
    """Copy a linear normal map. Never change its source or any aliased material slot."""
    out = image.copy()
    for channel in (0, 1):
        if code & (1 << channel):
            out[..., channel] = 255 - out[..., channel]
    return out


def _accessor(doc, data, index, width):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4"} if width == 1 else {5126: "<f4"}
    dt = np.dtype(dtype[acc["componentType"]])
    if (view["buffer"] != 0 or "sparse" in acc or acc["type"] != ("SCALAR" if width == 1 else f"VEC{width}")):
        raise ValueError("unsupported accessor")
    start = view.get("byteOffset", 0)
    stride = view.get("byteStride", width * dt.itemsize)
    if min(start, acc["count"], stride - width * dt.itemsize) < 0:
        raise ValueError("bad bounds")
    return np.ndarray((acc["count"], width), dt, buffer=data[start:start + view["byteLength"]],
                      offset=acc.get("byteOffset", 0), strides=(stride, dt.itemsize))


def _match(doc, data, xyz, uv, normals):
    found = None
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if prim.get("mode", 4) != 4 or "TANGENT" not in attrs or "material" not in prim:
                continue
            source = doc["materials"][prim["material"]].get("normalTexture")
            if not source or source.get("texCoord", 0) or source.get("extensions"):
                continue
            index = prim.get("indices", attrs["POSITION"])
            if doc["accessors"][index]["count"] != 3 * len(xyz):
                continue
            ids = (_accessor(doc, data, index, 1).reshape(-1, 3) if "indices" in prim
                   else np.arange(len(xyz) * 3).reshape(-1, 3))
            if not np.allclose(_accessor(doc, data, attrs["TEXCOORD_0"], 2)[ids], uv, atol=1e-6, rtol=0):
                continue
            pos = _accessor(doc, data, attrs["POSITION"], 3)[ids]
            n = _accessor(doc, data, attrs["NORMAL"], 3)[ids]
            t = _accessor(doc, data, attrs["TANGENT"], 4)[ids]
            if not np.all(np.abs(t[..., 3]) == 1):
                continue
            # SAPIEN may apply a +90 degree X conversion. Verify the entire corner
            # stream, including seams, before transferring the authored axes.
            for rot in (np.eye(3), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])):
                if (np.allclose(pos @ rot, xyz, atol=2e-6, rtol=1e-5)
                        and np.allclose(n @ rot, normals, atol=2e-4, rtol=0)):
                    tangent = t[..., :3] @ rot
                    bits = orientation(xyz, uv, tangent, np.cross(n @ rot, tangent) * t[..., 3:])
                    if found is not None and not np.array_equal(found, bits):
                        return None
                    found = bits
                    break
    return found


def glb_orientation(filename, vertices, faces, uv, normals):
    """Use only self-contained GLB 2 assets. Leave unverifiable imports unchanged."""
    if not filename or Path(filename).suffix.lower() != ".glb" or normals is None or uv is None:
        return None
    try:
        data = memoryview(Path(filename).read_bytes())
        magic, version, size, n, tag = struct.unpack_from("<4sIII4s", data)
        if (magic, version, size, tag) != (b"glTF", 2, len(data), b"JSON"):
            return None
        doc = json.loads(bytes(data[20:20+n]))
        length, chunk = struct.unpack_from("<I4s", data, 20+n)
        if chunk != b"BIN\0" or 28 + n + length > size or "uri" in doc["buffers"][0]:
            return None
        return _match(doc, data[28+n:28+n+length], vertices[faces], uv[faces], normals[faces])
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error):
        return None


def generated_axes(v, f, uv, cn):
    "Match the imported indexed mesh before welding positions or mirroring faces."
    xyz = v[f]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    p, q = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    valid = np.abs(det) > 1e-12
    # SAPIEN's generated vertex basis keeps the final incident face.
    last = np.full(len(v), -1, np.int32)
    np.maximum.at(last, f[valid].ravel(), np.repeat(np.flatnonzero(valid), 3))
    rows = last[f]
    sign = np.sign(det)[:, None]
    n = cn / np.maximum(np.linalg.norm(cn, axis=-1, keepdims=True), 1e-20)

    def axis(d):
        x = (d * sign)[rows]
        x -= n * np.sum(n * x, axis=-1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)

    axes = np.stack((axis(p * b[:, 1:] - q * a[:, 1:]), axis(q * a[:, :1] - p * b[:, :1])), axis=2)
    keep = valid & (rows >= 0).all(1) & (np.linalg.norm(axes, axis=-1) > 0.99).all((1, 2))
    return np.flatnonzero(keep), axes[keep].astype(np.float32)
