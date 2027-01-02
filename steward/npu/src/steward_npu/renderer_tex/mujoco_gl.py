"""MuJoCo display-list geometry for T4 smooth shading. Operates on private export arrays."""

import json
import os

import mujoco
import numpy as np


def gl8_enabled():
    """Use GL8 coverage by default for MuJoCo Gouraud only."""
    default = "gl8" if shading_mode() == "gouraud" else "legacy"
    coverage = os.environ.get("STEWARD_MUJOCO_COVERAGE", default).strip().lower()
    if coverage not in ("legacy", "gl8"):
        raise ValueError("STEWARD_MUJOCO_COVERAGE must be legacy or gl8")
    if coverage == "gl8" and shading_mode() != "gouraud":
        raise ValueError("GL8 coverage requires MuJoCo Gouraud shading")
    return coverage == "gl8"


def shading_mode():
    """Resolve the MuJoCo T4 shader in the exporting process."""
    mode = os.environ.get("STEWARD_MUJOCO_SHADING", "gouraud").strip().lower()
    if mode not in ("gouraud", "ggx"):
        raise ValueError("STEWARD_MUJOCO_SHADING must be gouraud or ggx")
    return mode


def _world_lights(model, tex):
    """Bake fixed lamps on welded bodies. Moving lamps remain unsupported."""
    if not np.any(model.light_bodyid):
        return
    data = json.loads(str(tex["lights"]))
    for lamp in data["lights"]:
        body = lamp["bodyid"]
        if not lamp["active"] or not body or lamp["mode"] or model.body_weldid[body]:
            continue
        position = np.asarray(lamp["pos_local"])
        direction = np.asarray(lamp["dir_local"])
        rotation = np.empty((3, 3))
        while body:
            if model.body_mocapid[body] >= 0:
                raise ValueError(f"T4 cannot bake mocap light {lamp['name']}")
            mujoco.mju_quat2Mat(rotation.ravel(), model.body_quat[body])
            position = rotation @ position + model.body_pos[body]
            direction = rotation @ direction
            body = model.body_parentid[body]
        lamp.update(bodyid=0, body="world", pos_local=position.tolist(), dir_local=direction.tolist())
    tex["lights"] = np.array(json.dumps(data))


def prepare_display_lists(model, pack, tex):
    """Apply the mesh crease rule and the native face grid before rasterization."""
    _world_lights(model, tex)
    tex["mujoco_gouraud"] = np.array(True)
    for tid in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        channels = int(model.tex_nchannel[tid]) if hasattr(model, "tex_nchannel") else 3
        offset = int(model.tex_adr[tid])
        count = int(model.tex_height[tid]) * int(model.tex_width[tid])
        pixels = model.tex_data[offset:offset + count * channels].reshape(count, channels)
        if np.all(pixels[::max(1, count // 16)] == pixels[0]) and np.all(pixels == pixels[0]):
            tex["sky_rgb"] = pixels[0, :3].copy()
        else:
            width = int(model.tex_width[tid])
            tex["sky_cube"] = pixels[:, :3].reshape(6, width, width, 3).copy()
        break
    ids = pack["tri_geom"]
    types = np.concatenate((model.geom_type, model.site_type[::-1]))[ids]
    # Comparing a NumPy array with a pybind enum can invoke Python for every triangle.
    mesh = np.flatnonzero((ids >= 0) & (types == int(mujoco.mjtGeom.mjGEOM_MESH)))
    if mesh.size:
        # MuJoCo draws later opaque meshes over earlier ones at equal depth.
        # T2 resolves ties in favor of lower triangle indices.
        opaque = mesh[tex["tri_rgba"][mesh, 3] >= .995]
        for arrays in (pack, tex):
            for key, array in arrays.items():
                if key.startswith("tri_") or key == "F":
                    array[opaque] = array[opaque[::-1]]
        mesh = mesh[model.mesh_texcoordadr[model.geom_dataid[ids[mesh]]] < 0]
        p = pack["V"][pack["F"][mesh]]
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        face /= np.linalg.norm(face, axis=1, keepdims=True).clip(min=1e-30)
        corners = tex["tri_n"][mesh]
        crease = (corners * face[:, None]).sum(-1) < .8
        tex["tri_n"][mesh] = np.where(crease[..., None], face[:, None], corners)

    is_box = types == int(mujoco.mjtGeom.mjGEOM_BOX)
    rows = np.flatnonzero(is_box)
    n = int(model.vis.quality.numquads)
    if n < 1 or rows.size % 12 or not np.all(ids[rows].reshape(-1, 12) == ids[rows[::12], None]):
        raise ValueError("Invalid MuJoCo box grid or exporter face order")
    is_plane = types == int(mujoco.mjtGeom.mjGEOM_PLANE)
    planes = np.flatnonzero(is_plane)
    reflective = (ids >= 0) & (tex["tri_mat"][:, 2] > 0) & (tex["tri_rgba"][:, 3] >= .995)
    subdivide = is_box | is_plane
    reflective &= subdivide
    if reflective.any():
        row = int(np.flatnonzero(reflective)[0])
        g = ids[row]
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        normal = rot.reshape(3, 3)[:, 2]
        height = model.geom_size[g, 2] if is_box[row] else 0.
        tex["reflector"] = np.r_[g, pack["tri_obj"][row], tex["tri_mat"][row, 2],
                                  model.geom_pos[g] + height * normal, normal]
    if not rows.size and not planes.size:
        return
    if planes.size % 2 or not np.array_equal(ids[planes[::2]], ids[planes[1::2]]):
        raise ValueError("Invalid MuJoCo plane face order")

    # mj_dump emits each quad as (00, 10, 11), (00, 11, 01). Reconstruct both
    # positions and texture coordinates from the first triangle's affine basis.
    grids = {}
    line = np.linspace(0, 1, n + 1)
    for i, row in enumerate(rows[::2]):
        # Negative X, positive Y and negative Z use the opposite diagonal.
        grids[row] = line, line, i % 6 in (0, 3, 4)
    for row in planes[::2]:
        g = ids[row]
        size = model.geom_size[g]
        grids[row] = (_plane_axis(model, g, 0, size), _plane_axis(model, g, 1, size), True)

    repeats = np.ones(len(ids), dtype=np.int64)
    vertices, owners, faces, uv, directions = [], [], [], [], []
    offset = len(pack["V"])
    for row, (u, v, diagonal) in sorted(grids.items()):
        x, y = np.meshgrid(u, v)
        grid = np.stack((1 - x, x - y, y), axis=-1).reshape(-1, 3)
        stride = len(u)
        corners = [0, 1, stride+1, 0, stride+1, stride] if diagonal else [0, 1, stride, stride+1, stride, 1]
        origins = np.arange(len(grid)).reshape(len(v), stride)[:-1, :-1].ravel()
        local = (origins[:, None] + corners).reshape(-1, 3)
        repeats[row:row+2] = len(origins)
        vertices.append(grid @ pack["V"][pack["F"][row]])
        owners.append(np.full(len(grid), pack["tri_obj"][row], dtype=np.int32))
        faces.append(local + offset)
        uv.append((grid @ tex["tri_uv"][row])[local])
        directions.append((grid @ tex["tri_dir"][row])[local])
        offset += len(grid)

    pack["V"] = np.vstack([pack["V"], *vertices])
    pack["vobj"] = np.concatenate([pack["vobj"], *owners])
    source = np.repeat(np.arange(len(ids)), repeats)
    replaced = subdivide[source]
    for arrays in (pack, tex):
        for key, array in arrays.items():
            if key.startswith("tri_") or key == "F":
                arrays[key] = np.take(array, source, axis=0)
    pack["F"][replaced] = np.concatenate(faces)
    tex["tri_uv"][replaced] = np.concatenate(uv)
    tex["tri_dir"][replaced] = np.concatenate(directions)


def _plane_axis(model, g, axis, size):
    """MuJoCo makePlane spacing, clipped to the finite extent used by the T2 exporter."""
    limit = int(getattr(mujoco, "mjMAXPLANEGRID", 200))
    half = float(size[axis])
    if half > 0:
        step = max(float(size[2]), half / (limit - 2))
        count = int(half / step) // 2
        lines = np.arange(-count, count + 1) * (2 * step)
    else:
        mid = int(model.geom_matid[g])
        repeat = float(model.mat_texrepeat[mid, axis]) if mid >= 0 else 0.
        span = 2.1 * model.vis.map.zfar * model.stat.extent
        pad = 2 / repeat if repeat > 0 else span / (limit - 2)
        lines = (np.arange(limit + 1) - limit // 2) * ((span + 2 * pad) / limit)
        half = 6.0  # mj_dump.geom_mesh plane_half
    lines = lines[np.abs(lines) < half * (1 - 1e-12)]
    return np.r_[0., .5 + .5 * lines / half, 1.]


def _bake_cross_faces(tex, resolution=1024):
    """Flatten broad mesh triangles spanning opposite cube faces without changing geometry."""
    ids = np.flatnonzero(tex["tri_mode"] == 2)
    if not len(ids):
        return
    directions = tex["tri_dir"][ids]
    normals = np.cross(directions[:, 1] - directions[:, 0], directions[:, 2] - directions[:, 0])
    axes = np.argmax(np.abs(normals), axis=1)
    meta = json.loads(str(tex["tex_meta"]))
    groups = meta["textures"]
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        span = directions[:, :, other]
        radius = np.max(np.abs(directions[:, :, axis]), axis=1)[:, None]
        crosses = (span.min(1) < -radius).all(1) & (span.max(1) > radius).all(1)
        planes = {}
        for i in np.flatnonzero(crosses & (axes == axis) & (normals[:, axis] != 0)):
            source = int(tex["tri_tex"][ids[i]])
            if source < 0 or len(set(groups[source]["slots"])) != 1:
                continue
            normal = normals[i].astype(float) / normals[i, axis]
            offset = normal @ directions[i, 0]
            key = (source, *np.round(normal[other], 6), round(offset, 7))
            planes.setdefault(key, []).append(i)
        for (source, a, b, c), rows in planes.items():
            uv = span[rows]
            lo, hi = uv.min((0, 1)), uv.max((0, 1))
            scale = (hi - lo) * 1.02
            origin = (lo + hi - scale) / 2
            slot = groups[source]["slots"][0]
            pixels = tex[f"tex_{slot}"]
            image = _cube_plane(pixels, axis, other, origin, scale, (a, b, c), resolution)
            target = ids[rows]
            tex["tri_mode"][target] = 1
            tex["tri_uv"][target] = (uv - origin) / scale
            tex["tri_tex"][target] = len(groups)
            tex[f"tex_{meta['n_images']}"] = image
            groups.append(dict(type="2d", slots=[meta["n_images"]], h=resolution, w=resolution))
            meta["n_images"] += 1
    tex["tex_meta"] = np.asarray(json.dumps(meta))


def _cube_plane(pixels, axis, other, origin, scale, plane, size):
    """Evaluate the OpenGL cube face and coordinates at planar texel centers."""
    a, b, c = plane
    grid = (np.arange(size, dtype=np.float32) + .5) / size
    x = origin[0] + grid[None, :] * scale[0]
    y = origin[1] + grid[:, None] * scale[1]
    v = [None] * 3
    v[axis], v[other[0]], v[other[1]] = c - a*x - b*y, x, y
    x, y, z = v
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    major = np.maximum(np.maximum(ax, ay), az)
    u = np.where(ax == major, np.where(x >= 0, -z, z),
                 np.where(ay == major, x, np.where(z >= 0, x, -x)))
    v = np.where((ay == major) & (ax != major), np.where(y >= 0, z, -z), -y)
    factor = .5 / np.maximum(major, 1.e-12)
    sx = np.clip((.5 + u * factor) * pixels.shape[1], 0, pixels.shape[1] - 1).astype(np.int32)
    sy = np.clip((.5 + v * factor) * pixels.shape[0], 0, pixels.shape[0] - 1).astype(np.int32)
    return pixels[sy, sx]
