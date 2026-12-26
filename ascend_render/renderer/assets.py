import mujoco as mj
import numpy as np

from .strip import Scene, dev


def mat(m, i):
    k = m.geom_matid[i]
    rgba = m.geom_rgba[i]
    if k >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1]):
        return m.mat_rgba[k]
    return rgba


def visible(m):
    return [i for i in range(m.ngeom) if m.geom_group[i] <= 2 and mat(m, i)[3] > 0.05]


def arm(m, i):
    n = m.body(m.geom_bodyid[i]).name
    return n.startswith(("robot0_link", "gripper0_")) and n != "robot0_link0"


def geometry(m, i):
    k = m.geom_dataid[i]
    if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
        v = []
        n = []
        tex = []
        f = []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for sign in [1, -1]:
                start = len(v)
                for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                    p = np.zeros(3)
                    p[a] = sign
                    p[b] = x
                    p[c] = y * sign
                    v.append(p * m.geom_size[i])
                    n.append(np.eye(3)[a] * sign)
                    tex.append([0.5 + 0.5 * x, 0.5 + 0.5 * y * sign])
                f.extend([[start, start + 1, start + 2], [start, start + 2, start + 3]])
        return np.array(v), np.array(n), np.array(tex), np.array(f)
    if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
        return None
    lo = m.mesh_faceadr[k]
    sl = slice(lo, lo + m.mesh_facenum[k])
    v = m.mesh_vert[m.mesh_vertadr[k] + m.mesh_face[sl]]
    n = m.mesh_normal[m.mesh_normaladr[k] + m.mesh_facenormal[sl]]
    uv = (
        m.mesh_texcoord[m.mesh_texcoordadr[k] + m.mesh_facetexcoord[sl]]
        if m.mesh_texcoordadr[k] >= 0
        else np.zeros((*v.shape[:2], 2))
    )
    # Exact seam-aware deduplication. No vertex removal or simplification.
    q = np.concatenate([v, n, uv], axis=-1).reshape(-1, 8)
    uniq, idx = np.unique(q, axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:6], uniq[:, 6:], idx.reshape(-1, 3)


def primitive(m, i):
    # Analytic MJCF primitives have no mesh faces to retain. Tessellate their surfaces.
    kind = m.geom_type[i]
    r, h, _ = m.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        ring = [(0, -h), (r, -h), (r, h), (0, h)]
    elif kind in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE):
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            h = 0.0
        ring = [
            (r * np.cos(t), r * np.sin(t) + side * h)
            for side in (-1, 1)
            for t in np.linspace(min(0, side * np.pi / 2), max(0, side * np.pi / 2), 13)
        ]
    else:
        raise ValueError((i, kind))
    p = []
    n = []
    uv = []
    f = []
    for j, (rho, z) in enumerate(ring):
        for a in range(49):
            theta = 2 * np.pi * a / 48
            p.append([rho * np.cos(theta), rho * np.sin(theta), z])
            n.append([np.cos(theta), np.sin(theta), 0])
            uv.append([a / 48, j / (len(ring) - 1)])
            if j and a:
                k = j * 49 + a
                f.extend([[k - 50, k - 49, k], [k - 50, k, k - 1]])
    return map(np.asarray, (p, n, uv, f))


def caster(body, v, n, c, f):
    # Light-only proxy. Cluster within each geom below the light's world-space penumbra.
    if len(f) > 96:
        cell = min(1.9, np.ptp(v, axis=0).max() / 6)
        if cell > 0:
            _, idx = np.unique(np.rint(v / cell).astype("i"), axis=0, return_inverse=True)
            idx = idx.ravel()
            tri = idx[f]
            i, j, k = tri.T
            tri = tri[(i != j) & (i != k) & (j != k)]
            if len(tri) > 8:
                v = np.column_stack([np.bincount(idx, x) for x in v.T]) / np.bincount(idx)[:, None]
                f = tri
    attr = np.zeros((len(v), 4))
    attr[:, 3] = -1
    return body, v, np.zeros_like(v), attr, f


def build(m, indexed=False, fusion=False, lookup=None, *, shadows=True):
    room_ids, arm_ids = [(0, -1)], [(0, -1)]
    textured = []
    robot = []
    texmap = {}
    surfaces = {}
    pages = []
    params = [(0.6, 0.0, 0.0)]
    original = 0
    for i in visible(m):
        g = geometry(m, i)
        if g is None:
            g = primitive(m, i)
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            original += int(m.mesh_facenum[m.geom_dataid[i]])
        v, n, uv, f = g
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        rot = rot.reshape(3, 3)
        body = int(m.geom_bodyid[i])
        v = (v @ rot.T + m.geom_pos[i]) * [-100, 100, 100]
        n = (n @ rot.T) * [-1, 1, 1]
        ident = body if indexed == "body" else i
        is_arm = arm(m, i)
        if is_arm:
            key = tuple(mat(m, i)[:3])
            if key not in surfaces:
                surfaces[key] = len(surfaces) + 1
            arm_ids.append((surfaces[key], ident))
            c = np.tile([0, 0, 0, len(arm_ids) - 1 if indexed else surfaces[key]], (len(v), 1))
            robot.append((body, v, n, c, f))
        else:
            mid = m.geom_matid[i]
            tid = int(m.mat_texid[mid, 1]) if mid >= 0 else -1
            key = tid if tid >= 0 else tuple(mat(m, i)[:3])
            if key not in texmap:
                texmap[key] = len(texmap) + 1
                if tid >= 0:
                    h, w, ch = m.tex_height[tid], m.tex_width[tid], m.tex_nchannel[tid]
                    adr = m.tex_adr[tid]
                    pixels = m.tex_data[adr : adr + h * w * ch].reshape(h, w, ch)[:, :, :3].copy()
                    if pixels.shape[-1] == 1:
                        pixels = np.repeat(pixels, 3, -1)
                else:
                    pixels = np.array([[mat(m, i)[:3] * 255]], np.uint8)
                pages.append(pixels)
                name = (
                    m.texture(tid).name.lower()
                    if tid >= 0
                    else (m.material(mid).name.lower() if mid >= 0 else "")
                )
                # MuJoCo imports often omit the PBR channels. Use surface-family defaults.
                metal = any(word in name for word in ("metal", "steel", "chrome", "handle", "faucet"))
                stone = name.startswith("counter/")
                tile = name.startswith("wall_") and "backing" not in name
                rough = (
                    0.28
                    if metal
                    else 0.33
                    if stone
                    else 0.47
                    if tile
                    else 0.42
                    if "cabinet" in name
                    else 0.61
                )
                if mid >= 0 and 0 < m.mat_roughness[mid] < 1:
                    rough = m.mat_roughness[mid]
                metallic = max(float(m.mat_metallic[mid]) if mid >= 0 else 0.0, 0.86 if metal else 0.0)
                params.append((rough, metallic, 1.0 if stone else 2.0 if tile else 0.0))
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX and mid >= 0:
                uv = uv * m.mat_texrepeat[mid]
            room_ids.append((texmap[key], ident))
            c = np.column_stack(
                [uv, np.full(len(v), len(room_ids) - 1 if indexed else texmap[key]), np.full(len(v), -1.0)]
            )
            textured.append((body, v, n, c, f))
        if lookup is not None:
            lookup[id(robot[-1] if is_arm else textured[-1])] = i
    moving = fixed = None
    if shadows:
        moving = [caster(*part) for part in robot + textured if m.body_treeid[part[0]] >= 0]
        fixed = [part for part in textured if m.body_treeid[part[0]] < 0]
    print(
        "original mesh triangles",
        original,
        "visual geometries",
        len(robot) + len(textured),
        "textures",
        len(pages),
    )
    return (
        robot if fusion else Scene(robot),
        textured if fusion else Scene(textured),
        dev(np.float32([(0, 0, 0), *surfaces.keys()])),
        pages,
        params,
        Scene(moving) if moving else None,
        Scene(fixed) if fixed else None,
        (room_ids, arm_ids) if indexed else None,
    )
