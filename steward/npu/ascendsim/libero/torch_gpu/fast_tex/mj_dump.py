"""bench_probe: generic MuJoCo "layer-1 geometry record" exporter (LIBERO / RoboCasa share it).
Needs only mujoco + numpy. Nothing here depends on robosuite.

Record layout (one .npz per trajectory):
  V (Nv,3) f64      vertices in ENTITY-local coordinates (entity = MuJoCo body)
  F (T,3) i32, vobj (Nv,) i32, tri_obj (T,) i32   same meaning as the RoboTwin packs (rast_torch5 inputs)
  tri_albedo (T,3) f32   base colour per triangle (material rgba x mean texture colour, or geom rgba)
  tri_geom (T,) i32      MuJoCo geom id of every triangle (for per-geom decimation / diagnostics)
  geom_kind (ngeom_exported,) : 7 = mesh, others = primitive type; geom_ids
  ent_names, ent_cls (0 = scene/fixture, 1 = robot, 2 = movable object)
  poses (N,nent,4,4) f64  entity-to-world per frame
  cam/<name>/K (4,) fx fy cx cy ; cam/<name>/Twc (N,4,4) OpenCV camera-to-world ; near
  gt/<name>/rgb (N,H,W,3) u8 ; gt/<name>/seg_ent (N,H,W) i32 (entity index, -1 bg) ; gt/<name>/seg_geom (N,H,W) i32
"""
import numpy as np
import mujoco

G = mujoco.mjtGeom


def _box(sx, sy, sz):
    v = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def _sphere(rx, ry, rz, nu=16, nv=10):
    th = np.linspace(0, np.pi, nv + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = [[0, 0, 1.0]]
    for t in th:
        for p in ph:
            v.append([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    v.append([0, 0, -1.0])
    v = np.array(v) * [rx, ry, rz]
    f = []
    for j in range(nu):
        f.append([0, 1 + j, 1 + (j + 1) % nu])
    for i in range(nv - 2):
        a, b = 1 + i * nu, 1 + (i + 1) * nu
        for j in range(nu):
            k = (j + 1) % nu
            f += [[a + j, b + j, b + k], [a + j, b + k, a + k]]
    a = 1 + (nv - 2) * nu
    for j in range(nu):
        f.append([len(v) - 1, a + (j + 1) % nu, a + j])
    return v, np.array(f)


def _cyl(r, h, n=20):
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.stack([r * np.cos(ph), r * np.sin(ph)], 1)
    v = np.concatenate([np.c_[c, np.full(n, h)], np.c_[c, np.full(n, -h)], [[0, 0, h], [0, 0, -h]]])
    f = []
    for j in range(n):
        k = (j + 1) % n
        f += [[j, n + j, n + k], [j, n + k, k], [2 * n, j, k], [2 * n + 1, n + k, n + j]]
    return v, np.array(f)


def _capsule(r, h, nu=16, nv=6):
    v, f = _sphere(r, r, r, nu, 2 * nv)
    v = v.copy()
    v[:, 2] += np.where(v[:, 2] >= 0, h, -h)       # split the sphere at the equator ring and stretch
    return v, f


def geom_mesh(m, g, plane_half=6.0, *, cylinder_slices=20):
    """-> (V, F) in GEOM-local coordinates, or None"""
    t = int(m.geom_type[g]); s = m.geom_size[g]
    if t == G.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
        f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]].astype(np.int64)
        return v, f
    if t == G.mjGEOM_BOX:
        return _box(*s)
    if t == G.mjGEOM_SPHERE:
        return _sphere(s[0], s[0], s[0])
    if t == G.mjGEOM_ELLIPSOID:
        return _sphere(*s)
    if t == G.mjGEOM_CYLINDER:
        return _cyl(s[0], s[1], cylinder_slices)
    if t == G.mjGEOM_CAPSULE:
        return _capsule(s[0], s[1])
    if t == G.mjGEOM_PLANE:
        hx = s[0] if s[0] > 0 else plane_half
        hy = s[1] if s[1] > 0 else plane_half
        v = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0.0]])
        return v, np.array([[0, 1, 2], [0, 2, 3]])
    return None


def _quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, np.float64))
    return R.reshape(3, 3)


def _tex_id(m, mat):
    tid = m.mat_texid[mat]
    return int(np.atleast_1d(tid)[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] if np.ndim(tid) else tid)


def mesh_tri_color(m, g, vflip=False):
    """per-triangle base colour of a textured mesh geom: texture sampled at the 3 corners, 3 edge midpoints and the centroid
    of every face (its own UVs), times the material rgba. None if the geom has no texture / no UVs."""
    if int(m.geom_type[g]) != int(G.mjGEOM_MESH) or int(m.geom_matid[g]) < 0:
        return None
    mat = int(m.geom_matid[g]); tid = _tex_id(m, mat); mid = int(m.geom_dataid[g])
    if tid < 0 or int(m.mesh_texcoordadr[mid]) < 0:
        return None
    a = int(m.mesh_texcoordadr[mid]); uv = m.mesh_texcoord[a: a + int(m.mesh_texcoordnum[mid])].astype(np.float64)
    fa = int(m.mesh_faceadr[mid]); ft = m.mesh_facetexcoord[fa: fa + int(m.mesh_facenum[mid])]
    h, w = int(m.tex_height[tid]), int(m.tex_width[tid]); ch = int(m.tex_nchannel[tid]) if hasattr(m, "tex_nchannel") else 3
    ta = int(m.tex_adr[tid]); img = m.tex_data[ta: ta + h * w * ch].reshape(h, w, ch)[..., :3].astype(np.float64) / 255.0
    P = uv[ft]                                                       # (T,3,2)
    S = np.concatenate([P, (P + np.roll(P, -1, 1)) / 2, P.mean(1, keepdims=True)], 1)   # (T,7,2)
    vv = 1.0 - S[..., 1] if vflip else S[..., 1]
    x = np.floor(S[..., 0] * w).astype(np.int64) % w; y = np.floor(vv * h).astype(np.int64) % h
    c = img[y, x].mean(1)
    if c.shape[1] == 1:
        c = np.repeat(c, 3, 1)
    return c * geom_color(m, g, with_tex=False)[:3]


def geom_color(m, g, _cache={}, with_tex=True):
    """base colour like MuJoCo's own shading input: material rgba (if the geom rgba is the default grey) x mean texel"""
    rgba = m.geom_rgba[g].astype(np.float64).copy()
    mat = int(m.geom_matid[g])
    if mat >= 0:
        if np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]):
            rgba = m.mat_rgba[mat].astype(np.float64).copy()
        tid = _tex_id(m, mat)
        if tid >= 0 and with_tex:
            key = (id(m), tid)
            if key not in _cache:
                n = int(m.tex_height[tid]) * int(m.tex_width[tid]); ch = int(m.tex_nchannel[tid]) if hasattr(m, "tex_nchannel") else 3
                a = int(m.tex_adr[tid]); d = m.tex_data[a: a + n * ch].reshape(n, ch)[:, :3]
                _cache[key] = d.reshape(-1, d.shape[1]).mean(0) / 255.0
            tc = _cache[key]
            rgba[:3] = rgba[:3] * (tc if len(tc) == 3 else tc[0])
    return rgba


class Dumper:
    def __init__(self, m, d, cams, H, W, visible_groups=(1, 2), robot_prefix=("robot", "gripper", "mount", "mobilebase"),
                 min_alpha=0.01, vopt_hook=None):
        self.m, self.d, self.cams, self.H, self.W = m, d, list(cams), H, W
        self.vopt = mujoco.MjvOption()
        for k in range(6):
            self.vopt.geomgroup[k] = 1 if k in visible_groups else 0
        for k in range(6):
            self.vopt.sitegroup[k] = 0
        if vopt_hook:
            vopt_hook(self.vopt)
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
        self.ren = mujoco.Renderer(m, H, W)
        # ---- static geometry, one entity per body that owns at least one exported geom
        name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
        V, F, vobj, tobj, ta, tg, ta2 = [], [], [], [], [], [], []
        self.n_uv_geoms = 0
        ent_of_body, ent_names, self.geoms, self.skipped = {}, [], [], []
        nv = 0
        for g in range(m.ngeom):
            if int(m.geom_group[g]) not in visible_groups:
                continue
            col = geom_color(m, g)
            if col[3] < min_alpha:
                self.skipped.append((g, "alpha0")); continue
            mesh = geom_mesh(m, g)
            if mesh is None:
                self.skipped.append((g, f"type{int(m.geom_type[g])}")); continue
            v, f = mesh
            b = int(m.geom_bodyid[g])
            if b not in ent_of_body:
                ent_of_body[b] = len(ent_names); ent_names.append(name(b))
            e = ent_of_body[b]
            v = v @ _quat2mat(m.geom_quat[g]).T + m.geom_pos[g]      # geom-local -> body-local
            V.append(v); F.append(f + nv); vobj.append(np.full(len(v), e)); tobj.append(np.full(len(f), e))
            tcol = mesh_tri_color(m, g)
            if tcol is None:
                ta.append(np.tile(col[:3], (len(f), 1))); ta2.append(ta[-1])
            else:
                ta.append(tcol); ta2.append(mesh_tri_color(m, g, vflip=True)); self.n_uv_geoms += 1
            tg.append(np.full(len(f), g)); nv += len(v)
            self.geoms.append(g)
        self.ent_bodies = np.array(sorted(ent_of_body, key=ent_of_body.get))
        self.body2ent = np.full(m.nbody, -1, np.int32)
        for b, e in ent_of_body.items():
            self.body2ent[b] = e
        # class: robot by name prefix of the body or any ancestor; movable object = has a free joint up the chain
        cls = []
        for b in self.ent_bodies:
            c, x, robot, free = 0, int(b), False, False
            while x > 0:
                n = name(x)
                if n.startswith(tuple(robot_prefix)):
                    robot = True
                ja, jn = int(m.body_jntadr[x]), int(m.body_jntnum[x])
                if jn > 0 and any(int(m.jnt_type[j]) == 0 for j in range(ja, ja + jn)):
                    free = True
                x = int(m.body_parentid[x])
            cls.append(1 if robot else (2 if free else 0))
        self.static = dict(V=np.concatenate(V), F=np.concatenate(F).astype(np.int32), vobj=np.concatenate(vobj).astype(np.int32),
                           tri_obj=np.concatenate(tobj).astype(np.int32), tri_albedo=np.concatenate(ta).astype(np.float32), tri_albedo_vflip=np.concatenate(ta2).astype(np.float32),
                           tri_geom=np.concatenate(tg).astype(np.int32), ent_names=np.array(ent_names), ent_cls=np.array(cls, np.int32),
                           geom_ids=np.array(self.geoms, np.int32), geom_kind=m.geom_type[self.geoms].astype(np.int32),
                           near=float(m.vis.map.znear * m.stat.extent))
        self.fr = dict(poses=[], **{f"cam/{c}/Twc": [] for c in self.cams}, **{f"gt/{c}/{k}": [] for c in self.cams for k in ("rgb", "seg_ent", "seg_geom")})
        self.K = {}
        for c in self.cams:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
            assert cid >= 0, c
            fy = 0.5 * H / np.tan(np.deg2rad(float(m.cam_fovy[cid])) / 2)
            self.K[c] = np.array([fy, fy, W / 2.0, H / 2.0])
        self.seen_unexported = {}

    def frame(self):
        m, d = self.m, self.d
        P = np.tile(np.eye(4), (len(self.ent_bodies), 1, 1))
        P[:, :3, :3] = d.xmat[self.ent_bodies].reshape(-1, 3, 3)
        P[:, :3, 3] = d.xpos[self.ent_bodies]
        self.fr["poses"].append(P)
        gset = set(self.geoms)
        for c in self.cams:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
            T = np.eye(4); T[:3, :3] = d.cam_xmat[cid].reshape(3, 3); T[:3, 3] = d.cam_xpos[cid]
            self.fr[f"cam/{c}/Twc"].append(T @ np.diag([1, -1, -1, 1.0]))          # MuJoCo camera = OpenGL (-z forward, +y up)
            self.ren.disable_segmentation_rendering()
            self.ren.update_scene(d, camera=c, scene_option=self.vopt)
            self.fr[f"gt/{c}/rgb"].append(self.ren.render().copy())
            self.ren.enable_segmentation_rendering()
            self.ren.update_scene(d, camera=c, scene_option=self.vopt)
            s = self.ren.render()
            oid, otype = s[..., 0].astype(np.int64), s[..., 1]
            isg = otype == int(mujoco.mjtObj.mjOBJ_GEOM)
            sg = np.where(isg, oid, -1).astype(np.int32)
            se = np.where(isg, self.body2ent[m.geom_bodyid[np.clip(oid, 0, m.ngeom - 1)]], -1).astype(np.int32)
            for g in np.unique(sg[sg >= 0]):
                if int(g) not in gset:
                    self.seen_unexported[int(g)] = self.seen_unexported.get(int(g), 0) + int((sg == g).sum())
            nong = (~isg) & (oid >= 0) & (otype > 0)
            if nong.any():
                self.seen_unexported["non-geom"] = self.seen_unexported.get("non-geom", 0) + int(nong.sum())
            self.fr[f"gt/{c}/seg_ent"].append(se); self.fr[f"gt/{c}/seg_geom"].append(sg)

    def save(self, path, extra=None):
        out = dict(self.static)
        for k, v in self.fr.items():
            out[k] = np.stack(v)
        for c in self.cams:
            out[f"cam/{c}/K"] = self.K[c]
        out["HW"] = np.array([self.H, self.W])
        if extra:
            out.update(extra)
        np.savez_compressed(path, **out)
        m = self.m
        gname = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}") if isinstance(g, int) else g
        kinds = self.static["geom_kind"]; tg = self.static["tri_geom"]; cls = self.static["ent_cls"][self.static["tri_obj"]]
        ismesh = np.isin(tg, self.static["geom_ids"][kinds == int(G.mjGEOM_MESH)])
        rep = dict(frames=len(self.fr["poses"]), geoms_uv_textured=self.n_uv_geoms, entities=len(self.ent_bodies), geoms_exported=len(self.geoms),
                   geoms_mesh=int((kinds == int(G.mjGEOM_MESH)).sum()), geoms_primitive=int((kinds != int(G.mjGEOM_MESH)).sum()),
                   tris_total=int(len(tg)), tris_mesh=int(ismesh.sum()),
                   tris_robot=int((cls == 1).sum()), tris_object=int((cls == 2).sum()), tris_scene=int((cls == 0).sum()),
                   ent_robot=int((self.static["ent_cls"] == 1).sum()), ent_object=int((self.static["ent_cls"] == 2).sum()),
                   skipped=[(gname(int(g)), why) for g, why in self.skipped][:40], n_skipped=len(self.skipped),
                   seen_but_not_exported={gname(k): v for k, v in self.seen_unexported.items()},
                   ngeom_model=int(m.ngeom), nmesh_model=int(m.nmesh), near=self.static["near"])
        return rep
