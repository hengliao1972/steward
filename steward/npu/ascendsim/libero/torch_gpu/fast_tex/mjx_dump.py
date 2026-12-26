"""bench_full: generic MuJoCo geometry/pose/GT recorder shared by LIBERO, RoboCasa and other MuJoCo benchmarks.
Differences from code/bench_probe/mj_dump.py (which is left untouched):
  * visible geom/site groups are taken from the benchmark's own render option (vopt), so GT = exactly what the benchmark draws;
  * visible sites (alpha > min_alpha) are exported as geometry too;
  * rendering is delegated to a callback render(cam, seg) -> upright image (so robosuite's own render context is used);
  * static geometry (pack) is separated from the per-frame record.
entity = MuJoCo body. ent index e (0-based); images store e+1, 0 = background / not exported."""
import os as _os  # path roots come from environment variables, see PATHS.md
ASCENDSIM_WORK = _os.environ.get("ASCENDSIM_WORK", "/opt/ascendsim/work")
def _ascendsim_lib(_d=None):  # common/lib of this repository, found by walking up from this file
    _d = _d or _os.path.dirname(_os.path.abspath(globals().get("__file__") or _os.path.join(_os.getcwd(), "_")))
    while not _os.path.isdir(_os.path.join(_d, "common", "lib")) and _os.path.dirname(_d) != _d: _d = _os.path.dirname(_d)
    _l, _e = _os.path.join(_d, "common", "lib"), _os.environ.get("ASCENDSIM_LIB")
    if _e and _os.path.isdir(_e) and _os.path.isdir(_l) and _os.path.samefile(_e, _l): return _e
    return _l if _os.path.isdir(_l) else (_e or "common/lib")
ASCENDSIM_LIB = _ascendsim_lib(); _os.environ.setdefault("ASCENDSIM_LIB", ASCENDSIM_LIB)
import os, sys, hashlib
import numpy as np, mujoco
sys.path.insert(0, (ASCENDSIM_LIB + "/bench_probe"))
import mj_dump as MD

G = mujoco.mjtGeom


def site_mesh(m, s):
    t = int(m.site_type[s]); z = m.site_size[s]
    if t == G.mjGEOM_BOX: return MD._box(*z)
    if t == G.mjGEOM_SPHERE: return MD._sphere(z[0], z[0], z[0])
    if t == G.mjGEOM_ELLIPSOID: return MD._sphere(*z)
    if t == G.mjGEOM_CYLINDER: return MD._cyl(z[0], z[1])
    if t == G.mjGEOM_CAPSULE: return MD._capsule(z[0], z[1])
    return None


def site_color(m, s):
    rgba = m.site_rgba[s].astype(np.float64).copy(); mat = int(m.site_matid[s])
    if mat >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]):
        rgba = m.mat_rgba[mat].astype(np.float64).copy()
    return rgba


def build_pack(m, vopt, robot_prefix=("robot", "gripper", "mount", "mobilebase"), min_alpha=0.01, *,
               deferred=False, cylinder_slices=20):
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
    gg = [k for k in range(6) if vopt.geomgroup[k]]; sg = [k for k in range(6) if vopt.sitegroup[k]]
    V, F, vobj, tobj, ta, ta2, tg = [], [], [], [], [], [], []
    ent_of_body, ent_names, skipped = {}, [], []
    geom2ent = np.full(m.ngeom, -1, np.int32); site2ent = np.full(max(m.nsite, 1), -1, np.int32)
    nv = 0; n_uv = 0; n_geom = n_site = 0

    def add(v, f, b, col, tcol, tcol2, code):
        nonlocal nv
        if b not in ent_of_body:
            ent_of_body[b] = len(ent_names); ent_names.append(name(b))
        e = ent_of_body[b]
        V.append(v); F.append(f + nv); vobj.append(np.full(len(v), e)); tobj.append(np.full(len(f), e))
        if not deferred:
            ta.append(np.tile(col[:3], (len(f), 1)) if tcol is None else tcol)
            ta2.append(ta[-1] if tcol2 is None else tcol2)
        tg.append(np.full(len(f), code)); nv += len(v)
        return e

    for g in range(m.ngeom):
        if int(m.geom_group[g]) not in gg: continue
        col = MD.geom_color(m, g, with_tex=not deferred)
        if col[3] < min_alpha: skipped.append((f"g{g}", "alpha0")); continue
        mesh = MD.geom_mesh(m, g, cylinder_slices=cylinder_slices)
        if mesh is None: skipped.append((f"g{g}", f"type{int(m.geom_type[g])}")); continue
        v, f = mesh
        v = v @ MD._quat2mat(m.geom_quat[g]).T + m.geom_pos[g]
        tc = None if deferred else MD.mesh_tri_color(m, g)
        tc2 = MD.mesh_tri_color(m, g, vflip=True) if tc is not None else None
        n_uv += tc is not None
        geom2ent[g] = add(v, f, int(m.geom_bodyid[g]), col, tc, tc2, g); n_geom += 1
    for s in range(m.nsite):
        if int(m.site_group[s]) not in sg: continue
        col = site_color(m, s)
        if col[3] < min_alpha: skipped.append((f"s{s}", "alpha0")); continue
        mesh = site_mesh(m, s)
        if mesh is None: skipped.append((f"s{s}", f"type{int(m.site_type[s])}")); continue
        v, f = mesh
        v = v @ MD._quat2mat(m.site_quat[s]).T + m.site_pos[s]
        site2ent[s] = add(v, f, int(m.site_bodyid[s]), col, None, None, -1 - s); n_site += 1
    ent_bodies = np.array(sorted(ent_of_body, key=ent_of_body.get))
    cls = []
    for b in ent_bodies:
        x, robot, free = int(b), False, False
        while x > 0:
            if name(x).startswith(tuple(robot_prefix)): robot = True
            ja, jn = int(m.body_jntadr[x]), int(m.body_jntnum[x])
            if jn > 0 and any(int(m.jnt_type[j]) == 0 for j in range(ja, ja + jn)): free = True
            x = int(m.body_parentid[x])
        cls.append(1 if robot else (2 if free else 0))
    pack = dict(V=np.concatenate(V), F=np.concatenate(F).astype(np.int32), vobj=np.concatenate(vobj).astype(np.int32),
                tri_obj=np.concatenate(tobj).astype(np.int32), tri_geom=np.concatenate(tg).astype(np.int32),
                obj_inst=np.arange(len(ent_names), dtype=np.int32), ent_names=np.array(ent_names), ent_cls=np.array(cls, np.int32),
                near=np.float64(m.vis.map.znear * m.stat.extent))
    if deferred:
        # T4 samples the original textures. No preview colors or offline statistics are consumed.
        return pack, dict(entities=len(ent_names), skipped=skipped[:30]), dict(ent_bodies=ent_bodies)
    pack.update(tri_albedo=np.concatenate(ta).astype(np.float32), tri_albedo_vflip=np.concatenate(ta2).astype(np.float32))
    h = hashlib.sha1()
    for k in ("V", "F", "vobj", "tri_albedo"): h.update(np.ascontiguousarray(pack[k]).tobytes())
    h.update("|".join(ent_names).encode())
    info = dict(hash=h.hexdigest()[:12], entities=len(ent_names), geoms=n_geom, sites=n_site, geoms_uv_textured=int(n_uv), tris=int(len(pack["F"])),
                tris_robot=int((np.array(cls)[pack["tri_obj"]] == 1).sum()), tris_object=int((np.array(cls)[pack["tri_obj"]] == 2).sum()),
                tris_scene=int((np.array(cls)[pack["tri_obj"]] == 0).sum()), n_skipped=len(skipped), skipped=skipped[:30],
                geomgroups=gg, sitegroups=sg, near=float(pack["near"]))
    return pack, info, dict(ent_bodies=ent_bodies, geom2ent=geom2ent, site2ent=site2ent)


def mat2pose7(R, t):
    q = np.zeros(4)
    out = np.zeros((len(R), 7), np.float32)
    for i in range(len(R)):
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R[i]).reshape(9)); out[i, :3] = t[i]; out[i, 3:] = q
    return out


def pose7_to_mat(p):
    """(…,7) xyz + wxyz -> (…,4,4) float64"""
    p = np.asarray(p, np.float64); q = p[..., 3:] / np.linalg.norm(p[..., 3:], axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    M = np.zeros(p.shape[:-1] + (4, 4)); M[..., 3, 3] = 1
    M[..., 0, 0] = 1 - 2 * (y * y + z * z); M[..., 0, 1] = 2 * (x * y - w * z); M[..., 0, 2] = 2 * (x * z + w * y)
    M[..., 1, 0] = 2 * (x * y + w * z); M[..., 1, 1] = 1 - 2 * (x * x + z * z); M[..., 1, 2] = 2 * (y * z - w * x)
    M[..., 2, 0] = 2 * (x * z - w * y); M[..., 2, 1] = 2 * (y * z + w * x); M[..., 2, 2] = 1 - 2 * (x * x + y * y)
    M[..., :3, 3] = p[..., :3]
    return M


class Recorder:
    """per-trajectory frame recorder. render(cam, seg) must return an UPRIGHT image: rgb (H,W,3) u8, or seg (H,W,2) [objtype, objid]."""
    def __init__(self, m, d, aux, cams, H, W, render):
        self.m, self.d, self.aux, self.cams, self.H, self.W, self.render = m, d, aux, list(cams), H, W, render
        self.cid = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in self.cams}
        assert all(v >= 0 for v in self.cid.values()), self.cid
        self.pose, self.Twc = [], {c: [] for c in self.cams}
        self.rgb, self.seg = {c: [] for c in self.cams}, {c: [] for c in self.cams}
        self.unexp = {}

    def K(self, c):
        fy = 0.5 * self.H / np.tan(np.deg2rad(float(self.m.cam_fovy[self.cid[c]])) / 2)
        return np.array([[fy, 0, self.W / 2.0], [0, fy, self.H / 2.0], [0, 0, 1.0]])

    def frame(self):
        m, d, eb = self.m, self.d, self.aux["ent_bodies"]
        self.pose.append(mat2pose7(d.xmat[eb].reshape(-1, 3, 3), d.xpos[eb]))
        for c in self.cams:
            cid = self.cid[c]
            T = np.eye(4); T[:3, :3] = d.cam_xmat[cid].reshape(3, 3); T[:3, 3] = d.cam_xpos[cid]
            self.Twc[c].append(T @ np.diag([1, -1, -1, 1.0]))
            self.rgb[c].append(np.ascontiguousarray(self.render(c, False)))
            s = self.render(c, True); ot, oi = s[..., 0], s[..., 1]
            isg, iss = ot == int(mujoco.mjtObj.mjOBJ_GEOM), ot == int(mujoco.mjtObj.mjOBJ_SITE)
            e = np.full(ot.shape, -1, np.int32)
            e[isg] = self.aux["geom2ent"][oi[isg]]; e[iss] = self.aux["site2ent"][oi[iss]]
            bad = (e < 0) & (ot >= 0) & (oi >= 0)
            if bad.any():
                for t_, i_ in set(zip(ot[bad].tolist(), oi[bad].tolist())):
                    k = f"{t_}:{i_}"; self.unexp[k] = self.unexp.get(k, 0) + int(((ot == t_) & (oi == i_)).sum())
            self.seg[c].append((e + 1).astype(np.uint16))

    def save(self, out):
        os.makedirs(out, exist_ok=True)
        np.save(f"{out}/ent_pose.npy", np.stack(self.pose))
        cz = {}
        for c in self.cams:
            cz[f"{c}/K"] = self.K(c); cz[f"{c}/Twc_cv"] = np.stack(self.Twc[c])
            os.makedirs(f"{out}/{c}", exist_ok=True)
            np.savez_compressed(f"{out}/{c}/gt.npz", rgb=np.stack(self.rgb[c]), seg=np.stack(self.seg[c]))
        np.savez(f"{out}/cams.npz", **cz)
        return dict(num_frames=len(self.pose), seen_but_not_exported=self.unexp)


def hide_invisible(m, vopt, min_alpha=0.01):
    """alpha~0 geoms/sites are invisible in RGB but still drawn by MuJoCo's segmentation pass; move them to a hidden group
    (rendering-only attribute) so the segmentation GT shows what the RGB shows. Returns how many were moved."""
    hg = [k for k in range(6) if not vopt.geomgroup[k]]; hs = [k for k in range(6) if not vopt.sitegroup[k]]
    ng = ns = 0
    for g in range(m.ngeom):
        if vopt.geomgroup[int(m.geom_group[g])] and MD.geom_color(m, g, with_tex=False)[3] < min_alpha and hg:
            m.geom_group[g] = hg[0]; ng += 1
    for s in range(m.nsite):
        if vopt.sitegroup[int(m.site_group[s])] and site_color(m, s)[3] < min_alpha and hs:
            m.site_group[s] = hs[0]; ns += 1
    return ng, ns
