# mujoco_export.py - shared MuJoCo scene export: per-triangle UVs / cube dirs / rgba / normals / materials, texture images, lights.
# numpy + mujoco only (CPU); used by libero*/torch/export_scene.py.
# Reuse: build_texpack(m, vopt, pack), export_lights(m, d), export_materials(m), save_texpack(path, out).
"""textex_rev1 / MuJoCo family, shared CPU-side export (numpy + mujoco only; runs in the simulator's own python env).
Given the SAME MjModel + MjvOption that code/bench_full/mjx_dump.build_pack used, build_texpack() walks geoms/sites in the same
order and returns per-triangle texture / material data aligned 1:1 with pack["F"] of the existing geometry pack (same hash).

Mapping rules = MuJoCo 3.3.2 src/render/render_gl3.c settexture() + render_context.c (copies in mj/_ref/):
  * colour  : geom rgba unless it is the default (0.5,0.5,0.5,1) and the geom has a material -> material rgba. GL_MODULATE: final = texel/255 x rgba.
              No gamma anywhere (MuJoCo uploads GL_RGB, no sRGB).
  * mesh with texcoords (geom->texcoord): explicit UVs mesh_texcoord[mesh_facetexcoord]; texrepeat is NOT applied. row = v*h of tex_data, no flip.
  * 2D texture, no texcoords (texgen, object-linear):  s = 0.5*scl0*x - 0.5 ; t = -0.5*scl1*y - 0.5   with x,y in geom-local metres and
        scl = texrepeat (texuniform=1)    or    texrepeat / geom_size[:2] (texuniform=0; "repeat N times over the geom").   (size<=0 -> no division)
  * cube texture (mjTEXTURE_CUBE): lookup direction d (object-linear):
        primitive: d = x/size (texuniform=0) or x (texuniform=1);   mesh: d = x (texuniform=0) or x*size (texuniform=1).
        face/major-axis rule = OpenGL cube map; tex_data holds 6 faces stacked (+X,-X,+Y,-Y,+Z,-Z) when height = 6*width, or one square
        image used for all 6 faces. Cube textures clamp to edge; 2D textures repeat. Both are mip-mapped trilinear in MuJoCo (no anisotropy).
  * skybox textures are background only (not exported as geometry; listed in tex_meta).
  * sites: flat site/material rgba (site textures are ignored - noted in info['site_textured']).
Outputs (dict of arrays, T = number of triangles of the pack):
  tri_mode u8 (0 flat, 1 2D uv, 2 cube), tri_kind u8 (0 flat, 1 mesh UV, 2 texgen 2D, 3 cube), tri_tex i16 (index into tex list, -1), tri_uv f32 (T,3,2), tri_dir f32 (T,3,3) cube directions,
  tri_rgba f32 (T,4), tri_n f32 (T,3,3) per-corner normals in the ENTITY(body) frame (mesh_normal / analytic for primitives; MuJoCo shades with these),
  tri_mat f32 (T,4) = specular, shininess, reflectance, emission (mjvGeom defaults 0.5,0.5,0,0 when no material), tri_matid i32,
  tex_<k> u8 (h,w,3) images (cube faces are separate images), tex_meta json, lights json, materials json."""
import os as _os  # path roots come from environment variables, see PATHS.md
ASCENDSIM_WORK = _os.environ.get("ASCENDSIM_WORK", "/opt/ascendsim/work")
def _ascendsim_lib(_d=None):  # common/lib of this repository, found by walking up from this file
    _d = _d or _os.path.dirname(_os.path.abspath(globals().get("__file__") or _os.path.join(_os.getcwd(), "_")))
    while not _os.path.isdir(_os.path.join(_d, "common", "lib")) and _os.path.dirname(_d) != _d: _d = _os.path.dirname(_d)
    _l, _e = _os.path.join(_d, "common", "lib"), _os.environ.get("ASCENDSIM_LIB")
    if _e and _os.path.isdir(_e) and _os.path.isdir(_l) and _os.path.samefile(_e, _l): return _e
    return _l if _os.path.isdir(_l) else (_e or "common/lib")
ASCENDSIM_LIB = _ascendsim_lib(); _os.environ.setdefault("ASCENDSIM_LIB", ASCENDSIM_LIB)
import os, sys, json
import numpy as np, mujoco
P2R = ASCENDSIM_WORK
sys.path[:0] = [f"{ASCENDSIM_LIB}/bench_full", f"{ASCENDSIM_LIB}/bench_probe"]
import mj_dump as MD, mjx_dump as MX
G = mujoco.mjtGeom
RGB_ROLE = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
PRIM_SCALED = (int(G.mjGEOM_BOX), int(G.mjGEOM_SPHERE), int(G.mjGEOM_ELLIPSOID), int(G.mjGEOM_CYLINDER), int(G.mjGEOM_CAPSULE), int(G.mjGEOM_PLANE))


def mjv_size(m, g):
    """mjvGeom.size as the renderer sees it"""
    t = int(m.geom_type[g]); s = m.geom_size[g].astype(np.float64)
    if t == G.mjGEOM_SPHERE: return np.array([s[0], s[0], s[0]])
    if t in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE): return np.array([s[0], s[0], s[1]])
    if t == G.mjGEOM_PLANE: return np.array([s[0], s[1], 1.0])
    return s.copy()


def tex_image(m, tid):
    h, w = int(m.tex_height[tid]), int(m.tex_width[tid]); ch = int(m.tex_nchannel[tid]) if hasattr(m, "tex_nchannel") else 3
    a = int(m.tex_adr[tid]); img = np.asarray(m.tex_data[a: a + h * w * ch]).reshape(h, w, ch)
    if ch == 1: img = np.repeat(img, 3, 2)
    return np.ascontiguousarray(img[..., :3]), ch


def geom_material(m, g):
    """-> rgba(4), matid, texid(RGB role), [specular, shininess, reflectance, emission]"""
    rgba = m.geom_rgba[g].astype(np.float64).copy(); mat = int(m.geom_matid[g]); tid = -1
    pr = [0.5, 0.5, 0.0, 0.0]
    if mat >= 0:
        if np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]): rgba = m.mat_rgba[mat].astype(np.float64).copy()
        tid = MD._tex_id(m, mat)
        pr = [float(m.mat_specular[mat]), float(m.mat_shininess[mat]), float(m.mat_reflectance[mat]), float(m.mat_emission[mat])]
    return rgba, mat, tid, pr


def prim_corner_normals(t, v, f, size):
    """analytic per-corner normals (geom-local) for the tessellations of mj_dump (box / plane / sphere / ellipsoid / cylinder / capsule)"""
    P = v[f]; fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-30
    flat = np.repeat(fn[:, None], 3, 1)
    if t in (int(G.mjGEOM_BOX), int(G.mjGEOM_PLANE)): return flat
    if t in (int(G.mjGEOM_SPHERE), int(G.mjGEOM_ELLIPSOID)):
        s = np.array([size[0]] * 3) if t == int(G.mjGEOM_SPHERE) else np.asarray(size, float)
        n = P / (s * s); return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-30)
    if t == int(G.mjGEOM_CYLINDER):
        n = P.copy(); n[..., 2] = 0; n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-30
        cap = np.abs(fn[:, 2]) > 0.9
        n[cap] = flat[cap]; return n
    if t == int(G.mjGEOM_CAPSULE):
        n = P.copy(); h = size[1]; n[..., 2] = n[..., 2] - np.clip(n[..., 2], -h, h); z0 = np.linalg.norm(n, axis=2, keepdims=True) < 1e-12
        n = np.where(z0, flat, n); return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-30)
    return flat


def build_texpack(m, vopt, pack=None, min_alpha=0.01, *, deferred=False, cylinder_slices=20):
    gg = [k for k in range(6) if vopt.geomgroup[k]]; sg = [k for k in range(6) if vopt.sitegroup[k]]
    mode, ttex, uvs, dirs, rgbas, nrm, mats, matids = [], [], [], [], [], [], [], []; kinds = []
    texlist, texslot = [], {}          # texlist: dict(mj_texid, type, slots[1 or 6]); images: list of (h,w,3)
    images = []; problems = []; n_site_tex = 0; stats = dict(flat=0, mesh_uv=0, texgen2d=0, cube=0)

    def get_tex(tid):
        if tid in texslot: return texslot[tid]
        img, ch = tex_image(m, tid); ty = int(m.tex_type[tid]); h, w = img.shape[:2]
        if ty == int(mujoco.mjtTexture.mjTEXTURE_2D):
            slots = [len(images)]; images.append(img)
        else:
            if h == w: slots = [len(images)] * 6; images.append(img)
            else:
                slots = [len(images) + i for i in range(6)]
                for i in range(6): images.append(np.ascontiguousarray(img[i * w:(i + 1) * w]))
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, tid) or f"tex{tid}"
        path = ""
        try:
            pa = int(m.tex_pathadr[tid])
            if pa >= 0: path = bytes(m.paths[pa:]).split(b"\0")[0].decode()
        except Exception: pass
        texslot[tid] = len(texlist)
        texlist.append(dict(mj_texid=int(tid), name=name, type=("2d", "cube", "skybox")[ty], h=h, w=w, nchannel=ch, slots=slots, file=path))
        if not deferred:
            pixels = img.reshape(-1, 3)
            texlist[-1].update(mean_rgb=np.round(pixels.mean(0) / 255, 4).tolist(),
                               std_rgb=round(float(pixels.std(0).mean() / 255), 4))
        return texslot[tid]

    for g in range(m.ngeom):
        if int(m.geom_group[g]) not in gg: continue
        col = MD.geom_color(m, g, with_tex=False)
        if col[3] < min_alpha: continue
        mesh = MD.geom_mesh(m, g, cylinder_slices=cylinder_slices)
        if mesh is None: continue
        v, f = mesh; nf = len(f); t = int(m.geom_type[g]); R = MD._quat2mat(m.geom_quat[g])
        rgba, mat, tid, pr = geom_material(m, g); size = mjv_size(m, g)
        uv = np.zeros((nf, 3, 2), np.float32); dr = np.zeros((nf, 3, 3), np.float32); md = 0; ts = -1; kd = 0
        P = v[f]                                                # (nf,3,3) geom-local metres
        ismesh = t == int(G.mjGEOM_MESH)
        if ismesh:
            mid = int(m.geom_dataid[g]); na = int(m.mesh_normaladr[mid]); fa = int(m.mesh_faceadr[mid])
            try:
                cn = m.mesh_normal[na: na + int(m.mesh_normalnum[mid])].astype(np.float64)[m.mesh_facenormal[fa: fa + nf]]
            except Exception:
                cn = prim_corner_normals(int(G.mjGEOM_BOX), v, f, size)
        else:
            cn = prim_corner_normals(t, v, f, m.geom_size[g])
        if tid >= 0:
            ty = int(m.tex_type[tid]); rep = m.mat_texrepeat[mat].astype(np.float64); uni = bool(m.mat_texuniform[mat])
            has_tc = ismesh and int(m.mesh_texcoordadr[int(m.geom_dataid[g])]) >= 0
            if ty == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
                problems.append(dict(geom=g, why="skybox texture on a geom - treated as cube")); ty = int(mujoco.mjtTexture.mjTEXTURE_CUBE)
            if has_tc and ty == int(mujoco.mjtTexture.mjTEXTURE_2D):
                mid = int(m.geom_dataid[g]); a = int(m.mesh_texcoordadr[mid]); fa = int(m.mesh_faceadr[mid])
                tc = m.mesh_texcoord[a: a + int(m.mesh_texcoordnum[mid])].astype(np.float32)
                uv = tc[m.mesh_facetexcoord[fa: fa + nf]]; md = 1; kd = 1; stats["mesh_uv"] += 1
            elif ty == int(mujoco.mjtTexture.mjTEXTURE_2D):
                scl = rep.copy()
                if not uni:
                    for k in (0, 1):
                        if size[k] > 0: scl[k] = scl[k] / max(size[k], 1e-15)
                if t == int(G.mjGEOM_PLANE) and (m.geom_size[g][0] <= 0 or m.geom_size[g][1] <= 0):
                    problems.append(dict(geom=g, why="infinite plane with 2D texture: MuJoCo re-centres the texture on the camera; exported with the static mapping"))
                    scl = rep.copy()
                uv[..., 0] = 0.5 * scl[0] * P[..., 0] - 0.5; uv[..., 1] = -0.5 * scl[1] * P[..., 1] - 0.5; md = 1; kd = 2; stats["texgen2d"] += 1
            else:
                if ismesh: d = P * size if uni else P
                else: d = P if uni else P / np.maximum(size, 1e-15)
                if t == int(G.mjGEOM_CAPSULE): problems.append(dict(geom=g, why="cube texture on capsule: non-uniform pre-scaling approximated"))
                dr = d.astype(np.float32); md = 2; kd = 3; stats["cube"] += 1
            ts = get_tex(tid)
        else:
            stats["flat"] += 1
        mode.append(np.full(nf, md, np.uint8)); ttex.append(np.full(nf, ts, np.int16)); uvs.append(uv); dirs.append(dr); kinds.append(np.full(nf, kd, np.uint8))
        rgbas.append(np.tile(rgba, (nf, 1))); nrm.append(cn @ R.T); mats.append(np.tile(pr, (nf, 1))); matids.append(np.full(nf, mat, np.int32))
    for s in range(m.nsite):
        if int(m.site_group[s]) not in sg: continue
        col = MX.site_color(m, s)
        if col[3] < min_alpha: continue
        mesh = MX.site_mesh(m, s)
        if mesh is None: continue
        v, f = mesh; nf = len(f); R = MD._quat2mat(m.site_quat[s]); mat = int(m.site_matid[s]); pr = [0.5, 0.5, 0.0, 0.0]
        if mat >= 0:
            pr = [float(m.mat_specular[mat]), float(m.mat_shininess[mat]), float(m.mat_reflectance[mat]), float(m.mat_emission[mat])]
            n_site_tex += int(MD._tex_id(m, mat) >= 0)
        cn = prim_corner_normals(int(m.site_type[s]), v, f, m.site_size[s])
        mode.append(np.zeros(nf, np.uint8)); ttex.append(np.full(nf, -1, np.int16)); uvs.append(np.zeros((nf, 3, 2), np.float32)); dirs.append(np.zeros((nf, 3, 3), np.float32)); kinds.append(np.zeros(nf, np.uint8))
        rgbas.append(np.tile(col, (nf, 1))); nrm.append(cn @ R.T); mats.append(np.tile(pr, (nf, 1))); matids.append(np.full(nf, mat, np.int32))
    out = dict(tri_mode=np.concatenate(mode), tri_tex=np.concatenate(ttex), tri_uv=np.concatenate(uvs), tri_dir=np.concatenate(dirs),
               tri_rgba=np.concatenate(rgbas).astype(np.float32), tri_n=np.concatenate(nrm).astype(np.float32),
               tri_mat=np.concatenate(mats).astype(np.float32), tri_matid=np.concatenate(matids), tri_kind=np.concatenate(kinds))
    if pack is not None:
        assert len(out["tri_mode"]) == len(pack["F"]), (len(out["tri_mode"]), len(pack["F"]))
    for i, im in enumerate(images): out[f"tex_{i}"] = im
    sky = [dict(mj_texid=int(t), name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, t) or "", h=int(m.tex_height[t]), w=int(m.tex_width[t]))
           for t in range(m.ntex) if int(m.tex_type[t]) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX)]
    info = dict(n_images=len(images), textures=texlist, skybox=sky, geoms=stats, site_textured=n_site_tex, problems=problems,
                tris=int(len(out["tri_mode"])), tris_textured=int((out["tri_mode"] > 0).sum()), mujoco=mujoco.__version__)
    out["tex_meta"] = np.array(json.dumps(info)); out["lights"] = np.array(json.dumps(export_lights(m)))
    out["materials"] = np.array(json.dumps(export_materials(m)))
    return out, info


def _l(x): return np.round(np.asarray(x, np.float64), 6).tolist()


def export_lights(m, d=None):
    """every light of the model + headlight + global visual settings that enter MuJoCo's shading / shadow maps"""
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    L = []
    for i in range(m.nlight):
        e = dict(id=i, name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_LIGHT, i) or f"light{i}", pos_local=_l(m.light_pos[i]), dir_local=_l(m.light_dir[i]),
                 body=name(m.light_bodyid[i]), bodyid=int(m.light_bodyid[i]), mode=int(m.light_mode[i]), castshadow=bool(m.light_castshadow[i]),
                 active=bool(m.light_active[i]), attenuation=_l(m.light_attenuation[i]), cutoff_deg=float(m.light_cutoff[i]), exponent=float(m.light_exponent[i]),
                 ambient=_l(m.light_ambient[i]), diffuse=_l(m.light_diffuse[i]), specular=_l(m.light_specular[i]))
        if hasattr(m, "light_directional"): e["directional"] = bool(m.light_directional[i]); e["type"] = "directional" if e["directional"] else "spot"
        if hasattr(m, "light_type"): e["type_id"] = int(m.light_type[i]); e["directional"] = e["type_id"] == 1; e["type"] = {0: "spot", 1: "directional", 2: "point", 3: "image"}.get(e["type_id"], "?")
        for k in ("light_bulbradius", "light_intensity", "light_range"):
            if hasattr(m, k): e[k[6:]] = float(getattr(m, k)[i])
        if d is not None: e["pos_world"] = _l(d.light_xpos[i]); e["dir_world"] = _l(d.light_xdir[i])
        L.append(e)
    hl = m.vis.headlight
    return dict(lights=L, headlight=dict(active=bool(hl.active), ambient=_l(hl.ambient), diffuse=_l(hl.diffuse), specular=_l(hl.specular)),
                map=dict(znear=float(m.vis.map.znear), zfar=float(m.vis.map.zfar), shadowclip=float(m.vis.map.shadowclip), shadowscale=float(m.vis.map.shadowscale),
                         fogstart=float(m.vis.map.fogstart), fogend=float(m.vis.map.fogend)),
                quality=dict(shadowsize=int(m.vis.quality.shadowsize), offsamples=int(m.vis.quality.offsamples)),
                stat=dict(extent=float(m.stat.extent), center=_l(m.stat.center)), fog_rgba=_l(m.vis.rgba.fog), haze_rgba=_l(m.vis.rgba.haze),
                note="MuJoCo GL: light 0 = headlight (at the camera, directional along the view axis) if active, then model lights; fixed-function per-vertex Blinn-Phong")


def export_materials(m):
    out = []
    for i in range(m.nmat):
        out.append(dict(id=i, name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i) or f"mat{i}", rgba=_l(m.mat_rgba[i]), specular=float(m.mat_specular[i]),
                        shininess=float(m.mat_shininess[i]), reflectance=float(m.mat_reflectance[i]), emission=float(m.mat_emission[i]),
                        texid=int(MD._tex_id(m, i)), texrepeat=_l(m.mat_texrepeat[i]), texuniform=bool(m.mat_texuniform[i]),
                        metallic=float(m.mat_metallic[i]) if hasattr(m, "mat_metallic") else None, roughness=float(m.mat_roughness[i]) if hasattr(m, "mat_roughness") else None))
    return out


def save_texpack(path, out):
    tmp = f"{os.path.dirname(path)}/.tmp{os.getpid()}_{os.path.basename(path)}"
    np.savez_compressed(tmp, **out); os.replace(tmp, path)
