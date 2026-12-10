# mujoco_glfixed.py - MuJoCo's fixed-function GL shading in torch: PER-VERTEX (Gouraud) Blinn-Phong at MuJoCo's own GL vertices, per-pass clamping, MuJoCo-style shadow test, MSAA by supersampling.
# Export part = numpy + mujoco (CPU); render part = pure torch. Scene format = texpack of core/mujoco_export.py + glprims (below).
# Reuse: export_glprims(m, pack) / save_glprims / load_glprims; gl_mesh_normals(tp, pk, gp) (call once after loading); shade_gl(...) (drop-in for mujoco_lit_torch_amv.shade); render_lit_msaa(...) (4-sample MSAA pattern, the default path); render_lit_ss(...) (visibility + albedo + lighting at ss x resolution, box-filtered).
"""What MuJoCo does (render_gl3.c / render_context.c 3.2.2, checked against official ALOHA frames of mujoco 2.3.7):
  * lighting is evaluated at the VERTICES and the colour is interpolated (GL_SMOOTH), per pass, each vertex colour clamped to 0..1:
      pass 0 : emission*rgba + sum over non-shadow lights  att*spot*( amb*rgba + max(n.l,0)*dif*rgba + [n.l>0]*max(n.h,0)^(128*shininess)*spec_l*spec_m )
      pass i : the same sum for ONE shadow-casting light, added (GL_ONE, GL_ONE) only where the shadow test passes; the 8-bit framebuffer saturates after every pass.
    "Shadow darkening" is therefore not a factor: a shadowed pixel simply misses that one light's pass (its ambient + diffuse + specular); all other lights stay.
  * headlight = light 0, directional along the camera axis, never casts shadows. LOCAL_VIEWER on, one-sided lighting, texture GL_MODULATE on the final vertex colour (specular included).
  * boxes are drawn as GL_QUADS on a numquads x numquads grid per face; the NVIDIA driver splits a quad (v0,v1,v2,v3) into (v0,v1,v3) + (v1,v2,v3)
    (provoking-vertex convention; the same diagonal is seen on the 8-vertex ALOHA table mesh, a true box was not available to confirm it). Meshes: their own vertices; normal per corner =
    vertex normal, EXCEPT meshes without texture coordinates: face normal wherever vertex_normal . face_normal < 0.8 (gl_mesh_normals; this rule was the cause of the "dark fingers").
    Spheres / cylinders / capsules: MuJoCo uses numslices x numstacks; here the vertices of the pack tessellation are used (close, not identical).
  * shadow map: depth only, FRONT faces culled (back faces cast), no bias, GL_NEAREST lookup, compare "fragment not farther than stored"; outside the map = lit.
    Directional light: orthographic +-shadowclip*extent around the light position along its direction; spot: perspective fov = min(2*cutoff*shadowscale, 160).
  * anti-aliasing: offscreen MSAA with vis.quality.offsamples samples (4 by default) -> emulated by ss x ss supersampling + box filter.
Not emulated: reflection pass (reflectance > 0), transparency blending order, fog / haze, skybox (bg colour argument only), lights attached to moving bodies (static pose from the export)."""
import json, math, os
import numpy as np, torch
import torch.nn.functional as Fn
f64, f32 = torch.float64, torch.float32


# ------------------------------------------------------------------ export side (numpy + mujoco)
def export_glprims(m, pack):
    """per-triangle tables for the primitives whose GL tessellation differs from the pack's: boxes (geoms and sites). pack = dict / npz with tri_geom (geom id, or -1-site id)."""
    import mujoco
    tg = np.asarray(pack["tri_geom"]); T = len(tg); tri_box = -np.ones(T, np.int32); C, R, Hh = [], [], []
    tri_mesh = np.zeros(T, np.uint8); gm = tg >= 0; tri_mesh[gm] = (m.geom_type[tg[gm]] == int(mujoco.mjtGeom.mjGEOM_MESH))
    tri_meshuv = np.zeros(T, np.uint8); mm = tri_mesh > 0; tri_meshuv[mm] = m.mesh_texcoordadr[m.geom_dataid[tg[mm]]] >= 0       # mesh has texture coordinates -> always vertex normals

    def q2m(q):
        M = np.zeros(9); mujoco.mju_quat2Mat(M, np.asarray(q, np.float64)); return M.reshape(3, 3)
    for code in np.unique(tg):
        if code >= 0:
            if int(m.geom_type[code]) != int(mujoco.mjtGeom.mjGEOM_BOX): continue
            c, q, s = m.geom_pos[code], m.geom_quat[code], m.geom_size[code]
        else:
            s_ = -1 - int(code)
            if int(m.site_type[s_]) != int(mujoco.mjtGeom.mjGEOM_BOX): continue
            c, q, s = m.site_pos[s_], m.site_quat[s_], m.site_size[s_]
        tri_box[tg == code] = len(C); C.append(np.array(c, np.float64)); R.append(q2m(q)); Hh.append(np.array(s, np.float64))
    z3 = np.zeros((0, 3))
    return dict(tri_box=tri_box, tri_mesh=tri_mesh, tri_meshuv=tri_meshuv, box_c=np.array(C) if C else z3, box_R=np.array(R) if R else np.zeros((0, 3, 3)), box_h=np.array(Hh) if Hh else z3,
                quality=np.array(json.dumps(dict(numquads=int(m.vis.quality.numquads), numslices=int(m.vis.quality.numslices), numstacks=int(m.vis.quality.numstacks),
                                                 offsamples=int(m.vis.quality.offsamples), shadowsize=int(m.vis.quality.shadowsize), mujoco=mujoco.__version__))))


def save_glprims(path, gp):
    tmp = path + f".tmp{os.getpid()}.npz"; np.savez_compressed(tmp, **gp); os.replace(tmp, path)


def load_glprims(path, dev="cuda", ntri=None):
    """-> dict of tensors; if the file does not exist: no boxes (all primitives lit at the pack vertices), default quality."""
    if path and os.path.exists(path):
        z = np.load(path); q = json.loads(str(z["quality"]))
        gp = dict(tri_box=torch.tensor(z["tri_box"], dtype=torch.long, device=dev), tri_mesh=torch.tensor(z["tri_mesh"], dtype=torch.bool, device=dev) if "tri_mesh" in z.files else None,
                  tri_meshuv=torch.tensor(z["tri_meshuv"], dtype=torch.bool, device=dev) if "tri_meshuv" in z.files else None, box_c=torch.tensor(z["box_c"], dtype=f64, device=dev),
                  box_R=torch.tensor(z["box_R"], dtype=f64, device=dev), box_h=torch.tensor(z["box_h"], dtype=f64, device=dev), quality=q)
    else:
        gp = dict(tri_box=torch.full((ntri,), -1, dtype=torch.long, device=dev), tri_mesh=None, box_c=torch.zeros((0, 3), dtype=f64, device=dev), box_R=torch.zeros((0, 3, 3), dtype=f64, device=dev),
                  box_h=torch.zeros((0, 3), dtype=f64, device=dev), quality=dict(numquads=4, numslices=28, numstacks=16, offsamples=4, shadowsize=4096, mujoco="?"))
    return gp


# ------------------------------------------------------------------ render side (torch)
def gl_mesh_normals(tp, pk, gp, thresh=0.8):
    """MuJoCo's mesh display-list rule (render_context.c, mesh list): a mesh WITHOUT texture coordinates gets, per corner, the FACE normal when vertex_normal . face_normal < 0.8,
    else the vertex normal; a mesh WITH texture coordinates always gets the vertex normal. -> (T,3,3) f32 corner normals (entity frame); also stored as tp['n_gl'], which shade_gl uses.
    Triangles of primitives keep their analytic normals (gp['tri_mesh'] says which triangles are meshes; without it every triangle that has no mesh UVs is treated as a mesh)."""
    P = pk["V"][pk["F"]].to(f64); fn = torch.linalg.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); fn = (fn / fn.norm(dim=1, keepdim=True).clamp(min=1e-300)).to(f32)
    n = tp["n"].to(f32); ismesh = gp["tri_mesh"] if gp.get("tri_mesh") is not None else torch.ones(n.shape[0], dtype=torch.bool, device=n.device)
    hasuv = gp["tri_meshuv"] if gp.get("tri_meshuv") is not None else tp["mode"] == 1
    use_face = ((n * fn[:, None]).sum(-1) < thresh) & (ismesh & ~hasuv)[:, None]
    tp["n_gl"] = torch.where(use_face[..., None], fn[:, None].expand(-1, 3, -1), n)
    return tp["n_gl"]


_UA = (1, 0, 0); _VA = (2, 2, 1)                       # face axis 0 (x): (u,v) = (y,z); axis 1 (y): (x,z); axis 2 (z): (x,y)


def box_gl_corners(gp, tc, Xo, quads=None):
    """for pixels on boxes: the 3 GL vertices (entity-local, (N,3,3)), the face normal (N,3) and the weights (N,3) of the GL triangle that covers the pixel. Returns (is_box, P, n, w)."""
    b = gp["tri_box"][tc]; isb = b >= 0
    if gp["box_c"].shape[0] == 0 or not bool(isb.any()): return isb, None, None, None
    bb = b.clamp(min=0); R = gp["box_R"][bb]; h = gp["box_h"][bb]; c = gp["box_c"][bb]
    p = torch.einsum("nji,nj->ni", R, Xo - c) / h                                   # unit-box coordinates
    ax = p.abs().argmax(1); s = torch.sign(torch.gather(p, 1, ax[:, None])[:, 0]); s = torch.where(s == 0, torch.ones_like(s), s)
    ua = torch.tensor(_UA, device=p.device)[ax]; va = torch.tensor(_VA, device=p.device)[ax]
    G = int(quads or gp["quality"]["numquads"]); d = 2.0 / G
    gu = ((torch.gather(p, 1, ua[:, None])[:, 0] + 1) / d).clamp(0, G); gv = ((torch.gather(p, 1, va[:, None])[:, 0] + 1) / d).clamp(0, G)
    iu = torch.floor(gu).clamp(max=G - 1); iv = torch.floor(gv).clamp(max=G - 1); a = gu - iu; bq = gv - iv
    pat1 = ((ax == 2) & (s < 0)) | ((ax == 0) & (s < 0)) | ((ax == 1) & (s > 0))     # "bottom" vertex order: v0=(0,1) v1=(1,1) v2=(1,0) v3=(0,0); else v0=(0,0) v1=(1,0) v2=(1,1) v3=(0,1)
    one = torch.ones_like(a); zero = torch.zeros_like(a)
    t0 = a + bq <= 1; t1 = bq >= a
    # corner cell coordinates (ca, cb) x 3 and weights, pattern 0: tri (v0,v1,v3) if a+b<=1 else (v2,v1,v3); pattern 1: tri (v0,v1,v3) if b>=a else (v2,v1,v3)
    ca0 = torch.where(pat1, torch.where(t1, zero, one), torch.where(t0, zero, one)); cb0 = torch.where(pat1, torch.where(t1, one, zero), torch.where(t0, zero, one))
    ca1 = one; cb1 = torch.where(pat1, one, zero)
    ca2 = zero; cb2 = torch.where(pat1, zero, one)
    w0 = torch.where(pat1, torch.where(t1, bq - a, a - bq), torch.where(t0, 1 - a - bq, a + bq - 1))
    w1 = torch.where(pat1, torch.where(t1, a, bq), torch.where(t0, a, 1 - bq))
    w2 = torch.where(pat1, torch.where(t1, 1 - bq, 1 - a), torch.where(t0, bq, 1 - a))
    P = []
    for ca, cb in ((ca0, cb0), (ca1, cb1), (ca2, cb2)):
        q = torch.zeros_like(p); q.scatter_(1, ax[:, None], s[:, None]); q.scatter_(1, ua[:, None], ((iu + ca) * d - 1)[:, None]); q.scatter_(1, va[:, None], ((iv + cb) * d - 1)[:, None])
        P.append(c + torch.einsum("nij,nj->ni", R, q * h))
    n = torch.gather(R, 2, ax[:, None, None].expand(-1, 3, 1))[:, :, 0] * s[:, None]
    return isb, torch.stack(P, 1), n, torch.stack([w0, w1, w2], 1).clamp(0, 1)


def shadow_vis_gl(RT5, pk, poses, li, env, X, S=4096, caster_cull=-1.0, cache=None):
    """MuJoCo-style shadow test for light li at world points X (N,3) f64 -> (N,) f32 0/1. Depth map of BACK faces only (GL cull FRONT), nearest lookup, no bias.
    caster_cull: sign for rast_torch5.render(cull=) that removes the faces turned TOWARDS the light (-1.0 with the bench_pairs packs; checked by test_cull())."""
    ext = env["extent"]
    if li["directional"]:
        half = env["shadowclip"] * ext; Dd = 50.0 * ext; eye = li["pos"] - li["dir"] * Dd; f = (S / 2.0 - 1.0) * Dd / half; near = 1e-3
    else:
        fov = min(2.0 * li["cutoff"] * env["shadowscale"], 160.0); eye = li["pos"]; f = (S / 2.0 - 1.0) / math.tan(math.radians(fov) / 2); near = env.get("znear", 0.01) * ext
    if cache is not None and li["name"] in cache: T, dm = cache[li["name"]]                 # one depth map per light and frame, shared by all sub-samples
    else:
        T = _look(eye, li["dir"])
        dm = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, T, (f, f, S / 2.0, S / 2.0), S, S, near, tri_albedo=pk["ta"], cull=caster_cull)[0].reshape(-1)
        if cache is not None: cache[li["name"]] = (T, dm)
    Xl = (X - eye) @ T[:3, :3]; z = Xl[:, 2]; zc = z.clamp(min=1e-9)
    xi = torch.floor(f * Xl[:, 0] / zc + S / 2.0).long(); yi = torch.floor(f * Xl[:, 1] / zc + S / 2.0).long()
    inb = (xi >= 1) & (xi < S - 1) & (yi >= 1) & (yi < S - 1) & (z > near)
    d = dm[(yi.clamp(0, S - 1) * S + xi.clamp(0, S - 1))].to(z.dtype)
    return (~inb | (d == 0) | (z <= d * (1 + 1e-7) + 1e-7 * ext)).to(f32)


def _look(eye, fwd):
    z = fwd / fwd.norm(); up = torch.tensor([0.0, 0.0, 1.0], dtype=f64, device=eye.device)
    if abs(float(z[2])) > 0.99: up = torch.tensor([1.0, 0.0, 0.0], dtype=f64, device=eye.device)
    x = torch.linalg.cross(up, z); x = x / x.norm(); y = torch.linalg.cross(z, x)
    T = torch.eye(4, dtype=f64, device=eye.device); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def light_terms(li, Xw, n, campos, camfwd, shin):
    """one light at M points (world position Xw f64, unit normal n f32) -> (D (M,3), S (M,3)): D multiplies rgba (ambient + diffuse), S multiplies the material specular."""
    M = Xw.shape[0]
    if li["head"]: Lv = (-camfwd).to(f32)[None].expand(M, 3); att = 1.0
    elif li["directional"]: Lv = (-li["dir"]).to(f32)[None].expand(M, 3); att = 1.0
    else:
        d = li["pos"] - Xw; dist = d.norm(dim=1); Lv = (d / dist[:, None]).to(f32); dist = dist.to(f32)
        att = 1.0 / (li["att"][0] + li["att"][1] * dist + li["att"][2] * dist * dist)
        if li["cutoff"] < 180.0:
            ca = -(Lv * li["dir"].to(f32)).sum(1)
            att = att * torch.where(ca >= math.cos(math.radians(li["cutoff"])), ca.clamp(min=0) ** li["exponent"], torch.zeros_like(ca))
        att = att[:, None]
    view = Fn.normalize((campos - Xw).to(f32), dim=1)
    ndl = (n * Lv).sum(1).clamp(min=0); ndh = (n * Fn.normalize(Lv + view, dim=1)).sum(1).clamp(min=0)
    sp = torch.where(ndl > 0, ndh ** shin, torch.zeros_like(ndh))
    return att * (li["amb"][None] + ndl[:, None] * li["dif"][None]), att * sp[:, None] * li["spec"][None]


@torch.no_grad()
def shade_gl(RT5, tp, gp, L, env, pk, zt, poses, Twc, K, H, W, alb_tex, shadow=True, S=None, pervertex=True, quads=None, quant=True, bg=0.0, caster_cull=-1.0, shadow_cache=None):
    """Gouraud version of mujoco_lit_torch_amv.shade (same arguments + gp = load_glprims(...)). -> dict lit / diffuse / specular (H,W,3) f32 0..1, vis (nshadow,H,W), shadow_lights.
    pervertex=False evaluates the same model at the pixel (for A/B tests). quant: round every pass to 8 bit as the framebuffer does. bg: background grey / rgb where nothing is hit."""
    zbuf, tid, o, hit = zt; fx, fy, cx, cy = K; dev = zbuf.device; tc = tid.clamp(min=0); N = H * W
    poses = poses.to(f64); Twc = Twc.to(f64); S = int(S or gp["quality"].get("shadowsize", 4096))
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    z = torch.where(hit, zbuf, torch.ones_like(zbuf)).to(f64)
    Pc = torch.stack([(xx.reshape(-1) + 0.5 - cx) / fx * z, (yy.reshape(-1) + 0.5 - cy) / fy * z, z], 1)
    X = Pc @ Twc[:3, :3].T + Twc[:3, 3]
    Po = poses[o.clamp(min=0)]; Ro = Po[:, :3, :3]; to = Po[:, :3, 3]
    Xo = torch.einsum("nji,nj->ni", Ro, X - to)
    Ft = pk["F"][tc]; V = pk["V"].to(f64); P3 = V[Ft]                                # (N,3,3) entity-local corners
    e0 = P3[:, 1] - P3[:, 0]; e1 = P3[:, 2] - P3[:, 0]; e2 = Xo - P3[:, 0]
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01; good = den > 1e-300; dn = torch.where(good, den, torch.ones_like(den)); third = torch.full_like(den, 1 / 3)
    w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dn).clamp(0, 1), third); w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dn).clamp(0, 1), third)
    Wc = torch.stack([(1 - w1 - w2).clamp(0, 1), w1, w2], 1); N3 = (tp["n_gl"] if "n_gl" in tp else tp["n"])[tc].to(f32)
    isb, Pb, nb, wb = box_gl_corners(gp, tc, Xo, quads)
    if Pb is not None:
        m = isb[:, None]; P3 = torch.where(m[:, :, None], Pb, P3); Wc = torch.where(m, wb, Wc); N3 = torch.where(m[:, :, None], nb.to(f32)[:, None].expand(-1, 3, -1), N3)
    Wc = (Wc / Wc.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    rgba = tp["rgba"][tc, :3]; mat = tp["mat"][tc]; spec_m = mat[:, 0:1]; shin = mat[:, 1] * 128.0; emis = mat[:, 3:4]
    a = alb_tex.reshape(-1, 3); texel = torch.where((tp["mode"][tc] > 0)[:, None], a / rgba.clamp(min=1e-4), torch.ones_like(a))
    campos = Twc[:3, 3]; camfwd = Twc[:3, 2]
    if pervertex:                                                                    # M = 3N evaluation points = the GL vertices of the triangle under each pixel
        Xe = (torch.einsum("nij,nkj->nki", Ro, P3) + to[:, None]).reshape(-1, 3)
        ne = Fn.normalize(torch.einsum("nij,nkj->nki", Ro.to(f32), N3), dim=2).reshape(-1, 3)
        rg = rgba[:, None].expand(-1, 3, -1).reshape(-1, 3); sm = spec_m[:, None].expand(-1, 3, -1).reshape(-1, 1); sh = shin[:, None].expand(-1, 3).reshape(-1); em = emis[:, None].expand(-1, 3, -1).reshape(-1, 1)
        interp = lambda c: (c.view(N, 3, 3) * Wc[:, :, None]).sum(1)
    else:
        Xe = X; ne = Fn.normalize(torch.einsum("nij,nj->ni", Ro.to(f32), (N3 * Wc[:, :, None]).sum(1)), dim=1); rg, sm, sh, em = rgba, spec_m, shin, emis
        interp = lambda c: c
    q = (lambda c: torch.round(c * 255.0) / 255.0) if quant else (lambda c: c)
    Dn = em.expand(-1, 3) + env["nolight_ambient"]; Sn = torch.zeros_like(Dn); passes = []
    for li in L:
        Dl, Sl = light_terms(li, Xe, ne, campos, camfwd, sh)
        if li["castshadow"] and shadow: passes.append((li, Dl, Sl))
        else: Dn = Dn + Dl; Sn = Sn + Sl
    lit = q((interp((rg * Dn + sm * Sn).clamp(0, 1)) * texel).clamp(0, 1)); dif = interp(rg * Dn) * texel; spc = interp(sm * Sn) * texel; vis_all = []; names = []
    for li, Dl, Sl in passes:
        v = shadow_vis_gl(RT5, pk, poses, li, env, X, S, caster_cull, shadow_cache) * hit; vis_all.append(v.view(H, W)); names.append(li["name"])
        lit = (lit + q((interp((rg * Dl + sm * Sl).clamp(0, 1)) * texel).clamp(0, 1)) * v[:, None]).clamp(0, 1)
        dif = dif + interp(rg * Dl) * texel * v[:, None]; spc = spc + interp(sm * Sl) * texel * v[:, None]
    hm = hit[:, None]; bgc = torch.as_tensor(bg, dtype=f32, device=dev).expand(3)[None]
    return dict(lit=torch.where(hm, lit, bgc.expand(N, 3)).view(H, W, 3), diffuse=(dif.clamp(0, 1) * hm).view(H, W, 3), specular=(spc.clamp(0, 1) * hm).view(H, W, 3),
                vis=torch.stack(vis_all) if vis_all else torch.zeros((0, H, W), device=dev), shadow_lights=names)


@torch.no_grad()
def render_lit_ss(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, ss=2, cull=0.0, **kw):
    """lit image with ss x ss supersampling (emulates MuJoCo's offscreen MSAA): visibility + textured albedo + shade_gl at (ss*H, ss*W), box filter down. -> dict like shade_gl at (H,W)."""
    if ss == 1: Ks, Hs, Ws = K, H, W
    else: Ks = (K[0] * ss, K[1] * ss, K[2] * ss, K[3] * ss); Hs, Ws = H * ss, W * ss
    zt = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, Twc, Ks, Hs, Ws, pk["near"], tri_albedo=pk["ta"], cull=cull)[5]
    alb, _ = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], zt, poses, Twc, Ks, Hs, Ws)
    sh = shade_gl(RT5, tp, gp, L, env, pk, zt, poses, Twc, Ks, Hs, Ws, alb, **kw)
    if ss > 1:
        dn = lambda x: Fn.avg_pool2d(x.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
        sh = dict(lit=dn(sh["lit"]), diffuse=dn(sh["diffuse"]), specular=dn(sh["specular"]), vis=Fn.avg_pool2d(sh["vis"][None], ss)[0] if sh["vis"].shape[0] else sh["vis"][:, :H, :W], shadow_lights=sh["shadow_lights"])
    return sh


MSAA4 = ((0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875))      # standard 4x pattern (pixel units, origin = pixel corner); 4 of the 16 points of a regular 4x4 grid
MSAA4_FLIPY = tuple((x, 1.0 - y) for x, y in MSAA4)


@torch.no_grad()
def render_lit_msaa(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=MSAA4, cull=0.0, **kw):
    """lit image with the 4-sample MSAA pattern of the GL driver: one visibility pass + shading per sample position (principal point shifted by the sample offset), mean of the samples.
    Differs from true MSAA only in that the colour is evaluated at the sample position instead of once per pixel and primitive. One shadow depth map per light is shared by the samples.
    -> dict like shade_gl (lit / diffuse / specular / vis averaged over the samples) + 'zt' of the LAST sample is not returned: use a separate centre-sample render for the G-buffer."""
    acc = None; cache = {}
    for sx, sy in pattern:
        Kk = (K[0], K[1], K[2] - sx + 0.5, K[3] - sy + 0.5)
        zt = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, Twc, Kk, H, W, pk["near"], tri_albedo=pk["ta"], cull=cull)[5]
        alb, _ = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], zt, poses, Twc, Kk, H, W)
        sh = shade_gl(RT5, tp, gp, L, env, pk, zt, poses, Twc, Kk, H, W, alb, shadow_cache=cache, **kw)
        if acc is None: acc = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sh.items()}
        else:
            for k in ("lit", "diffuse", "specular", "vis"): acc[k] += sh[k]
    for k in ("lit", "diffuse", "specular", "vis"): acc[k] /= len(pattern)
    return acc
