# mujoco_glfixed_fast.py - fast path for mujoco_glfixed.render_lit_msaa (same shading model, same image up to rounding) + MuJoCo planar REFLECTION (see reflect_* below, added later).
# Pure torch. Needs mujoco_glfixed.py (agent ALOHA no. 2) and mujoco_glfast.py (agent ALOHA no. 3); neither is edited.
# Reuse: vis_ms (multi-sample visibility in ONE pass, optional triangle subset, depth-only mode), shadow_maps (static casters cached per episode, moving casters per frame), render_lit_fast2 (drop-in for render_lit_msaa).
"""Where the time of mujoco_glfixed.render_lit_msaa went (MetaWorld, 70k triangles, 480x480, 3 shadow lights) and what is changed here:
  * 4 visibility renders (one per MSAA sample) through rast_torch5.render, which also shades clay / albedo / normals that are thrown away
      -> vis_ms: one bounding-box expansion at pixel resolution, the 4 sample positions tested on the same candidate list, only depth + triangle id.
  * one 4096x4096 shadow depth map per casting light and frame through rast_torch5.render (normals / albedo / clay for 16.7 M pixels thrown away)
      -> depth-only pass; casters whose pose never changes in the episode (static_ent) are rasterised ONCE per light and kept, the moving ones per frame, min-combined (identical map).
  * per-pixel float64 vertex lighting at 3 corners of every pixel's triangle
      -> mujoco_glfast's per-triangle-corner table (once per frame), float32 barycentrics.
The shadow test itself is mujoco_glfixed.shadow_vis_gl (unchanged, float64)."""
import math, time
import torch
import torch.nn.functional as Fn
import mujoco_glfixed as GLF, mujoco_glfast as GF
f64, f32 = torch.float64, torch.float32
INF = float("inf")


@torch.no_grad()
def vis_ms(RT5, V, vobj, F, poses, Twc, K, H, W, near, offs=((0.5, 0.5),), cull=0.0, dtype=f64, tri_sel=None, need_tid=True, chunk=30_000_000):
    """visibility at ns sample positions per pixel (offs in pixel units, (0.5,0.5) = centre) -> zbuf (ns,H*W) (inf = empty), tid (ns,H*W) (-1 = empty; None if need_tid=False).
    Same rules as rast_torch5.render (near clipping by RT5.clip_near, top-left-free 'w>=0' coverage, depth ties -> smallest triangle index). tri_sel: long indices of the triangles to draw."""
    fx, fy, cx, cy = K; dev = V.device; ns = len(offs); HW = H * W
    V, poses, Twc = V.to(dtype), poses.to(dtype), Twc.to(dtype)
    P = poses[vobj]; Vc = (torch.einsum("nij,nj->ni", P[:, :3, :3], V) + P[:, :3, 3] - Twc[:3, 3]) @ Twc[:3, :3]
    A, B, C, T = RT5.clip_near(Vc, F if tri_sel is None else F[tri_sel], near)
    if tri_sel is not None: T = tri_sel[T]
    ua, va = fx * A[:, 0] / A[:, 2] + cx, fy * A[:, 1] / A[:, 2] + cy
    ub, vb = fx * B[:, 0] / B[:, 2] + cx, fy * B[:, 1] / B[:, 2] + cy
    uc, vc = fx * C[:, 0] / C[:, 2] + cx, fy * C[:, 1] / C[:, 2] + cy
    area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
    sx0, sx1 = min(o[0] for o in offs), max(o[0] for o in offs); sy0, sy1 = min(o[1] for o in offs), max(o[1] for o in offs)
    xs = torch.clamp(torch.ceil(torch.minimum(ua, torch.minimum(ub, uc)) - sx1), min=0).long(); xe = torch.clamp(torch.floor(torch.maximum(ua, torch.maximum(ub, uc)) - sx0), max=W - 1).long()
    ys = torch.clamp(torch.ceil(torch.minimum(va, torch.minimum(vb, vc)) - sy1), min=0).long(); ye = torch.clamp(torch.floor(torch.maximum(va, torch.maximum(vb, vc)) - sy0), max=H - 1).long()
    bw, bh = xe - xs + 1, ye - ys + 1
    ok = (area != 0) & (bw > 0) & (bh > 0)
    if cull != 0.0: ok = ok & ~(area * cull > 0)
    idx = torch.nonzero(ok).flatten(); bw, bh, xs, ys = bw[idx], bh[idx], xs[idx], ys[idx]; cnt = bw * bh
    zbuf = torch.full((ns * HW,), INF, device=dev, dtype=dtype); keep = []
    if idx.numel():
        cs = torch.cumsum(cnt, 0); total = int(cs[-1])
        if total > chunk:
            b = torch.searchsorted(cs, torch.arange(chunk, total + chunk, chunk, device=dev)).clamp(max=idx.numel() - 1) + 1
            bounds = [0] + sorted(set(b.tolist()))
        else: bounds = [0, idx.numel()]
        iz = (1.0 / A[:, 2], 1.0 / B[:, 2], 1.0 / C[:, 2])
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            if i1 <= i0: continue
            c = cnt[i0:i1]; tri = torch.repeat_interleave(torch.arange(i1 - i0, device=dev), c); off = torch.cumsum(c, 0) - c
            loc = torch.arange(int(c.sum()), device=dev) - off[tri]; tri = tri + i0; w_ = bw[tri]
            x = xs[tri] + loc % w_; y = ys[tri] + loc // w_; g = idx[tri]; base = y * W + x
            xf, yf = x.to(dtype), y.to(dtype); inv = 1.0 / area[g]
            uag, ubg, ucg, vag, vbg, vcg = ua[g], ub[g], uc[g], va[g], vb[g], vc[g]; za, zb_, zc = iz[0][g], iz[1][g], iz[2][g]
            for s, (sx, sy) in enumerate(offs):
                px, py = xf + sx, yf + sy
                w0 = ((ubg - px) * (vcg - py) - (ucg - px) * (vbg - py)) * inv
                w1 = ((ucg - px) * (vag - py) - (uag - px) * (vcg - py)) * inv
                w2 = 1.0 - w0 - w1
                m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
                z = 1.0 / (w0[m] * za[m] + w1[m] * zb_[m] + w2[m] * zc[m]); pix = base[m] + s * HW
                zbuf.scatter_reduce_(0, pix, z, "amin", include_self=True)
                if need_tid: keep.append((pix, z, T[g[m]]))
    if not need_tid: return zbuf.view(ns, HW), None
    big = F.shape[0]; tid = torch.full((ns * HW,), big, device=dev, dtype=torch.long)
    for pix, z, t in keep:
        win = z == zbuf[pix]; tid.scatter_reduce_(0, pix[win], t[win], "amin", include_self=True)
    tid = torch.where(tid < big, tid, torch.full_like(tid, -1))
    return zbuf.view(ns, HW), tid.view(ns, HW)


def light_cam(li, env, S):
    """the shadow camera of mujoco_glfixed.shadow_vis_gl: -> (Twc 4x4 f64, f, near)."""
    ext = env["extent"]
    if li["directional"]:
        half = env["shadowclip"] * ext; Dd = 50.0 * ext; eye = li["pos"] - li["dir"] * Dd; f = (S / 2.0 - 1.0) * Dd / half; near = 1e-3
    else:
        fov = min(2.0 * li["cutoff"] * env["shadowscale"], 160.0); eye = li["pos"]; f = (S / 2.0 - 1.0) / math.tan(math.radians(fov) / 2); near = env.get("znear", 0.01) * ext
    return GLF._look(eye, li["dir"]), f, near


@torch.no_grad()
def shadow_maps(RT5, pk, poses, L, env, S, state, caster_cull=-1.0, static_ent=None):
    """-> cache dict {light name: (T, depth (S*S,) f64, 0 = empty)} for GLF.shadow_vis_gl(cache=...). Only casting lights. Re-rendered only when a pose changed;
    static_ent (nent,) bool = entities that never move in this episode: their depth map is rendered once per light (state['sm_static']) and min-combined with the moving casters."""
    if state.get("poses") is not None and torch.equal(state["poses"], poses) and "smap" in state: return state["smap"]
    sm = {}
    for li in L:
        if not li["castshadow"]: continue
        T, f, near = light_cam(li, env, S); Kl = (f, f, S / 2.0, S / 2.0); a = (RT5, pk["V"], pk["vobj"], pk["F"])
        if static_ent is not None:
            st = state.setdefault("sm_static", {})
            if "dyn_sel" not in state:
                se = static_ent[pk["tobj"]]; state["sta_sel"] = se.nonzero()[:, 0]; state["dyn_sel"] = (~se).nonzero()[:, 0]
            if li["name"] not in st: st[li["name"]] = vis_ms(*a, poses, T, Kl, S, S, near, cull=caster_cull, tri_sel=state["sta_sel"], need_tid=False)[0].reshape(-1)
            z = st[li["name"]]
            if state["dyn_sel"].numel(): z = torch.minimum(z, vis_ms(*a, poses, T, Kl, S, S, near, cull=caster_cull, tri_sel=state["dyn_sel"], need_tid=False)[0].reshape(-1))
        else:
            z = vis_ms(*a, poses, T, Kl, S, S, near, cull=caster_cull, need_tid=False)[0].reshape(-1)
        sm[li["name"]] = (T, torch.where(torch.isinf(z), torch.zeros_like(z), z))
    state["smap"] = sm; state["poses"] = poses.clone()
    return sm


def static_entities(poses_all):
    """poses_all (N,nent,4,4) of one episode -> (nent,) bool: pose identical in every frame."""
    return (poses_all == poses_all[:1]).flatten(2).all(2).all(0)


@torch.no_grad()
def render_lit_fast2(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, S=None, dt=f32, vdt=f64, state=None, shadow=True, quads=None, quant=True, bg=0.0,
                     caster_cull=-1.0, static_ent=None, timing=None, extra=None):
    """drop-in for mujoco_glfixed.render_lit_msaa / mujoco_glfast.render_lit_fast. state: dict kept across the frames of ONE episode and camera-independent tables (pass the same dict for all
    cameras of an episode: shadow maps are shared). static_ent: see shadow_maps. vdt: dtype of the visibility pass. timing: dict that receives accumulated seconds per part (adds cuda syncs).
    extra: optional callable(samples dict) -> None, called before the MSAA resolve (used by the reflection pass)."""
    state = state if state is not None else {}
    dev = pk["V"].device; fx, fy, cx, cy = K; N = H * W; ns = len(pattern); T = pk["F"].shape[0]
    poses = poses.to(f64); Twc = Twc.to(f64); S = int(S or gp["quality"].get("shadowsize", 4096))

    def tick(name, t0):
        if timing is None: return 0.0
        torch.cuda.synchronize(); t1 = time.perf_counter(); timing[name] = timing.get(name, 0.0) + t1 - t0; return t1
    t0 = tick("_", 0.0) if timing is not None else 0.0
    if "isb" not in state:                                                           # static per-triangle tables
        state["isb"] = gp["tri_box"][:T] >= 0 if gp["box_c"].shape[0] else torch.zeros(T, dtype=torch.bool, device=dev)
        state["P3"] = pk["V"].to(f64)[pk["F"]]; state["N3"] = (tp["n_gl"] if "n_gl" in tp else tp["n"]).to(f32)
        mat = tp["mat"]; state["rg"] = tp["rgba"][:, :3]; state["sm"] = mat[:, 0:1]; state["sh"] = mat[:, 1] * 128.0; state["em"] = mat[:, 3:4]
    if state.get("xyHW") != (H, W):
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); state["xy"] = (xx.reshape(-1).to(f64), yy.reshape(-1).to(f64)); state["xyHW"] = (H, W)
    ex = lambda x: x[:, None].expand(-1, 3, *x.shape[1:]).reshape(-1, *x.shape[1:])
    # ---- vertex colours of every triangle corner (3T points), once per frame and camera
    P3 = state["P3"]; Pt = poses[pk["tobj"]]; Rt = Pt[:, :3, :3]; tt = Pt[:, :3, 3]
    Xe = (torch.einsum("nij,nkj->nki", Rt, P3) + tt[:, None]).reshape(-1, 3)
    ne = Fn.normalize(torch.einsum("nij,nkj->nki", Rt.to(f32), state["N3"]), dim=2).reshape(-1, 3)
    campos = Twc[:3, 3]; camfwd = Twc[:3, 2]
    tab = GF._corner_passes(L, env, Xe, ne, ex(state["rg"]), ex(state["sm"]), ex(state["sh"]), ex(state["em"]), campos, camfwd, shadow)
    tab = [(li, C.view(T, 3, 3), D.view(T, 3, 3), Sp.view(T, 3, 3)) for li, C, D, Sp in tab]
    t0 = tick("vertex", t0)
    # ---- visibility of the ns samples in one pass
    zb, ti = vis_ms(RT5, pk["V"], pk["vobj"], pk["F"], poses, Twc, K, H, W, pk["near"], offs=pattern, cull=cull, dtype=vdt)
    hit_ = ti >= 0; o_ = pk["tobj"][ti.clamp(min=0)]
    t0 = tick("visibility", t0)
    zbuf, tid, o, hit = zb.reshape(-1), ti.reshape(-1), o_.reshape(-1), hit_.reshape(-1)
    if tp["any_tex"]:                                                                # ONE texture call for the ns samples: a (ns*H, W) image whose principal point is a per-pixel tensor
        sid = torch.nonzero((tp["mode"][tid.clamp(min=0)] * hit) > 0).flatten() // N
        sxs = torch.tensor([p[0] for p in pattern], dtype=f64, device=dev)[sid]; sys_ = torch.tensor([p[1] for p in pattern], dtype=f64, device=dev)[sid]
        Kk = (fx, fy, cx - sxs + 0.5, cy - sys_ + 0.5 + (sid * H).to(f64))
    else: Kk = K
    a = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], (zbuf, tid, o, hit), poses, Twc, Kk, ns * H, W)[0].reshape(-1, 3); t0 = tick("texture", t0)
    px = torch.cat([state["xy"][0] + sx - cx for sx, sy in pattern]); py = torch.cat([state["xy"][1] + sy - cy for sx, sy in pattern])
    tc = tid.clamp(min=0); z = torch.where(hit, zbuf, torch.ones_like(zbuf)).to(f64)
    X = torch.stack([px / fx * z, py / fy * z, z], 1) @ Twc[:3, :3].T + Twc[:3, 3]                                    # world point, f64 (kept exact for the shadow test)
    Po = poses[o.clamp(min=0)]; Xo = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])
    Pp = P3[tc].to(dt); Xd = Xo.to(dt)
    e0 = Pp[:, 1] - Pp[:, 0]; e1 = Pp[:, 2] - Pp[:, 0]; e2 = Xd - Pp[:, 0]
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01; good = den > (1e-300 if dt == f64 else 1e-30); dn = torch.where(good, den, torch.ones_like(den)); third = torch.full_like(den, 1 / 3)
    w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dn).clamp(0, 1), third); w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dn).clamp(0, 1), third)
    Wc = torch.stack([(1 - w1 - w2).clamp(0, 1), w1, w2], 1); Wc = (Wc / Wc.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    # ---- box pixels: MuJoCo's quad grid vertices, evaluated per pixel
    bi = state["isb"][tc].nonzero()[:, 0]; boxp = None
    if bi.numel():
        tb = tc[bi]; _, Pb, nb, wb = GLF.box_gl_corners(gp, tb, Xo[bi], quads); Pob = Po[bi]; Rb = Pob[:, :3, :3]
        Xb = (torch.einsum("nij,nkj->nki", Rb, Pb) + Pob[:, None, :3, 3]).reshape(-1, 3)
        nbw = Fn.normalize(torch.einsum("nij,nj->ni", Rb.to(f32), nb.to(f32)), dim=1)[:, None].expand(-1, 3, -1).reshape(-1, 3)
        boxp = GF._corner_passes(L, env, Xb, nbw, ex(state["rg"][tb]), ex(state["sm"][tb]), ex(state["sh"][tb]), ex(state["em"][tb]), campos, camfwd, shadow)
        wb = (wb / wb.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    rgba = state["rg"][tc]; texel = torch.where((tp["mode"][tc] > 0)[:, None], a / rgba.clamp(min=1e-4), torch.ones_like(a))
    q = (lambda c: torch.round(c * 255.0) / 255.0) if quant else (lambda c: c)

    def interp(k, j):                                                                # pass k, component j (1 = clamped colour, 2 = diffuse, 3 = specular)
        c = (tab[k][j][tc] * Wc[:, :, None]).sum(1)
        if boxp is not None: c[bi] = (boxp[k][j].view(-1, 3, 3) * wb[:, :, None]).sum(1)
        return c
    lit = q((interp(0, 1) * texel).clamp(0, 1)); dif = interp(0, 2) * texel; spc = interp(0, 3) * texel; vis_all = []; names = []
    t0 = tick("shade", t0)
    if len(tab) > 1:
        smap = shadow_maps(RT5, pk, poses, L, env, S, state, caster_cull, static_ent); t0 = tick("shadow_map", t0)
    for k in range(1, len(tab)):
        li = tab[k][0]
        v = GLF.shadow_vis_gl(RT5, pk, poses, li, env, X, S, caster_cull, smap) * hit; vis_all.append(v.view(ns, H, W).mean(0)); names.append(li["name"])
        lit = (lit + q((interp(k, 1) * texel).clamp(0, 1)) * v[:, None]).clamp(0, 1)
        dif = dif + interp(k, 2) * texel * v[:, None]; spc = spc + interp(k, 3) * texel * v[:, None]
    hm = hit[:, None]; bgc = torch.as_tensor(bg, dtype=f32, device=dev).expand(3)[None]
    lit = torch.where(hm, lit, bgc.expand(ns * N, 3))
    if extra is not None:
        lit = extra(dict(lit=lit, X=X, tid=tid, hit=hit, o=o, px=px, py=py, ns=ns, tab=tab, state=state, bg=bgc))
    rs = lambda x: x.view(ns, H, W, 3).mean(0)
    out = dict(lit=rs(lit), diffuse=rs(dif.clamp(0, 1) * hm), specular=rs(spc.clamp(0, 1) * hm),
               vis=torch.stack(vis_all) if vis_all else torch.zeros((0, H, W), device=dev), shadow_lights=names)
    tick("shadow_test+resolve", t0)
    return out
