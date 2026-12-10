# mujoco_glfast_lb2.py - faster LIBERO-family S1-S3 frame: same model as mujoco_glfast_lb.render_lit_fast_lb, but world-space vertices are transformed ONCE per frame (static entities once per episode)
# and shared by the G-buffer raster, the 4-sample visibility, both texture lookups, the transparent pass and the mirror pass. Pure torch.
# Reuse: Ep(pk, tp, gp, static_ent) per episode; frame_lb2(ep, ...) -> (lit dict as render_lit_fast_lb, zt of the 1-sample G-buffer = rast_torch5.render(...)[5]); tex2(tp, Vc, F, zt, K, H, W) = TT.tex_albedo.
"""What changed vs mujoco_glfast_lb / mujoco_glfixed_fast.render_lit_fast2 (profiled on an idle GPU, libero_pro kitchen, 369k triangles: ~28 % of GPU time was batched 3x3 bmm from einsum over
every vertex / triangle corner, ~30 % big gathers of per-vertex 4x4 poses; the transforms were repeated in rast_torch5.render, vis_ms, tex_albedo (x2), the mirror pass and the corner table):
  * Ep.world(i, poses): world vertices; static-entity rows computed once per episode with the SAME einsum as before, moving rows per frame.
  * vis2: vis_ms on given camera-space vertices; optional extra 1-sample pass at the pixel centre with rast_torch5.render's own arithmetic (z = 1/(w0/za+..)), giving the G-buffer zt in the same
    candidate loop; one nonzero per sample instead of 6 boolean compactions (same values).
  * corner (vertex-lighting) table only for the triangles actually hit by a sample, corner positions = world vertices gathered by F (was: per-corner einsum of P3); per-point maths unchanged.
  * transparent / mirror passes: triangle subset via tri_sel (same result as zeroing F rows), mirror 'behind' test from the shared world vertices.
  Only LIBERO-style scenes (no shadow-casting light) are supported; frame_lb2 raises if a light casts shadows."""
import torch
import torch.nn.functional as Fn
import mujoco_glfixed as GLF, mujoco_glfast as GF, mujoco_glrefl as GRF, mujoco_tex_torch as TT
from mujoco_glreflect import mirror_matrix, _mirror_lights
from mujoco_glfast_lb import _cropped, _paste
f64, f32 = torch.float64, torch.float32
INF = float("inf")


class Ep:
    """per-episode cache (one per episode; shared by its cameras)."""
    def __init__(self, pk, tp, gp, static_ent):
        dev = pk["V"].device; T = pk["F"].shape[0]; self.pk, self.tp, self.gp = pk, tp, gp
        vs = static_ent[pk["vobj"]]; self.vdyn = (~vs).nonzero()[:, 0]; self.Vw = None; self.fi = None
        isb = gp["tri_box"][:T] >= 0 if gp["box_c"].shape[0] else torch.zeros(T, dtype=torch.bool, device=dev)
        tpl = gp.get("tri_plane")
        if tpl is not None and gp.get("plane_mode", "model") != "off" and gp["plane_c"].shape[0]: isb = isb | (tpl[:T] >= 0)
        self.isb = isb; self.P3 = pk["V"].to(f64)[pk["F"]]; self.N3 = (tp["n_gl"] if "n_gl" in tp else tp["n"]).to(f32)
        mat = tp["mat"]; self.rg = tp["rgba"][:, :3]; self.sm = mat[:, 0:1]; self.sh = mat[:, 1] * 128.0; self.em = mat[:, 3:4]
        self.trans_tri = tp["rgba"][:, 3] < 1.0; self.xy = {}; self.tp2 = None
        if not bool(self.trans_tri.any()): self.trans_tri = None

    def world(self, i, poses):
        """world vertices (Nv,3) f64 of frame i; same einsum as rast_torch5.render / vis_ms / tex_albedo."""
        if self.fi == i: return self.Vw
        pk = self.pk; poses = poses.to(f64)
        if self.Vw is None:
            P = poses[pk["vobj"]]; self.Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], pk["V"].to(f64)) + P[:, :3, 3]
        elif self.vdyn.numel():
            d = self.vdyn; P = poses[pk["vobj"][d]]; self.Vw[d] = torch.einsum("nij,nj->ni", P[:, :3, :3], pk["V"].to(f64)[d]) + P[:, :3, 3]
        self.fi = i; return self.Vw

    def grid(self, H, W, dev):
        if (H, W) not in self.xy:
            yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); self.xy[(H, W)] = (xx.reshape(-1).to(f64), yy.reshape(-1).to(f64))
        return self.xy[(H, W)]


def cam_space(Vw, Twc):
    Twc = Twc.to(f64); return (Vw - Twc[:3, 3]) @ Twc[:3, :3]


@torch.no_grad()
def vis2(RT5, Vc, F, K, H, W, near, offs, cull=0.0, tri_sel=None, gb=False, chunk=30_000_000):
    """mujoco_glfixed_fast.vis_ms on camera-space vertices Vc (f64). gb: also the 1-sample pass of rast_torch5.render (pixel centre, its own z formula) -> (zb, tid, gbz) with
    gbz = (zbuf (HW,) inf = empty, tid (-1), hit) exactly as rast_torch5.render(...)[5] without o."""
    fx, fy, cx, cy = K; dev = Vc.device; ns = len(offs); HW = H * W; dtype = Vc.dtype
    A, B, C, T = RT5.clip_near(Vc, F if tri_sel is None else F[tri_sel], near)
    if tri_sel is not None: T = tri_sel[T]
    ua, va = fx * A[:, 0] / A[:, 2] + cx, fy * A[:, 1] / A[:, 2] + cy
    ub, vb = fx * B[:, 0] / B[:, 2] + cx, fy * B[:, 1] / B[:, 2] + cy
    uc, vc = fx * C[:, 0] / C[:, 2] + cx, fy * C[:, 1] / C[:, 2] + cy
    area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
    ox = [o[0] for o in offs] + ([0.5] if gb else []); oy = [o[1] for o in offs] + ([0.5] if gb else [])
    sx0, sx1, sy0, sy1 = min(ox), max(ox), min(oy), max(oy)
    xs = torch.clamp(torch.ceil(torch.minimum(ua, torch.minimum(ub, uc)) - sx1), min=0).long(); xe = torch.clamp(torch.floor(torch.maximum(ua, torch.maximum(ub, uc)) - sx0), max=W - 1).long()
    ys = torch.clamp(torch.ceil(torch.minimum(va, torch.minimum(vb, vc)) - sy1), min=0).long(); ye = torch.clamp(torch.floor(torch.maximum(va, torch.maximum(vb, vc)) - sy0), max=H - 1).long()
    bw, bh = xe - xs + 1, ye - ys + 1
    ok = (area != 0) & (bw > 0) & (bh > 0)
    if cull != 0.0: ok = ok & ~(area * cull > 0)
    idx = torch.nonzero(ok).flatten(); bw, bh, xs, ys = bw[idx], bh[idx], xs[idx], ys[idx]; cnt = bw * bh
    nso = ns + (1 if gb else 0)
    zbuf = torch.full((nso * HW,), INF, device=dev, dtype=dtype); keep = []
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
            uag, ubg, ucg, vag, vbg, vcg = ua[g], ub[g], uc[g], va[g], vb[g], vc[g]
            for s, (sx, sy) in enumerate(list(offs) + ([(0.5, 0.5)] if gb else [])):
                px, py = xf + sx, yf + sy
                w0 = ((ubg - px) * (vcg - py) - (ucg - px) * (vbg - py)) * inv
                w1 = ((ucg - px) * (vag - py) - (uag - px) * (vcg - py)) * inv
                w2 = 1.0 - w0 - w1
                mi = torch.nonzero((w0 >= 0) & (w1 >= 0) & (w2 >= 0)).flatten(); gm = g[mi]
                if s < ns: z = 1.0 / (w0[mi] * iz[0][gm] + w1[mi] * iz[1][gm] + w2[mi] * iz[2][gm])          # vis_ms formula
                else: z = 1.0 / (w0[mi] / A[gm, 2] + w1[mi] / B[gm, 2] + w2[mi] / C[gm, 2])                 # rast_torch5.render formula
                pix = base[mi] + s * HW
                zbuf.scatter_reduce_(0, pix, z, "amin", include_self=True); keep.append((pix, z, T[gm]))
    big = F.shape[0]; tid = torch.full((nso * HW,), big, device=dev, dtype=torch.long)
    for pix, z, t in keep:
        win = z == zbuf[pix]; tid.scatter_reduce_(0, pix[win], t[win], "amin", include_self=True)
    tid = torch.where(tid < big, tid, torch.full_like(tid, -1))
    zb, ti = zbuf.view(nso, HW), tid.view(nso, HW)
    if not gb: return zb, ti, None
    return zb[:ns], ti[:ns], (zb[ns], ti[ns], ti[ns] >= 0)


def tex2(tp, Vc, F, zt, K, H, W, lod_bias=0.0):
    """mujoco_tex_torch.tex_albedo with the camera-space vertices given (identical maths)."""
    zbuf, tid, o, hit = zt; fx, fy, cx, cy = K; dev = Vc.device
    tc = tid.clamp(min=0); base = tp["rgba"][tc, :3]
    if not tp["any_tex"]: return (base * hit[:, None]).view(H, W, 3), None
    md = tp["mode"][tc] * hit; sel = torch.nonzero(md > 0).flatten(); out = base.clone()
    if sel.numel():
        ts = tc[sel]; Ft = F[ts]
        pa = Vc[Ft[:, 0]]; e0 = Vc[Ft[:, 1]] - pa; e1 = Vc[Ft[:, 2]] - pa
        nrm = torch.cross(e0, e1, dim=1); dpl = (nrm * pa).sum(1)
        py = (sel // W).to(f64) + 0.5; px = (sel % W).to(f64) + 0.5
        d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); den = d00 * d11 - d01 * d01
        good = den > 1e-300; dens = torch.where(good, den, torch.ones_like(den))

        def bary(qx, qy):
            r = torch.stack([(qx - cx) / fx, (qy - cy) / fy, torch.ones_like(qx)], 1); nr = (nrm * r).sum(1)
            nr = torch.where(nr.abs() < 1e-300, torch.full_like(nr, 1e-300), nr)
            e2 = r * (dpl / nr)[:, None] - pa; d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
            w1 = torch.where(good, (d11 * d20 - d01 * d21) / dens, torch.full_like(den, 1 / 3)); w2 = torch.where(good, (d00 * d21 - d01 * d20) / dens, torch.full_like(den, 1 / 3))
            return torch.stack([1 - w1 - w2, w1, w2], 1).to(f32)
        w0 = bary(px, py).clamp(0, 1); w0 = w0 / w0.sum(1, keepdim=True).clamp(min=1e-12)
        wx = bary(px + 1, py); wy = bary(px, py + 1)
        tx = tp["tex"][ts].clamp(min=0); m2 = md[sel] == 2
        cuv = tp["uv"][ts]; it = lambda w, a: (w[:, :, None] * a).sum(1)
        uv0, uvx, uvy = it(w0, cuv), it(wx, cuv), it(wy, cuv)
        slot = tp["slots"][tx, 0]
        if tp["any_cube"] and bool(m2.any()):
            cd = tp["dir"][ts]; face, s0, t0 = TT._cube_st(it(w0, cd)); _, sx, tx_ = TT._cube_st(it(wx, cd), face); _, sy, ty_ = TT._cube_st(it(wy, cd), face)
            uv0 = torch.where(m2[:, None], torch.stack([s0, t0], 1), uv0); uvx = torch.where(m2[:, None], torch.stack([sx, tx_], 1), uvx)
            uvy = torch.where(m2[:, None], torch.stack([sy, ty_], 1), uvy)
            slot = torch.where(m2, torch.gather(tp["slots"][tx], 1, face[:, None])[:, 0], slot)
        wh = torch.stack([tp["lw"][slot, 0], tp["lh"][slot, 0]], 1).to(f32)
        rho = torch.maximum(((uvx - uv0) * wh).norm(dim=1), ((uvy - uv0) * wh).norm(dim=1))
        lod = torch.log2(torch.nan_to_num(rho, nan=1.0, posinf=1e6).clamp(min=1.0)) + lod_bias
        lod = torch.minimum(lod.clamp(min=0), (tp["nlev"][slot] - 1).to(f32))
        l0 = lod.floor().long(); l1 = torch.minimum(l0 + 1, tp["nlev"][slot] - 1); fr = (lod - l0)[:, None]
        wrap = ~m2
        u = torch.where(wrap, uv0[:, 0] - torch.floor(uv0[:, 0]), uv0[:, 0].clamp(0, 1)); v = torch.where(wrap, uv0[:, 1] - torch.floor(uv0[:, 1]), uv0[:, 1].clamp(0, 1))
        col = TT._bilin(tp, slot, l0, u, v, wrap) * (1 - fr) + TT._bilin(tp, slot, l1, u, v, wrap) * fr
        out[sel] = col * base[sel]
    return (out * hit[:, None]).view(H, W, 3), None


@torch.no_grad()
def lit3(RT5, ep, tp, gp, L, env, Vw, Twc, poses, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, tri_sel=None, bg=0.0, quads=None, quant=True, gb=False, extra=None, dt=f32):
    """render_lit_fast2 (shadow=False path: no shadow-casting light) on shared world vertices. Returns (out dict, gbuf zt or None)."""
    pk = ep.pk; dev = Vw.device; fx, fy, cx, cy = K; N = H * W; ns = len(pattern)
    Twc = Twc.to(f64); poses = poses.to(f64); Vc = cam_space(Vw, Twc); xy = ep.grid(H, W, dev)
    ex = lambda x: x[:, None].expand(-1, 3, *x.shape[1:]).reshape(-1, *x.shape[1:])
    zb, ti, gbz = vis2(RT5, Vc, pk["F"], K, H, W, pk["near"], pattern, cull=cull, tri_sel=tri_sel, gb=gb)
    hit_ = ti >= 0; o_ = pk["tobj"][ti.clamp(min=0)]
    zbuf, tid, o, hit = zb.reshape(-1), ti.reshape(-1), o_.reshape(-1), hit_.reshape(-1)
    if tp["any_tex"]:
        sid = torch.nonzero((tp["mode"][tid.clamp(min=0)] * hit) > 0).flatten() // N
        sxs = torch.tensor([p[0] for p in pattern], dtype=f64, device=dev)[sid]; sys_ = torch.tensor([p[1] for p in pattern], dtype=f64, device=dev)[sid]
        Kk = (fx, fy, cx - sxs + 0.5, cy - sys_ + 0.5 + (sid * H).to(f64))
    else: Kk = K
    a = tex2(tp, Vc, pk["F"], (zbuf, tid, o, hit), Kk, ns * H, W)[0].reshape(-1, 3)
    px = torch.cat([xy[0] + sx - cx for sx, sy in pattern]); py = torch.cat([xy[1] + sy - cy for sx, sy in pattern])
    tc = tid.clamp(min=0); z = torch.where(hit, zbuf, torch.ones_like(zbuf)).to(f64)
    X = torch.stack([px / fx * z, py / fy * z, z], 1) @ Twc[:3, :3].T + Twc[:3, 3]
    Po = poses[o.clamp(min=0)]; Xo = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])
    P3 = ep.P3; Pp = P3[tc].to(dt); Xd = Xo.to(dt)
    e0 = Pp[:, 1] - Pp[:, 0]; e1 = Pp[:, 2] - Pp[:, 0]; e2 = Xd - Pp[:, 0]
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01; good = den > (1e-300 if dt == f64 else 1e-30); dn = torch.where(good, den, torch.ones_like(den)); third = torch.full_like(den, 1 / 3)
    w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dn).clamp(0, 1), third); w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dn).clamp(0, 1), third)
    Wc = torch.stack([(1 - w1 - w2).clamp(0, 1), w1, w2], 1); Wc = (Wc / Wc.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    # corner table only for the hit triangles
    u, inv = torch.unique(tc, return_inverse=True)
    Xe = Vw[pk["F"][u]].reshape(-1, 3); Rt = poses[pk["tobj"][u]][:, :3, :3]
    ne = Fn.normalize(torch.einsum("nij,nkj->nki", Rt.to(f32), ep.N3[u]), dim=2).reshape(-1, 3)
    campos = Twc[:3, 3]; camfwd = Twc[:3, 2]
    tab = GF._corner_passes(L, env, Xe, ne, ex(ep.rg[u]), ex(ep.sm[u]), ex(ep.sh[u]), ex(ep.em[u]), campos, camfwd, False)
    assert len(tab) == 1
    tab = [(li, C.view(-1, 3, 3), D.view(-1, 3, 3), Sp.view(-1, 3, 3)) for li, C, D, Sp in tab]
    bi = ep.isb[tc].nonzero()[:, 0]; boxp = None
    if bi.numel():
        tb = tc[bi]; _, Pb, nb, wb = GLF.box_gl_corners(gp, tb, Xo[bi], quads); Pob = Po[bi]; Rb = Pob[:, :3, :3]
        Xb = (torch.einsum("nij,nkj->nki", Rb, Pb) + Pob[:, None, :3, 3]).reshape(-1, 3)
        nbw = Fn.normalize(torch.einsum("nij,nj->ni", Rb.to(f32), nb.to(f32)), dim=1)[:, None].expand(-1, 3, -1).reshape(-1, 3)
        boxp = GF._corner_passes(L, env, Xb, nbw, ex(ep.rg[tb]), ex(ep.sm[tb]), ex(ep.sh[tb]), ex(ep.em[tb]), campos, camfwd, False)
        wb = (wb / wb.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    rgba = ep.rg[tc]; texel = torch.where((tp["mode"][tc] > 0)[:, None], a / rgba.clamp(min=1e-4), torch.ones_like(a))
    q = (lambda c: torch.round(c * 255.0) / 255.0) if quant else (lambda c: c)

    def interp(k, j):
        c = (tab[k][j][inv] * Wc[:, :, None]).sum(1)
        if boxp is not None: c[bi] = (boxp[k][j].view(-1, 3, 3) * wb[:, :, None]).sum(1)
        return c
    lit = q((interp(0, 1) * texel).clamp(0, 1)); dif = interp(0, 2) * texel; spc = interp(0, 3) * texel
    hm = hit[:, None]; bgc = torch.as_tensor(bg, dtype=f32, device=dev).expand(3)[None]
    lit = torch.where(hm, lit, bgc.expand(ns * N, 3))
    if extra is not None: lit = extra(dict(lit=lit, X=X, tid=tid, hit=hit, o=o, ns=ns))
    rs = lambda x: x.view(ns, H, W, 3).mean(0)
    out = dict(lit=rs(lit), diffuse=rs(dif.clamp(0, 1) * hm), specular=rs(spc.clamp(0, 1) * hm), vis=torch.zeros((0, H, W), device=dev), shadow_lights=[])
    if gbz is not None: gbz = (gbz[0], gbz[1], pk["tobj"][gbz[1].clamp(min=0)], gbz[2])
    return out, gbz, Vc


@torch.no_grad()
def frame_lb2(RT5, ep, tp, gp, L, env, i, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, alpha=True, refl=True, crop=True, stats=None):
    """= mujoco_glfast_lb.render_lit_fast_lb(...) for frame i (poses = poses of frame i) + the G-buffer zt of rast_torch5.render. -> (out, zt, Vc)."""
    assert not any(li["castshadow"] for li in L), "frame_lb2: shadow-casting lights not supported (use mujoco_glfast_lb)"
    pk = ep.pk; poses64 = poses.to(f64); Twc64 = Twc.to(f64); ns = len(pattern); info = {}; Vw = ep.world(i, poses64)
    rp = GRF.refl_plane(gp, pk, poses64) if refl else None
    if rp is not None and float(torch.dot(Twc64[:3, 3] - rp[0], rp[1])) <= 0: rp = None
    trans_tri = ep.trans_tri if alpha else None

    def hook(d):
        lit, tid, hit = d["lit"], d["tid"], d["hit"]; tc = tid.clamp(min=0)
        if trans_tri is not None:
            al = tp["rgba"][tc, 3]; tr = hit & (al < 1.0)
            if bool(tr.any()):
                if not hasattr(ep, "opq_sel"): ep.opq_sel = (~trans_tri).nonzero()[:, 0]
                cap = {}
                def run(Kc, Hc, Wc):
                    o2, _, _ = lit3(RT5, ep, tp, gp, L, env, Vw, Twc64, poses64, Kc, Hc, Wc, pattern=pattern, cull=cull, tri_sel=ep.opq_sel, extra=lambda dd: cap.__setitem__("lit", dd["lit"]) or dd["lit"])
                    cap["o2"] = o2; cap["win"] = (Kc, Hc, Wc); return cap["lit"]
                lo = _cropped(tr, ns, H, W, K, run) if crop else run(K, H, W)
                A = torch.where(tr, al, torch.ones_like(al))[:, None].to(lit.dtype); lit = A * lit + (1 - A) * lo
                info["Am"] = A.view(ns, H, W, 1).mean(0); o2 = cap["o2"]; Kc, Hc, Wc = cap["win"]
                if (Hc, Wc) != (H, W):
                    x0, y0 = int(round(K[2] - Kc[2])), int(round(K[3] - Kc[3]))
                    o2 = {k: _paste(o2[k], H, W, y0, x0) for k in ("diffuse", "specular")}
                info["o2"] = o2
                if stats is not None: stats["alpha_frames"] = stats.get("alpha_frames", 0) + 1
        if rp is not None:
            p, n, rt = rp
            sF = ((Vw - p) @ n)[pk["F"]]; behind = (sF < -1e-6).all(1); top = rt & (sF.abs() < 1e-5).all(1)
            mk = hit & top[tc]
            if bool(mk.any()):
                if ep.tp2 is None:
                    r = float(gp["refl_r"]); tp2 = dict(tp); rg = tp["rgba"].clone(); rg[:, :3] *= r; tp2["rgba"] = rg; ep.tp2 = tp2
                    ep.rg_m = rg[:, :3]
                drop = rt | (tp["rgba"][:, 3] < 0.995) | behind; sel = (~drop).nonzero()[:, 0]
                cap = {}; Lm = _mirror_lights(L, Twc64); Twm = mirror_matrix(p, n) @ Twc64
                def run2(Kc, Hc, Wc):
                    rg0 = ep.rg; ep.rg = ep.rg_m
                    try: lit3(RT5, ep, ep.tp2, gp, Lm, env, Vw, Twm, poses64, Kc, Hc, Wc, pattern=pattern, cull=cull, tri_sel=sel, bg=0.0, extra=lambda dd: cap.__setitem__("lit", dd["lit"]) or dd["lit"])
                    finally: ep.rg = rg0
                    return cap["lit"]
                lm = _cropped(mk, ns, H, W, K, run2) if crop else run2(K, H, W)
                lit = torch.where(mk[:, None], (lit + lm).clamp(0, 1), lit)
                if stats is not None: stats["refl_samples"] = stats.get("refl_samples", 0) + int(mk.sum())
        return lit

    out, zt, Vc = lit3(RT5, ep, tp, gp, L, env, Vw, Twc64, poses64, K, H, W, pattern=pattern, cull=cull, gb=True, extra=hook)
    if "Am" in info:
        Am, o2 = info["Am"], info["o2"]
        out["diffuse"] = Am * out["diffuse"] + (1 - Am) * o2["diffuse"]; out["specular"] = Am * out["specular"] + (1 - Am) * o2["specular"]
    return out, zt, Vc
