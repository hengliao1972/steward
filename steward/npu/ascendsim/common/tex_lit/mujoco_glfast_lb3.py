# mujoco_glfast_lb3.py - copy of core/mujoco_glfast_lb2.py (lit3 / frame_lb2) with two MuJoCo-GL face options: back-face CULLING (MuJoCo default mjRND_CULL_FACE=1, glFrontFace CCW, CW in the
# reflection pass) and optional two-sided lighting (normal flipped on back-facing triangles, as GL_LIGHT_MODEL_TWO_SIDE). Pure torch.
# Reuse: frame_lb3(RT5, ep, tp, gp, L, env, i, poses, Twc, K, H, W, cull=..., two_side=...) with ep = mujoco_glfast_lb2.Ep; cull=0.0, two_side=False gives exactly frame_lb2. tex2 / Ep / vis2 from lb2.
"""Why: libero_plus can_of_sardines_1_main is wound inward. MuJoCo 3.3.2 src/render/render_gl3.c: glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, 0) (one-sided lighting) and
glEnable(GL_CULL_FACE) when scn->flags[mjRND_CULL_FACE] (default 1 in MjvScene), glFrontFace(GL_CCW), glFrontFace(GL_CW) while drawing reflections. With culling the near (back-facing) wall of
an inward mesh is removed and the inside of the far wall is seen, lit with its (camera-facing) normal. lb2 rendered without culling -> near wall with normals pointing away -> ambient only.
cull: value passed to vis2 (a triangle is dropped when image-space area * cull > 0); the mirror pass uses -cull (reflected camera flips the winding). two_side: flip corner normals of triangles
whose world winding normal faces away from the camera position (alternative fix; MuJoCo itself does not do this)."""
import torch
import torch.nn.functional as Fn
import mujoco_glfixed as GLF, mujoco_glfast as GF, mujoco_glrefl as GRF, mujoco_tex_torch as TT
from mujoco_glreflect import mirror_matrix, _mirror_lights
from mujoco_glfast_lb import _cropped, _paste
from mujoco_glfast_lb2 import Ep, cam_space, vis2, tex2
f64, f32 = torch.float64, torch.float32
INF = float("inf")


def lit3(RT5, ep, tp, gp, L, env, Vw, Twc, poses, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, tri_sel=None, bg=0.0, quads=None, quant=True, gb=False, extra=None, dt=f32, two_side=False):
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
    if two_side:                                                                     # GL two-sided lighting: back-facing triangle -> negated vertex normals
        Xq = Xe.view(-1, 3, 3); fn = torch.cross(Xq[:, 1] - Xq[:, 0], Xq[:, 2] - Xq[:, 0], dim=1)
        back = (fn * (campos[None] - Xq[:, 0])).sum(1) < 0
        ne = (ne.view(-1, 3, 3) * torch.where(back, -1.0, 1.0).to(f32)[:, None, None]).reshape(-1, 3)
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
def frame_lb3(RT5, ep, tp, gp, L, env, i, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, alpha=True, refl=True, crop=True, stats=None, two_side=False):
    """= mujoco_glfast_lb2.frame_lb2 + cull / two_side options (module docstring). = mujoco_glfast_lb.render_lit_fast_lb(...) for frame i (poses = poses of frame i) + the G-buffer zt of rast_torch5.render. -> (out, zt, Vc)."""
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
                    o2, _, _ = lit3(RT5, ep, tp, gp, L, env, Vw, Twc64, poses64, Kc, Hc, Wc, pattern=pattern, cull=cull, tri_sel=ep.opq_sel, two_side=two_side, extra=lambda dd: cap.__setitem__("lit", dd["lit"]) or dd["lit"])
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
                    try: lit3(RT5, ep, ep.tp2, gp, Lm, env, Vw, Twm, poses64, Kc, Hc, Wc, pattern=pattern, cull=-cull, tri_sel=sel, bg=0.0, two_side=two_side, extra=lambda dd: cap.__setitem__("lit", dd["lit"]) or dd["lit"])
                    finally: ep.rg = rg0
                    return cap["lit"]
                lm = _cropped(mk, ns, H, W, K, run2) if crop else run2(K, H, W)
                lit = torch.where(mk[:, None], (lit + lm).clamp(0, 1), lit)
                if stats is not None: stats["refl_samples"] = stats.get("refl_samples", 0) + int(mk.sum())
        return lit

    out, zt, Vc = lit3(RT5, ep, tp, gp, L, env, Vw, Twc64, poses64, K, H, W, pattern=pattern, cull=cull, gb=True, two_side=two_side, extra=hook)
    if "Am" in info:
        Am, o2 = info["Am"], info["o2"]
        out["diffuse"] = Am * out["diffuse"] + (1 - Am) * o2["diffuse"]; out["specular"] = Am * out["specular"] + (1 - Am) * o2["specular"]
    return out, zt, Vc
