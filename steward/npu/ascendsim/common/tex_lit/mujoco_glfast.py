# mujoco_glfast.py - faster version of mujoco_glfixed.render_lit_msaa (same image up to rounding): vertex colours computed ONCE per triangle corner (not per pixel), the 4 MSAA samples shaded in one pass, shadow depth map reused while no pose changes, float32 option.
# Pure torch. Needs mujoco_glfixed.py.
# Reuse: render_lit_fast(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, state=dict()) -> dict like mujoco_glfixed.shade_gl; keep `state` across frames of one scene.
import torch
import torch.nn.functional as Fn
import mujoco_glfixed as GLF
f64, f32 = torch.float64, torch.float32


def _corner_passes(L, env, Xe, ne, rg, sm, sh, em, campos, camfwd, shadow=True):
    """vertex colours at M evaluation points -> list of passes [(light or None, C (M,3) clamped, D, S)]; pass 0 = emission + all non-shadow lights."""
    Dn = em.expand(-1, 3) + env["nolight_ambient"]; Sn = torch.zeros_like(Dn); out = []
    for li in L:
        Dl, Sl = GLF.light_terms(li, Xe, ne, campos, camfwd, sh)
        if li["castshadow"] and shadow: out.append((li, (rg * Dl + sm * Sl).clamp(0, 1), rg * Dl, sm * Sl))
        else: Dn = Dn + Dl; Sn = Sn + Sl
    return [(None, (rg * Dn + sm * Sn).clamp(0, 1), rg * Dn, sm * Sn)] + out


@torch.no_grad()
def render_lit_fast(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, S=None, dt=f32, state=None, shadow=True, quads=None, quant=True, bg=0.0, caster_cull=-1.0, timing=None):
    """state: dict kept by the caller across frames (static tables + shadow maps of the last poses). dt: dtype of the per-pixel maths (f32 fast / f64 = as mujoco_glfixed)."""
    state = state if state is not None else {}
    dev = pk["V"].device; fx, fy, cx, cy = K; N = H * W; ns = len(pattern); T = pk["F"].shape[0]
    poses = poses.to(f64); Twc = Twc.to(f64); S = int(S or gp["quality"].get("shadowsize", 4096))
    if "isb" not in state:                                                           # static per-triangle tables
        state["isb"] = gp["tri_box"][:T] >= 0 if gp["box_c"].shape[0] else torch.zeros(T, dtype=torch.bool, device=dev)
        state["P3"] = pk["V"].to(f64)[pk["F"]]; state["N3"] = (tp["n_gl"] if "n_gl" in tp else tp["n"]).to(f32)
        mat = tp["mat"]; state["rg"] = tp["rgba"][:, :3]; state["sm"] = mat[:, 0:1]; state["sh"] = mat[:, 1] * 128.0; state["em"] = mat[:, 3:4]
        yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); state["xy"] = (xx.reshape(-1).to(f64), yy.reshape(-1).to(f64))
    if state.get("poses") is None or not torch.equal(state["poses"], poses): state["poses"] = poses.clone(); state["smap"] = {}      # shadow maps valid only while nothing moved
    ex = lambda x: x[:, None].expand(-1, 3, *x.shape[1:]).reshape(-1, *x.shape[1:])
    # ---- vertex colours of every triangle corner (3T points), once per frame
    P3 = state["P3"]; Pt = poses[pk["tobj"]]; Rt = Pt[:, :3, :3]; tt = Pt[:, :3, 3]
    Xe = (torch.einsum("nij,nkj->nki", Rt, P3) + tt[:, None]).reshape(-1, 3)
    ne = Fn.normalize(torch.einsum("nij,nkj->nki", Rt.to(f32), state["N3"]), dim=2).reshape(-1, 3)
    campos = Twc[:3, 3]; camfwd = Twc[:3, 2]
    tab = _corner_passes(L, env, Xe, ne, ex(state["rg"]), ex(state["sm"]), ex(state["sh"]), ex(state["em"]), campos, camfwd, shadow)
    tab = [(li, C.view(T, 3, 3), D.view(T, 3, 3), Sp.view(T, 3, 3)) for li, C, D, Sp in tab]
    # ---- visibility + albedo per sample position, concatenated to 4N pixels
    zb, ti, oo, hh, al, px, py = [], [], [], [], [], [], []
    for sx, sy in pattern:
        Kk = (fx, fy, cx - sx + 0.5, cy - sy + 0.5)
        zt = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, Twc, Kk, H, W, pk["near"], tri_albedo=pk["ta"], cull=cull)[5]
        alb, _ = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], zt, poses, Twc, Kk, H, W)
        zb.append(zt[0].reshape(-1)); ti.append(zt[1].reshape(-1)); oo.append(zt[2].reshape(-1)); hh.append(zt[3].reshape(-1)); al.append(alb.reshape(-1, 3))
        px.append(state["xy"][0] + sx - cx); py.append(state["xy"][1] + sy - cy)
    zbuf, tid, o, hit, a = torch.cat(zb), torch.cat(ti), torch.cat(oo), torch.cat(hh), torch.cat(al); px = torch.cat(px); py = torch.cat(py)
    tc = tid.clamp(min=0); z = torch.where(hit, zbuf, torch.ones_like(zbuf)).to(f64)
    X = torch.stack([px / fx * z, py / fy * z, z], 1) @ Twc[:3, :3].T + Twc[:3, 3]                                    # world point, f64 (cheap; kept exact for the shadow test)
    Po = poses[o.clamp(min=0)]; Xo = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])
    Pp = P3[tc].to(dt); Xd = Xo.to(dt)
    e0 = Pp[:, 1] - Pp[:, 0]; e1 = Pp[:, 2] - Pp[:, 0]; e2 = Xd - Pp[:, 0]
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01; good = den > (1e-300 if dt == f64 else 1e-30); dn = torch.where(good, den, torch.ones_like(den)); third = torch.full_like(den, 1 / 3)
    w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dn).clamp(0, 1), third); w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dn).clamp(0, 1), third)
    Wc = torch.stack([(1 - w1 - w2).clamp(0, 1), w1, w2], 1); Wc = (Wc / Wc.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    # ---- box pixels: MuJoCo's quad grid vertices, evaluated per pixel (few pixels)
    bi = state["isb"][tc].nonzero()[:, 0]; boxp = None
    if bi.numel():
        tb = tc[bi]; _, Pb, nb, wb = GLF.box_gl_corners(gp, tb, Xo[bi], quads); Pob = Po[bi]; Rb = Pob[:, :3, :3]
        Xb = (torch.einsum("nij,nkj->nki", Rb, Pb) + Pob[:, None, :3, 3]).reshape(-1, 3)
        nbw = Fn.normalize(torch.einsum("nij,nj->ni", Rb.to(f32), nb.to(f32)), dim=1)[:, None].expand(-1, 3, -1).reshape(-1, 3)
        boxp = _corner_passes(L, env, Xb, nbw, ex(state["rg"][tb]), ex(state["sm"][tb]), ex(state["sh"][tb]), ex(state["em"][tb]), campos, camfwd, shadow)
        wb = (wb / wb.sum(1, keepdim=True).clamp(min=1e-12)).to(f32)
    rgba = state["rg"][tc]; texel = torch.where((tp["mode"][tc] > 0)[:, None], a / rgba.clamp(min=1e-4), torch.ones_like(a))
    q = (lambda c: torch.round(c * 255.0) / 255.0) if quant else (lambda c: c)

    def interp(k, j):                                                                # pass k, component j (1 = clamped colour, 2 = diffuse, 3 = specular)
        c = (tab[k][j][tc] * Wc[:, :, None]).sum(1)
        if boxp is not None: c[bi] = (boxp[k][j].view(-1, 3, 3) * wb[:, :, None]).sum(1)
        return c
    lit = q((interp(0, 1) * texel).clamp(0, 1)); dif = interp(0, 2) * texel; spc = interp(0, 3) * texel; vis_all = []; names = []
    for k in range(1, len(tab)):
        li = tab[k][0]
        v = GLF.shadow_vis_gl(RT5, pk, poses, li, env, X, S, caster_cull, state["smap"]) * hit; vis_all.append(v.view(ns, H, W).mean(0)); names.append(li["name"])
        lit = (lit + q((interp(k, 1) * texel).clamp(0, 1)) * v[:, None]).clamp(0, 1)
        dif = dif + interp(k, 2) * texel * v[:, None]; spc = spc + interp(k, 3) * texel * v[:, None]
    hm = hit[:, None]; bgc = torch.as_tensor(bg, dtype=f32, device=dev).expand(3)[None]
    rs = lambda x: x.view(ns, H, W, 3).mean(0)
    return dict(lit=rs(torch.where(hm, lit, bgc.expand(ns * N, 3))), diffuse=rs(dif.clamp(0, 1) * hm), specular=rs(spc.clamp(0, 1) * hm),
                vis=torch.stack(vis_all) if vis_all else torch.zeros((0, H, W), device=dev), shadow_lights=names)
