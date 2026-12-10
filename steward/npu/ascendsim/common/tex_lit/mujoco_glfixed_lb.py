# mujoco_glfixed_lb.py - mujoco_glfixed.render_lit_msaa + MuJoCo-style transparency (alpha < 1 geoms blended over the opaque scene). Does not modify mujoco_glfixed.py (imports it).
# Pure torch. Why a new file: LIBERO has a glass geom (wine rack, alpha 0.1) that the base module draws opaque.
# Reuse: prep_alpha(tp, pk) once per pack; render_lit_msaa_alpha(...) = same arguments / result as mujoco_glfixed.render_lit_msaa.
"""MuJoCo draws transparent geoms after all opaque ones, back to front, with glBlendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA) and back-face culling on.
Emulation: per MSAA sample, visibility of ALL triangles (nearest) and of the OPAQUE triangles only; where the nearest triangle is transparent:
colour = a * shade(transparent) + (1 - a) * shade(opaque behind). Only the NEAREST transparent layer is blended (exact for one convex transparent geom per pixel).
Spot lights (cutoff / exponent / attenuation) are already handled by mujoco_glfixed.light_terms. Not emulated: several transparent layers, reflection, fog, skybox."""
import torch
import mujoco_glfixed as GLF


def prep_alpha(tp, pk):
    tr = tp["rgba"][:, 3] < 1.0
    if not bool(tr.any()): pk["opq"] = None; return 0
    idx = torch.nonzero(~tr)[:, 0]
    pk["opq"] = dict(idx=idx, F=pk["F"][idx], tobj=pk["tobj"][idx], ta=pk["ta"][idx]); return int(tr.sum())


@torch.no_grad()
def render_lit_msaa_alpha(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, alpha=True, **kw):
    acc = None; cache = {}; oq = pk.get("opq") if alpha else None; keys = ("lit", "diffuse", "specular")
    for sx, sy in pattern:
        Kk = (K[0], K[1], K[2] - sx + 0.5, K[3] - sy + 0.5)
        zt = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, Twc, Kk, H, W, pk["near"], tri_albedo=pk["ta"], cull=cull)[5]
        alb, _ = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], zt, poses, Twc, Kk, H, W)
        sh = GLF.shade_gl(RT5, tp, gp, L, env, pk, zt, poses, Twc, Kk, H, W, alb, shadow_cache=cache, **kw)
        if oq is not None:
            a = tp["rgba"][zt[1].reshape(-1).clamp(min=0), 3]; tpx = zt[3].reshape(-1) & (a < 1.0)
            if bool(tpx.any()):
                zo = RT5.render(pk["V"], pk["vobj"], oq["F"], oq["tobj"], pk["oi"], None, poses, Twc, Kk, H, W, pk["near"], tri_albedo=oq["ta"], cull=cull)[5]
                zo = (zo[0], torch.where(zo[1] >= 0, oq["idx"][zo[1].clamp(min=0)], zo[1]), zo[2], zo[3])
                alb2, _ = TT.tex_albedo(tp, pk["V"], pk["vobj"], pk["F"], zo, poses, Twc, Kk, H, W)
                s2 = GLF.shade_gl(RT5, tp, gp, L, env, pk, zo, poses, Twc, Kk, H, W, alb2, shadow_cache=cache, **kw)
                m = tpx.view(H, W, 1); af = a.view(H, W, 1).to(sh["lit"].dtype)
                for k in keys: sh[k] = torch.where(m, af * sh[k] + (1 - af) * s2[k], sh[k])
        if acc is None: acc = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sh.items()}
        else:
            for k in keys + ("vis",): acc[k] += sh[k]
    for k in keys + ("vis",): acc[k] /= len(pattern)
    return acc
