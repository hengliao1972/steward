# mujoco_glrefl.py - MuJoCo planar reflection for the mujoco_glfixed / mujoco_glfixed_lb path (transparency kept), using the scene tables of mujoco_glplane.export_planes (refl_*).
# Pure torch. Reuses mirror_matrix / _mirror_lights of core/mujoco_glreflect.py (that one hooks render_lit_fast2).
# Reuse: render_lit_msaa_refl(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=..., **kw) = drop-in for mujoco_glfixed_lb.render_lit_msaa_alpha; gp needs load_planes(...) (refl_geom >= 0) and pk['tri_geom'].
"""Rule (render_gl3.c, MuJoCo 3.3.2): only the FIRST reflective opaque plane/box of the scene reflects (box: plane of its local +Z face). Stencil = that plane quad (box top face);
inside it the scene except the reflector is drawn mirrored (rgb x r, specular unscaled, lights mirrored, no shadows, clip plane keeps the camera side, misses black), then the reflector is ADDED (ONE, ONE).
Per MSAA sample here: lit = clamp(regular + mirror) where the front triangle is a reflector triangle lying in the reflecting plane (the top face); elsewhere regular. Clip plane per triangle
(all corners behind -> dropped; straddling triangles drawn whole). Camera behind the plane -> no reflection. Transparent geoms are left out of the mirror."""
import torch
import mujoco_glfixed as GLF, mujoco_glfixed_lb as GLB
from mujoco_glreflect import mirror_matrix, _mirror_lights
f64, f32 = torch.float64, torch.float32


def refl_plane(gp, pk, poses):
    """-> (p, n) world plane of the reflector for this frame, the reflector triangle mask, and the mask of reflector triangles in that plane; None if the scene has no reflector."""
    g = gp.get("refl_geom", -1)
    if g is None or g < 0: return None
    if "refl_tri" not in pk: pk["refl_tri"] = torch.as_tensor(pk["tri_geom"], device=pk["F"].device).long() == g
    rt = pk["refl_tri"]
    if not bool(rt.any()): return None
    e = int(pk["tobj"][rt.nonzero()[0, 0]]); Pe = poses[e].to(f64); Rl = gp["refl_R"]
    off = gp["refl_h"][2] if gp.get("refl_type", 6) == 6 else 0.0
    pl = gp["refl_c"] + Rl[:, 2] * off; p = Pe[:3, :3] @ pl + Pe[:3, 3]; n = Pe[:3, :3] @ Rl[:, 2]
    return p, n, rt


@torch.no_grad()
def render_lit_msaa_refl(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, alpha=True, stats=None, **kw):
    rp = refl_plane(gp, pk, poses); Twc64 = Twc.to(f64)
    if rp is None or float(torch.dot(Twc64[:3, 3] - rp[0], rp[1])) <= 0:
        return GLB.render_lit_msaa_alpha(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=pattern, cull=cull, alpha=alpha, **kw)
    p, n, rt = rp; r = float(gp["refl_r"])
    Pv = poses.to(f64)[pk["vobj"]]; Xv = torch.einsum("nij,nj->ni", Pv[:, :3, :3], pk["V"].to(f64)) + Pv[:, :3, 3]
    sF = ((Xv - p) @ n)[pk["F"]]; behind = (sF < -1e-6).all(1); top = rt & (sF.abs() < 1e-5).all(1)
    if "refl_tp2" not in pk:
        tp2 = dict(tp); rg = tp["rgba"].clone(); rg[:, :3] *= r; tp2["rgba"] = rg; pk["refl_tp2"] = tp2
    drop = rt | (tp["rgba"][:, 3] < 0.995) | behind
    pkm = dict(pk); pkm["F"] = torch.where(drop[:, None], torch.zeros_like(pk["F"]), pk["F"]); pkm["opq"] = None
    Twm = mirror_matrix(p, n) @ Twc64; Lm = _mirror_lights(L, Twc64)
    kwm = dict(kw); kwm["shadow"] = False; kwm["bg"] = 0.0
    keys = ("lit", "diffuse", "specular"); acc = None; nref = 0
    for sx, sy in pattern:
        one = ((sx, sy),)
        sh = GLB.render_lit_msaa_alpha(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=one, cull=cull, alpha=alpha, **kw)
        Kk = (K[0], K[1], K[2] - sx + 0.5, K[3] - sy + 0.5)
        zt = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, Twc, Kk, H, W, pk["near"], tri_albedo=pk["ta"], cull=cull)[5]
        mk = (zt[3].reshape(-1) & top[zt[1].reshape(-1).clamp(min=0)]).view(H, W, 1)
        if bool(mk.any()):
            sm = GLB.render_lit_msaa_alpha(RT5, TT, pk["refl_tp2"], gp, Lm, env, pkm, poses, Twm, K, H, W, pattern=one, cull=cull, alpha=False, **kwm)
            for k in keys: sh[k] = torch.where(mk, (sh[k] + sm[k]).clamp(0, 1), sh[k])
            nref += int(mk.sum())
        if acc is None: acc = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sh.items()}
        else:
            for k in keys + ("vis",): acc[k] += sh[k]
    for k in keys + ("vis",): acc[k] /= len(pattern)
    if stats is not None: stats["refl_samples"] = stats.get("refl_samples", 0) + nref
    return acc
