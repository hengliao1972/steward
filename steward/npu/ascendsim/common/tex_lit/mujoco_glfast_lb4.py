# mujoco_glfast_lb4.py - copy of mujoco_glfast_lb.py (render_lit_fast_lb -> render_lit_fast_lb4) whose mirror (reflection) pass uses cull=-cull (reflected camera flips the winding,
# = glFrontFace(GL_CW) in MuJoCo, same rule as mujoco_glfast_lb3.frame_lb3). Only change. Used with cull=+1 for libero_plus light_* (shadow-light) episodes; cull=0 = identical to lb.
# Shadow maps unchanged (caster_cull of mujoco_glfixed_fast).
# mujoco_glfast_lb.py - fast LIBERO-family S3: mujoco_glfixed_fast.render_lit_fast2 + glplane grid lighting + one transparent layer + MuJoCo planar reflection (glplane refl_* tables).
# Pure torch. New file: mujoco_glrefl.render_lit_msaa_refl (validated LIBERO S3, 45.54 dB) runs 4-8 full rast_torch5.render + shade_gl passes
# per frame. Nothing imported is edited. Reuse: render_lit_fast_lb(...) = same result keys as mujoco_glrefl.render_lit_msaa_refl (lit, diffuse, specular, vis, shadow_lights); keep `state`, `mstate` per episode.
"""Differences to the validated path (mujoco_glrefl -> mujoco_glfixed_lb -> mujoco_glfixed.shade_gl):
  * one multi-sample visibility pass, one texture call, per-corner vertex colours (mujoco_glfixed_fast.render_lit_fast2, same model; MetaWorld 92 dB apart from shade_gl).
  * plane pixels: render_lit_fast2 only sends pixels of triangles with gp['tri_box'] >= 0 to GLF.box_gl_corners; here the per-triangle table state['isb'] is pre-filled to also include
    gp['tri_plane'] >= 0, and mujoco_glplane.install() must have been called (it wraps GLF.box_gl_corners), so plane pixels get the GL grid vertices exactly as in shade_gl.
  * transparency (as mujoco_glfixed_lb): where the nearest sample triangle has alpha < 1, lit = a * lit + (1 - a) * lit(opaque triangles only); the opaque pass re-uses the SAME state, so its
    shadow maps (rendered with all casters, transparent ones included, as in glfixed_lb) are reused. diffuse / specular are blended with the per-pixel mean alpha (auxiliary buffers; approximation).
  * reflection (as mujoco_glrefl): mirror pass = render_lit_fast2 with Twc_m = M @ Twc, rgb x r, mirrored lights, shadow off, bg 0, reflector + transparent + behind-plane triangles dropped;
    ADDED on samples whose nearest triangle is a reflector triangle lying in the reflecting plane. Camera behind the plane -> no reflection."""
import torch
import mujoco_glfixed as GLF, mujoco_glfixed_fast as GFF, mujoco_glrefl as GRF
from mujoco_glreflect import mirror_matrix, _mirror_lights
f64, f32 = torch.float64, torch.float32


def prefill(st, tp, gp, pk):
    """static per-triangle tables of render_lit_fast2 (same as its own first-call block) with plane triangles added to 'isb'."""
    if "isb" in st: return st
    T = pk["F"].shape[0]; dev = pk["V"].device
    isb = gp["tri_box"][:T] >= 0 if gp["box_c"].shape[0] else torch.zeros(T, dtype=torch.bool, device=dev)
    tpl = gp.get("tri_plane")
    if tpl is not None and gp.get("plane_mode", "model") != "off" and gp["plane_c"].shape[0]: isb = isb | (tpl[:T] >= 0)
    st["isb"] = isb; st["P3"] = pk["V"].to(f64)[pk["F"]]; st["N3"] = (tp["n_gl"] if "n_gl" in tp else tp["n"]).to(f32)
    mat = tp["mat"]; st["rg"] = tp["rgba"][:, :3]; st["sm"] = mat[:, 0:1]; st["sh"] = mat[:, 1] * 128.0; st["em"] = mat[:, 3:4]
    return st


def _cropped(mask, ns, H, W, K, run):
    """run(Kc, Hc, Wc) -> per-sample lit (ns*Hc*Wc, 3) of a sub-window; rendered only over the bounding rectangle of mask (ns*H*W bool) and pasted into a zero (ns*H*W, 3) image.
    Exact: the window shifts the principal point by whole pixels, and the texture LOD is analytic per pixel (mujoco_tex_torch.tex_albedo), so nothing depends on the image border."""
    m2 = mask.view(ns, H, W).any(0); r = m2.any(1).nonzero()[:, 0]; c = m2.any(0).nonzero()[:, 0]
    y0, y1, x0, x1 = int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1
    if (y1 - y0) * (x1 - x0) > 0.8 * H * W: return run(K, H, W)
    lc = run((K[0], K[1], K[2] - x0, K[3] - y0), y1 - y0, x1 - x0)
    full = torch.zeros((ns, H, W, 3), dtype=lc.dtype, device=lc.device); full[:, y0:y1, x0:x1] = lc.view(ns, y1 - y0, x1 - x0, 3)
    return full.view(-1, 3)


def _paste(x, H, W, y0, x0):
    full = torch.zeros((H, W) + tuple(x.shape[2:]), dtype=x.dtype, device=x.device); full[y0:y0 + x.shape[0], x0:x0 + x.shape[1]] = x; return full


@torch.no_grad()
def render_lit_fast_lb4(RT5, TT, tp, gp, L, env, pk, poses, Twc, K, H, W, pattern=GLF.MSAA4_FLIPY, cull=0.0, state=None, mstate=None, static_ent=None, alpha=True, refl=True, vdt=f64,
                       stats=None, timing=None, crop=True):
    """state / mstate: dicts kept across the frames AND cameras of one episode (main+opaque pass / mirror pass). static_ent: mujoco_glfixed_fast.static_entities(all poses of the episode).
    crop: the opaque (transparency) and mirror passes are rendered only over the bounding rectangle of the samples that need them."""
    state = prefill(state if state is not None else {}, tp, gp, pk); mstate = mstate if mstate is not None else {}
    poses64 = poses.to(f64); Twc64 = Twc.to(f64); ns = len(pattern); info = {}
    rp = GRF.refl_plane(gp, pk, poses64) if refl else None
    if rp is not None and float(torch.dot(Twc64[:3, 3] - rp[0], rp[1])) <= 0: rp = None
    trans_tri = tp["rgba"][:, 3] < 1.0 if alpha else None
    if trans_tri is not None and not bool(trans_tri.any()): trans_tri = None

    def hook(d):
        lit, tid, hit = d["lit"], d["tid"], d["hit"]; tc = tid.clamp(min=0)
        if trans_tri is not None:
            al = tp["rgba"][tc, 3]; tr = hit & (al < 1.0)
            if bool(tr.any()):
                if "F_opq" not in state: state["F_opq"] = torch.where(trans_tri[:, None], torch.zeros_like(pk["F"]), pk["F"])
                cap = {}
                def grab(dd): cap["lit"] = dd["lit"]; return dd["lit"]
                def run(Kc, Hc, Wc):
                    cap["o2"] = GFF.render_lit_fast2(RT5, TT, tp, gp, L, env, dict(pk, F=state["F_opq"]), poses64, Twc64, Kc, Hc, Wc, pattern=pattern, cull=cull, state=state, vdt=vdt,
                                                     static_ent=static_ent, extra=grab)
                    cap["win"] = (Kc, Hc, Wc); return cap["lit"]
                lo = _cropped(tr, ns, H, W, K, run) if crop else run(K, H, W)
                A = torch.where(tr, al, torch.ones_like(al))[:, None].to(lit.dtype); lit = A * lit + (1 - A) * lo
                info["Am"] = A.view(ns, H, W, 1).mean(0); o2 = cap["o2"]; Kc, Hc, Wc = cap["win"]
                if (Hc, Wc) != (H, W):                                                  # paste the window's resolved diffuse / specular back
                    x0, y0 = int(round(K[2] - Kc[2])), int(round(K[3] - Kc[3]))
                    o2 = {k: _paste(o2[k], H, W, y0, x0) for k in ("diffuse", "specular")}
                info["o2"] = o2
                if stats is not None: stats["alpha_frames"] = stats.get("alpha_frames", 0) + 1
        if rp is not None:
            p, n, rt = rp
            Pv = poses64[pk["vobj"]]; Xv = torch.einsum("nij,nj->ni", Pv[:, :3, :3], pk["V"].to(f64)) + Pv[:, :3, 3]
            sF = ((Xv - p) @ n)[pk["F"]]; behind = (sF < -1e-6).all(1); top = rt & (sF.abs() < 1e-5).all(1)
            mk = hit & top[tc]
            if bool(mk.any()):
                if "tp2" not in mstate:
                    r = float(gp["refl_r"]); tp2 = dict(tp); rg = tp["rgba"].clone(); rg[:, :3] *= r; tp2["rgba"] = rg; mstate["tp2"] = tp2; prefill(mstate, tp2, gp, pk)
                drop = rt | (tp["rgba"][:, 3] < 0.995) | behind
                pkm = dict(pk, F=torch.where(drop[:, None], torch.zeros_like(pk["F"]), pk["F"]))
                cap = {}; Lm = _mirror_lights(L, Twc64); Twm = mirror_matrix(p, n) @ Twc64
                def grab2(dd): cap["lit"] = dd["lit"]; return dd["lit"]
                def run2(Kc, Hc, Wc):
                    GFF.render_lit_fast2(RT5, TT, mstate["tp2"], gp, Lm, env, pkm, poses64, Twm, Kc, Hc, Wc, pattern=pattern, cull=-cull, state=mstate, shadow=False, bg=0.0, vdt=vdt, extra=grab2)
                    return cap["lit"]
                lm = _cropped(mk, ns, H, W, K, run2) if crop else run2(K, H, W)
                lit = torch.where(mk[:, None], (lit + lm).clamp(0, 1), lit)
                if stats is not None: stats["refl_samples"] = stats.get("refl_samples", 0) + int(mk.sum())
        return lit

    out = GFF.render_lit_fast2(RT5, TT, tp, gp, L, env, pk, poses64, Twc64, K, H, W, pattern=pattern, cull=cull, state=state, vdt=vdt, static_ent=static_ent, timing=timing, extra=hook)
    if "Am" in info:
        Am, o2 = info["Am"], info["o2"]
        out["diffuse"] = Am * out["diffuse"] + (1 - Am) * o2["diffuse"]; out["specular"] = Am * out["specular"] + (1 - Am) * o2["specular"]
    return out
