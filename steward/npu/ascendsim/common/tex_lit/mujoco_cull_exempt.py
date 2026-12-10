# mujoco_cull_exempt.py - back-face culling with per-triangle exemption (transparent triangles, rgba alpha < 0.995, are never culled): matches MuJoCo official frames on the
# KITCHEN_SCENE6 microwave glass (libero/validate/CULL_TRANS_AB.txt). Wraps mujoco_glfast_lb2.vis2 and mujoco_glfixed_fast.vis_ms; installs into mujoco_glfast_lb3 / mujoco_glfixed_fast namespaces.
# Exemption only when cull > 0 (main / opaque passes); mirror (-cull) and shadow-map (caster_cull -1) passes unchanged. No exempt triangle in the set -> bit-identical.
import torch
import mujoco_glfast_lb2 as G2, mujoco_glfast_lb3 as G3, mujoco_glfixed_fast as GFF

STATE = dict(exempt=None)          # bool (num_tris,) on the device, set per episode by set_exempt()
_vis2, _vis_ms = G2.vis2, GFF.vis_ms


def set_exempt(mask):
    STATE["exempt"] = mask if (mask is not None and bool(mask.any())) else None


def _keep(Vc, F, sel, K, near, cull):
    Fs = F[sel]; fx, fy, cx, cy = K
    A, B, C = Vc[Fs[:, 0]], Vc[Fs[:, 1]], Vc[Fs[:, 2]]
    # sign of the image-space area of vis2 = sign(fx*fy * A.(B x C)) for z > 0; the plane test also holds for near-clipped pieces (same plane, same orientation)
    area = (A * torch.cross(B, C, dim=1)).sum(1) * (fx * fy)
    return sel[~(area * cull > 0) | STATE["exempt"][sel]]


def vis2(RT5, Vc, F, K, H, W, near, offs, cull=0.0, tri_sel=None, gb=False, chunk=30_000_000):
    ex = STATE["exempt"]; sel = tri_sel if tri_sel is not None else torch.arange(len(F), device=F.device)
    if cull <= 0.0 or ex is None or not bool(ex[sel].any()): return _vis2(RT5, Vc, F, K, H, W, near, offs, cull=cull, tri_sel=tri_sel, gb=gb, chunk=chunk)
    return _vis2(RT5, Vc, F, K, H, W, near, offs, cull=0.0, tri_sel=_keep(Vc, F, sel, K, near, cull), gb=gb, chunk=chunk)


def vis_ms(RT5, V, vobj, F, poses, Twc, K, H, W, near, offs=((0.5, 0.5),), cull=0.0, dtype=torch.float64, tri_sel=None, need_tid=True, chunk=30_000_000):
    ex = STATE["exempt"]; sel = tri_sel if tri_sel is not None else torch.arange(len(F), device=F.device)
    if cull <= 0.0 or ex is None or not bool(ex[sel].any()):
        return _vis_ms(RT5, V, vobj, F, poses, Twc, K, H, W, near, offs=offs, cull=cull, dtype=dtype, tri_sel=tri_sel, need_tid=need_tid, chunk=chunk)
    Vd, Pd, Td = V.to(dtype), poses.to(dtype), Twc.to(dtype); P = Pd[vobj]
    Vc = (torch.einsum("nij,nj->ni", P[:, :3, :3], Vd) + P[:, :3, 3] - Td[:3, 3]) @ Td[:3, :3]
    return _vis_ms(RT5, V, vobj, F, poses, Twc, K, H, W, near, offs=offs, cull=0.0, dtype=dtype, tri_sel=_keep(Vc, F, sel, K, near, cull), need_tid=need_tid, chunk=chunk)


def install():
    G3.vis2 = vis2; GFF.vis_ms = vis_ms
