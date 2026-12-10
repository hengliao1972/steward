# mujoco_tex_torch.py - S1 textured albedo for MuJoCo scenes on top of rast_torch5 visibility (pure PyTorch: torch + numpy only).
# Scene format = texpack of core/mujoco_export.py.
# Reuse: load_texpack(), tex_albedo() (per-pixel UV / cube lookup, trilinear mip, MuJoCo conventions), clay_factor(), area240().
"""Everything here is torch. Input visibility zt = (zbuf, tid, o, hit) is the 6th return value of rast_torch5.render (unchanged rasteriser).
Per pixel: the triangle plane is intersected with the pixel-centre ray and the rays of the +x / +y neighbour pixels (camera frame, float64)
-> 3D barycentrics (perspective-correct by construction) -> UV (2D) or cube direction -> texture-space footprint from the two finite
differences -> LOD = log2(max footprint in texels) -> trilinear (bilinear in two mip levels) sample; 2D textures wrap, cube faces clamp.
This is the same filter MuJoCo's GL uses (GL_LINEAR_MIPMAP_LINEAR, no anisotropy), so minified textures are alias-free.
Geometric edges are sampled at pixel centres like every other existing buffer (no edge supersampling)."""
import json
import numpy as np, torch
import torch.nn.functional as Fn
import dev_util as DEV
LIGHT_CV = np.array([-0.3, -0.6, -0.74]); LIGHT_CV = LIGHT_CV / np.linalg.norm(LIGHT_CV); AMBIENT, DIFFUSE = 0.3, 0.7


def load_texpack(path, dev=None):
    dev = DEV.default_device() if dev is None else dev
    z = np.load(path); meta = json.loads(str(z["tex_meta"])); t_ = lambda x, d: torch.tensor(np.ascontiguousarray(x), dtype=d, device=dev)
    n = meta["n_images"]; bufs, loff, lh, lw = [], [], [], []; off = 0; L = 1
    levels = []
    for i in range(n):
        im = t_(z[f"tex_{i}"], torch.float32).permute(2, 0, 1)[None] / 255.0; lv = [im]
        while max(lv[-1].shape[2:]) > 1:
            h, w = lv[-1].shape[2:]; lv.append(Fn.interpolate(lv[-1], size=(max(h // 2, 1), max(w // 2, 1)), mode="area"))
        levels.append(lv); L = max(L, len(lv))
    for lv in levels:
        o_, h_, w_ = [], [], []
        for k in range(L):
            x = lv[min(k, len(lv) - 1)]
            if k < len(lv):
                bufs.append(x[0].permute(1, 2, 0).reshape(-1, 3)); o_.append(off); off += x.shape[2] * x.shape[3]
            else: o_.append(o_[-1])
            h_.append(x.shape[2]); w_.append(x.shape[3])
        loff.append(o_); lh.append(h_); lw.append(w_)
    slots = [t["slots"] if len(t["slots"]) == 6 else t["slots"] * 6 for t in meta["textures"]] or [[0] * 6]
    tp = dict(mode=t_(z["tri_mode"], torch.long), tex=t_(z["tri_tex"], torch.long), uv=t_(z["tri_uv"], torch.float32), dir=t_(z["tri_dir"], torch.float32),
              rgba=t_(z["tri_rgba"], torch.float32), n=t_(z["tri_n"], torch.float32), mat=t_(z["tri_mat"], torch.float32),
              buf=torch.cat(bufs) if bufs else torch.ones((1, 3), device=dev), loff=t_(loff or [[0]], torch.long), lh=t_(lh or [[1]], torch.long), lw=t_(lw or [[1]], torch.long),
              nlev=t_([len(lv) for lv in levels] or [1], torch.long), slots=t_(slots, torch.long), meta=meta, any_tex=bool((z["tri_mode"] > 0).any()),
              any_cube=bool((z["tri_mode"] == 2).any()))
    return tp


def _bilin(tp, slot, lev, u, v, wrap):
    th, tw, to = tp["lh"][slot, lev], tp["lw"][slot, lev], tp["loff"][slot, lev]
    x = u * tw - 0.5; y = v * th - 0.5
    x0 = torch.floor(x); y0 = torch.floor(y); ax = (x - x0)[:, None]; ay = (y - y0)[:, None]
    x0 = x0.long(); y0 = y0.long()
    xa, xb, ya, yb = x0 % tw, (x0 + 1) % tw, y0 % th, (y0 + 1) % th
    xa = torch.where(wrap, xa, x0.clamp(min=0).minimum(tw - 1)); xb = torch.where(wrap, xb, (x0 + 1).clamp(min=0).minimum(tw - 1))
    ya = torch.where(wrap, ya, y0.clamp(min=0).minimum(th - 1)); yb = torch.where(wrap, yb, (y0 + 1).clamp(min=0).minimum(th - 1))
    b = tp["buf"]
    return (b[to + ya * tw + xa] * (1 - ax) + b[to + ya * tw + xb] * ax) * (1 - ay) + (b[to + yb * tw + xa] * (1 - ax) + b[to + yb * tw + xb] * ax) * ay


def _cube_st(d, face=None):
    """OpenGL cube-map face selection. d (N,3) -> face (N), s,t in [0,1]. If face is given, project onto that face (for footprints)."""
    ax = d.abs()
    if face is None:
        m = ax.argmax(1); neg = torch.gather(d, 1, m[:, None])[:, 0] < 0; face = m * 2 + neg.long()
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    sc = torch.stack([-z, z, x, x, x, -x], 1); tc = torch.stack([-y, -y, z, -z, -y, -y], 1); ma = torch.stack([x, x, y, y, z, z], 1).abs().clamp(min=1e-20)
    g = lambda a: torch.gather(a, 1, face[:, None])[:, 0]
    return face, (g(sc) / g(ma) + 1) * 0.5, (g(tc) / g(ma) + 1) * 0.5


@torch.no_grad()
def tex_albedo(tp, V, vobj, F, zt, poses, Twc, K, H, W, lod_bias=0.0, grid=None):
    """-> albedo float32 (H,W,3) in 0..1 (texel x rgba, background 0), lod (H,W) float32 (nan where untextured).  All torch."""
    zbuf, tid, o, hit = zt; fx, fy, cx, cy = K; dev = V.device; f64 = DEV.geom_dtype(dev); f32 = torch.float32
    tc = tid.clamp(min=0)
    base = tp["rgba"][tc, :3]
    if not tp["any_tex"]:
        return (base * hit[:, None]).view(H, W, 3), None
    P = poses.to(f64)[vobj]; Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], V.to(f64)) + P[:, :3, 3]
    Vc = (Vw - Twc[:3, 3].to(f64)) @ Twc[:3, :3].to(f64)
    md = tp["mode"][tc] * hit
    sel = torch.nonzero(md > 0).flatten()                 # only textured pixels
    out = base.clone()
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
            cd = tp["dir"][ts]; face, s0, t0 = _cube_st(it(w0, cd)); _, sx, tx_ = _cube_st(it(wx, cd), face); _, sy, ty_ = _cube_st(it(wy, cd), face)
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
        col = _bilin(tp, slot, l0, u, v, wrap) * (1 - fr) + _bilin(tp, slot, l1, u, v, wrap) * fr
        out[sel] = col * base[sel]
        lodmap = torch.full((H * W,), float("nan"), device=dev); lodmap[sel] = lod
    else:
        lodmap = None
    return (out * hit[:, None]).view(H, W, 3), (lodmap.view(H, W) if lodmap is not None else None)


def clay_factor(normal_cam):
    """clay shading factor of the existing proxies: 0.3 + 0.7 |n.L|, L fixed in the OpenCV camera frame. normal_cam (H,W,3) unit (0 on background)."""
    L = torch.as_tensor(LIGHT_CV, device=normal_cam.device, dtype=normal_cam.dtype)
    return AMBIENT + DIFFUSE * (normal_cam * L).sum(-1).abs()


def to_u8(x): return (x.clamp(0, 1) * 255.0).add(0.5).to(torch.uint8)


def area240(x_u8, rule=None):
    """packed-size copy, same convention as data/benchpack_rev1 (bp_pack.plan): H<240 -> native; else scale 240/H (area mean), centre-crop width to 320.
    x_u8 (N,H,W,C) uint8 -> (N,h,w,C) uint8."""
    N, H, W, C = x_u8.shape
    if H < 240: return x_u8
    wf = int(round(W * 240.0 / H)); y = Fn.interpolate(x_u8.permute(0, 3, 1, 2).float(), size=(240, wf), mode="area")
    if wf > 320:
        x0 = (wf - 320) // 2; y = y[..., x0:x0 + 320]
    return y.add(0.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
