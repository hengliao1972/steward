# mujoco_lit_torch_amv.py - S3 lighting (MuJoCo fixed-function Blinn-Phong, evaluated per pixel) + shadow maps + S2 material buffers + S4 flow validity.
# Pure PyTorch (torch + numpy); scene format = texpack of core/mujoco_export.py.
# Reuse: parse_lights(tp), shade(...) -> lit / per-light visibility / diffuse / specular, mat_buffers(), flow_valid(), warp_prev().
"""Model (render_gl3.c of MuJoCo 3.2.2): light 0 = headlight (directional along the camera axis, no shadow) if active, then model lights.
per light i:  att_i * spot_i * ( amb_i * rgba + max(n.l,0) * dif_i * rgba + [n.l>0] * max(n.h,0)^(128*shininess) * spec_i * specular )
h = normalize(l + v) (LOCAL_VIEWER on), one-sided (normals not flipped), global ambient 0 when the scene has lights, + emission * rgba.
Non-shadow lights are summed and clamped to 0..1; every shadow-casting light is a separate additive pass (clamped) multiplied by its shadow
visibility (its ambient term is shadowed too, as in MuJoCo). The lit colour is then multiplied by the texel (GL_MODULATE, specular included).
Differences from MuJoCo, on purpose / known: evaluated per PIXEL with interpolated corner normals (MuJoCo: per vertex, Gouraud);
directional shadow map is centred on stat.center (MuJoCo: on the camera look-at); no reflection pass, no transparency blending, no fog, no skybox.
Shadow maps are drawn with the same rast_torch5.render (a far pinhole camera stands in for the orthographic projection)."""
import json, math
import numpy as np, torch
f64, f32 = torch.float64, torch.float32


def parse_lights(tp, dev="cuda"):
    J = tp["lights_json"] if "lights_json" in tp else None
    assert J is not None, "put json.loads(str(npz['lights'])) into tp['lights_json']"
    t = lambda x: torch.tensor(x, dtype=f32, device=dev)
    L = []
    hl = J["headlight"]
    if hl["active"]:
        L.append(dict(name="headlight", head=True, directional=True, castshadow=False, amb=t(hl["ambient"]), dif=t(hl["diffuse"]), spec=t(hl["specular"])))
    for e in J["lights"]:
        if not e.get("active", True): continue
        L.append(dict(name=e["name"], head=False, directional=bool(e.get("directional", False)), castshadow=bool(e["castshadow"]),
                      pos=torch.tensor(e.get("pos_world", e["pos_local"]), dtype=f64, device=dev), dir=torch.nn.functional.normalize(torch.tensor(e.get("dir_world", e["dir_local"]), dtype=f64, device=dev), dim=0),
                      att=e["attenuation"], cutoff=float(e["cutoff_deg"]), exponent=float(e["exponent"]), amb=t(e["ambient"]), dif=t(e["diffuse"]), spec=t(e["specular"])))
    env = dict(extent=float(J["stat"]["extent"]), center=torch.tensor(J["stat"]["center"], dtype=f64, device=dev), shadowclip=float(J["map"]["shadowclip"]),
               shadowscale=float(J["map"]["shadowscale"]), nolight_ambient=0.0 if L else 0.3)
    return L, env


def look_twc(eye, fwd):
    z = fwd / fwd.norm(); up = torch.tensor([0.0, 0.0, 1.0], dtype=f64, device=eye.device)
    if abs(float(z[2])) > 0.99: up = torch.tensor([1.0, 0.0, 0.0], dtype=f64, device=eye.device)
    x = torch.linalg.cross(up, z); x = x / x.norm(); y = torch.linalg.cross(z, x)
    T = torch.eye(4, dtype=f64, device=eye.device); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def shadow_vis(RT5, pk, poses, li, env, X, n, Lv, S=2048):
    """visibility (HW,) float32 in 0..1 of light li at world points X. One rast_torch5.render depth pass from the light + 2x2 PCF."""
    ext = env["extent"]
    if li["directional"]:
        half = env["shadowclip"] * ext; Dd = 50.0 * ext; eye = env["center"] - li["dir"] * Dd; f = (S / 2.0) * Dd / half; near = max(Dd - 4.0 * ext, 1e-3)
    else:
        fov = min(2.0 * li["cutoff"] * env["shadowscale"], 160.0); eye = li["pos"]; f = (S / 2.0) / math.tan(math.radians(fov) / 2); near = 0.01 * ext
    T = look_twc(eye, li["dir"])
    dm = RT5.render(pk["V"], pk["vobj"], pk["F"], pk["tobj"], pk["oi"], None, poses, T, (f, f, S / 2.0, S / 2.0), S, S, near, tri_albedo=pk["ta"])[0].reshape(-1)
    Xl = (X - eye) @ T[:3, :3]; z = Xl[:, 2]; zc = z.clamp(min=1e-9)
    u = f * Xl[:, 0] / zc + S / 2.0 - 0.5; v = f * Xl[:, 1] / zc + S / 2.0 - 0.5
    tex = zc / f                                                        # world size of one shadow texel at this depth
    cosl = (n * Lv).sum(1).clamp(min=0.05, max=1.0).to(f64); slope = torch.sqrt(1 - cosl * cosl) / cosl
    bias = tex * (1.5 + 2.0 * slope.clamp(max=10.0)) + 2e-4 * ext
    u0 = torch.floor(u); v0 = torch.floor(v); au = (u - u0).to(f32); av = (v - v0).to(f32); u0 = u0.long(); v0 = v0.long()
    vis = torch.zeros(X.shape[0], dtype=f32, device=X.device)
    for dx, dy, w in ((0, 0, (1 - au) * (1 - av)), (1, 0, au * (1 - av)), (0, 1, (1 - au) * av), (1, 1, au * av)):
        xi, yi = u0 + dx, v0 + dy; inb = (xi >= 1) & (xi < S - 1) & (yi >= 1) & (yi < S - 1) & (z > near)
        d = dm[(yi.clamp(0, S - 1) * S + xi.clamp(0, S - 1))]
        vis += w * (~inb | (d == 0) | (z <= d + bias)).to(f32)
    return vis


@torch.no_grad()
def shade(RT5, tp, L, env, pk, zt, poses, Twc, K, H, W, alb_tex, shadow=True, S=2048):
    """-> dict lit (H,W,3) f32 0..1, diffuse, specular (H,W,3), vis (nshadow,H,W) f32, names of the shadow lights. alb_tex = texel x rgba from tex_albedo (H,W,3)."""
    zbuf, tid, o, hit = zt; fx, fy, cx, cy = K; dev = zbuf.device; tc = tid.clamp(min=0)
    poses = poses.to(f64); Twc = Twc.to(f64)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    z = torch.where(hit, zbuf, torch.ones_like(zbuf)).to(f64)
    Pc = torch.stack([(xx.reshape(-1) + 0.5 - cx) / fx * z, (yy.reshape(-1) + 0.5 - cy) / fy * z, z], 1)
    X = Pc @ Twc[:3, :3].T + Twc[:3, 3]
    Po = poses[o.clamp(min=0)]                                           # (HW,4,4) pose of the pixel's entity
    Xo = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])     # entity-local point
    Ft = pk["F"][tc]; V = pk["V"].to(f64)
    pa = V[Ft[:, 0]]; e0 = V[Ft[:, 1]] - pa; e1 = V[Ft[:, 2]] - pa; e2 = Xo - pa
    d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); d20 = (e2 * e0).sum(1); d21 = (e2 * e1).sum(1)
    den = d00 * d11 - d01 * d01; good = den > 1e-300; dn = torch.where(good, den, torch.ones_like(den)); third = torch.full_like(den, 1 / 3)
    w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dn).clamp(0, 1), third).to(f32); w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dn).clamp(0, 1), third).to(f32)
    w0 = (1 - w1 - w2).clamp(0, 1)
    cn = tp["n"][tc]; nl = w0[:, None] * cn[:, 0] + w1[:, None] * cn[:, 1] + w2[:, None] * cn[:, 2]
    n = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", Po[:, :3, :3].to(f32), nl), dim=1)
    view = torch.nn.functional.normalize((Twc[:3, 3] - X).to(f32), dim=1)
    rgba = tp["rgba"][tc, :3]; mat = tp["mat"][tc]; spec_m = mat[:, 0:1]; shin = (mat[:, 1] * 128.0); emis = mat[:, 3:4]
    a = alb_tex.reshape(-1, 3); texel = torch.where((tp["mode"][tc] > 0)[:, None], a / rgba.clamp(min=1e-4), torch.ones_like(a))
    Dn = emis.expand(-1, 3).clone() + env["nolight_ambient"]; Sn = torch.zeros_like(Dn); passes = []; vis_all = []; names = []
    for li in L:
        if li["head"]:
            Lv = (-Twc[:3, 2]).to(f32)[None].expand(X.shape[0], 3); att = 1.0
        elif li["directional"]:
            Lv = (-li["dir"]).to(f32)[None].expand(X.shape[0], 3); att = 1.0
        else:
            d = (li["pos"] - X); dist = d.norm(dim=1); Lv = (d / dist[:, None]).to(f32); dist = dist.to(f32)
            att = 1.0 / (li["att"][0] + li["att"][1] * dist + li["att"][2] * dist * dist)
            if li["cutoff"] < 180.0:
                ca = -(Lv * li["dir"].to(f32)).sum(1)
                att = att * torch.where(ca >= math.cos(math.radians(li["cutoff"])), ca.clamp(min=0) ** li["exponent"], torch.zeros_like(ca))
            att = att[:, None]
        ndl = (n * Lv).sum(1).clamp(min=0); hv = torch.nn.functional.normalize(Lv + view, dim=1); ndh = (n * hv).sum(1).clamp(min=0)
        sp = torch.where(ndl > 0, ndh ** shin, torch.zeros_like(ndh))
        Dl = att * (li["amb"][None] + ndl[:, None] * li["dif"][None]); Sl = att * sp[:, None] * li["spec"][None] * spec_m
        if li["castshadow"] and shadow:
            v = shadow_vis(RT5, pk, poses, li, env, X, n, Lv, S) * hit; vis_all.append(v.view(H, W)); names.append(li["name"])
            passes.append((Dl * v[:, None], Sl * v[:, None]))
        else:
            Dn += Dl; Sn += Sl
    prim = (rgba * Dn + Sn).clamp(0, 1); dif = (rgba * Dn).clamp(0, 1); spc = Sn.clone()
    for Dl, Sl in passes:
        prim = prim + (rgba * Dl + Sl).clamp(0, 1); dif = dif + rgba * Dl; spc = spc + Sl
    hm = hit[:, None]
    return dict(lit=((prim * texel).clamp(0, 1) * hm).view(H, W, 3), diffuse=((dif * texel).clamp(0, 1) * hm).view(H, W, 3), specular=((spc * texel).clamp(0, 1) * hm).view(H, W, 3),
                vis=torch.stack(vis_all) if vis_all else torch.zeros((0, H, W), device=dev), shadow_lights=names)


def mat_buffers(tp, zt, H, W):
    """S2: (H,W,5) uint8 = specular, shininess, reflectance, emission, alpha (x255; emission clipped at 1); background 0."""
    zbuf, tid, o, hit = zt; tc = tid.clamp(min=0)
    m = torch.cat([tp["mat"][tc], tp["rgba"][tc, 3:4]], 1).clamp(0, 1) * hit[:, None]
    return (m * 255.0).add(0.5).to(torch.uint8).view(H, W, 5)


def flow_valid(flow, ent, ent_prev):
    """flow (H,W,2) = previous-frame pixel position minus current. valid = hit & lands inside the previous image & on the same entity there."""
    H, W = ent.shape; dev = flow.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    px = torch.round(xx + flow[..., 0]).long(); py = torch.round(yy + flow[..., 1]).long()
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    return (ent > 0) & inb & (ent_prev[py.clamp(0, H - 1), px.clamp(0, W - 1)] == ent)


def warp_prev(prev_rgb, flow):
    """bilinear backward warp of the previous image (H,W,3) float by flow -> estimate of the current image."""
    H, W = flow.shape[:2]; dev = flow.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    gx = (xx + 0.5 + flow[..., 0]) / W * 2 - 1; gy = (yy + 0.5 + flow[..., 1]) / H * 2 - 1
    return torch.nn.functional.grid_sample(prev_rgb.permute(2, 0, 1)[None].float(), torch.stack([gx, gy], -1)[None].float(), mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
