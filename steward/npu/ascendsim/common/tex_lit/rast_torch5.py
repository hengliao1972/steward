"""PyTorch 版低模光栅（CPU/GPU 同一份代码），对照 rast_numba7.py。
rast_torch5 = rast_torch4 + 两处改动。新文件，rast_torch4.py 不动。
  1. clip_near 向量化：跨近平面的三角形不再用 Python 循环逐个裁，改成一次张量运算（算式、顶点顺序、输出顺序都和旧循环相同）。
  2. render / flow_from_prev 加 dtype 参数：默认 torch.float64（与 rast_torch4 相同）；可选 torch.float32。
     传进来的 V / poses / Twc / corner_n 会转成 dtype（已经是该类型就不复制）；返回的 depth / normal / zbuf 也是该类型。
     float32 时两个极小常数 1e-300 换成 1e-30（float32 里 1e-300 会变成 0）。
     A255（反照率取整到 0..255）不论 dtype 都在 float64 里算再转：float32 里 0.9*255 会正好落在 229.5 上、取整成 230，
     整面墙的 shade 会和 float64 差 1 级。
以下是 rast_torch4 的原说明：
rast_torch4 = rast_torch2 + 新版 shade。新文件，rast_torch.py / rast_torch2.py 不动。只改 shade：
  corner_n=(T,3,3)   给了就做平滑着色：三个角的法线（物体局部坐标，shade_prep.corner_normals 出）按重心坐标插值，
                     重心坐标在相机系三维里求（同 rast_numba7），光方向转到每个物体的局部坐标；不给就是面法线（同 rast_torch2）。
  shade_albedo=(T,3) shade 用的反照率（每实体平均色 / 垫底后的部件色，shade_prep.shade_albedo 出）；不给就用 tri_albedo。
  “法线”“反照率”通道不受这两个参数影响。
以下是 rast_torch2 的原说明：
rast_torch2 = rast_torch + 明暗通道 shade。新文件，rast_torch.py 不动。改动：
  1. shade = albedo × Lambert，uint8 RGB，背景 0，口径同 rast_numba5 / prep_clips_v2 的 cs：
       s = AMBIENT + DIFFUSE * |n · L|（L 固定在 OpenCV 相机系，取绝对值不用翻法线）
       shade = floor(clip(A255 * s, 0, 255) + 0.5)，A255 = round(clip(albedo, 0, 1) * 255)
     每三角形算一次，再按三角形编号取。
  2. 反照率可以给每三角形的（tri_albedo=(T,3)，hyb / col 包），不给就用每物体的 albedo[tri_obj]。
  3. 深度相同的像素（共面重叠）取编号最小的三角形，和 numba 版一致（原版这里结果不固定）。
  4. cull 参数（同 numba 版：area * cull > 0 的三角形不画；腕部相机用 1.0）。
  render() 返回 depth, normal, seg, albedo, shade, zt。
做法：每个三角形取屏幕包围框，展开成 (三角形, 像素) 对，全部向量化算重心坐标和深度，
用 scatter_reduce(amin) 做 z-buffer，再用“深度等于最小值”找回三角形编号。跨近平面的三角形先裁剪。
用法：python rast_torch.py pack.npz cpu|cuda [threads]
"""
import sys, time
import numpy as np
import torch

LIGHT_CV = np.array([-0.3, -0.6, -0.74], np.float32)   # 与 prep_clips_v2.LIGHT 相同
LIGHT_CV = (LIGHT_CV / np.linalg.norm(LIGHT_CV)).astype(np.float64)
AMBIENT, DIFFUSE = 0.3, 0.7


def clip_near(Vc, F, near):
    """返回 (A,B,C,tid)：相机系三角形顶点，跨近平面的已裁剪。向量化版，结果与 rast_torch4.clip_near 相同。
    每个跨近平面的三角形按 a, q_ab, b, q_bc, c, q_ca 排 6 个候选点（q_xy = 边 x→y 与近平面的交点），
    保留“在前面的顶点”和“两端一前一后的边的交点”，按原顺序压紧得到 3 个点（1 个顶点在前）或 4 个点（2 个顶点在前），
    再以第 0 个点为扇心出 1 个或 2 个三角形。属性都靠 tid（原三角形编号）去查，裁出来的三角形沿用原编号。"""
    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    ia, ib, ic = a[:, 2] >= near, b[:, 2] >= near, c[:, 2] >= near
    allin = ia & ib & ic
    cross = ~allin & (ia | ib | ic)
    tid = torch.arange(F.shape[0], device=Vc.device)
    ci = torch.nonzero(cross).flatten()
    M = ci.numel()
    if M == 0:
        return a[allin], b[allin], c[allin], tid[allin]
    P0 = torch.stack([a[ci], b[ci], c[ci]], 1)                    # (M,3,3) 每条边的起点
    P1 = P0.roll(-1, 1)                                           # 每条边的终点
    inn = torch.stack([ia[ci], ib[ci], ic[ci]], 1)                # (M,3) 起点是否在前面
    xed = inn != inn.roll(-1, 1)                                  # 这条边是否跨近平面
    s = (near - P0[:, :, 2]) / (P1[:, :, 2] - P0[:, :, 2])        # 不跨的边这里可能是 inf/nan，后面不会被选中
    Q = P0 + s[:, :, None] * (P1 - P0)
    Q[:, :, 2] = near
    cand = torch.stack([P0, Q], 2).reshape(M, 6, 3)               # a, q_ab, b, q_bc, c, q_ca
    val = torch.stack([inn, xed], 2).reshape(M, 6)
    order = torch.argsort((~val).to(torch.int8), dim=1, stable=True)[:, :4]
    pts = torch.gather(cand, 1, order[:, :, None].expand(-1, -1, 3))   # (M,4,3)；只有 3 个有效点时第 4 个不用
    two = val.sum(1) == 4                                         # 2 个顶点在前 → 四边形 → 2 个三角形
    keep = torch.stack([torch.ones_like(two), two], 1).reshape(-1)
    nA = torch.stack([pts[:, 0], pts[:, 0]], 1).reshape(-1, 3)[keep]
    nB = torch.stack([pts[:, 1], pts[:, 2]], 1).reshape(-1, 3)[keep]
    nC = torch.stack([pts[:, 2], pts[:, 3]], 1).reshape(-1, 3)[keep]
    nT = ci.repeat_interleave(2)[keep]
    return torch.cat([a[allin], nA]), torch.cat([b[allin], nB]), torch.cat([c[allin], nC]), torch.cat([tid[allin], nT])


@torch.no_grad()
def render(V, vobj, F, tri_obj, obj_inst, albedo, poses, Twc, K, H, W, near, tri_albedo=None, cull=0.0,
           light=None, ambient=AMBIENT, diffuse=DIFFUSE, corner_n=None, shade_albedo=None, dtype=torch.float64):
    fx, fy, cx, cy = K
    V, poses, Twc = V.to(dtype), poses.to(dtype), Twc.to(dtype)
    if corner_n is not None:
        corner_n = corner_n.to(dtype)
    tiny = 1e-300 if dtype == torch.float64 else 1e-30
    Rwc, twc = Twc[:3, :3], Twc[:3, 3]
    P = poses[vobj]                                   # (Nv,4,4)
    Vw = torch.einsum("nij,nj->ni", P[:, :3, :3], V) + P[:, :3, 3]
    Vc = (Vw - twc) @ Rwc                              # R^T (X - t)
    A, B, C, T = clip_near(Vc, F, near)
    ua, va = fx * A[:, 0] / A[:, 2] + cx, fy * A[:, 1] / A[:, 2] + cy
    ub, vb = fx * B[:, 0] / B[:, 2] + cx, fy * B[:, 1] / B[:, 2] + cy
    uc, vc = fx * C[:, 0] / C[:, 2] + cx, fy * C[:, 1] / C[:, 2] + cy
    area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
    xs = torch.clamp(torch.ceil(torch.minimum(ua, torch.minimum(ub, uc)) - 0.5), min=0).long()
    xe = torch.clamp(torch.floor(torch.maximum(ua, torch.maximum(ub, uc)) - 0.5), max=W - 1).long()
    ys = torch.clamp(torch.ceil(torch.minimum(va, torch.minimum(vb, vc)) - 0.5), min=0).long()
    ye = torch.clamp(torch.floor(torch.maximum(va, torch.maximum(vb, vc)) - 0.5), max=H - 1).long()
    bw, bh = xe - xs + 1, ye - ys + 1
    ok = (area != 0) & (bw > 0) & (bh > 0)
    if cull != 0.0:
        ok = ok & ~(area * cull > 0)
    idx = torch.nonzero(ok).flatten()
    bw, bh, xs, ys = bw[idx], bh[idx], xs[idx], ys[idx]
    cnt = bw * bh
    tri = torch.repeat_interleave(torch.arange(idx.numel(), device=V.device), cnt)
    off = torch.cumsum(cnt, 0) - cnt
    loc = torch.arange(int(cnt.sum()), device=V.device) - off[tri]
    w_ = bw[tri]
    x = xs[tri] + loc % w_
    y = ys[tri] + loc // w_
    g = idx[tri]
    px, py = x.to(V.dtype) + 0.5, y.to(V.dtype) + 0.5
    inv = 1.0 / area[g]
    w0 = ((ub[g] - px) * (vc[g] - py) - (uc[g] - px) * (vb[g] - py)) * inv
    w1 = ((uc[g] - px) * (va[g] - py) - (ua[g] - px) * (vc[g] - py)) * inv
    w2 = 1.0 - w0 - w1
    m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    g, w0, w1, w2 = g[m], w0[m], w1[m], w2[m]
    pix = (y[m] * W + x[m])
    z = 1.0 / (w0 / A[g, 2] + w1 / B[g, 2] + w2 / C[g, 2])
    zbuf = torch.full((H * W,), float("inf"), device=V.device, dtype=V.dtype)
    zbuf = zbuf.scatter_reduce(0, pix, z, "amin", include_self=True)
    win = z == zbuf[pix]
    big = F.shape[0]
    tid = torch.full((H * W,), big, device=V.device, dtype=torch.long)
    tid = tid.scatter_reduce(0, pix[win], T[g[win]], "amin", include_self=True)   # 深度并列取编号最小的三角形（同 numba）
    hit = tid < big
    tid = torch.where(hit, tid, torch.full_like(tid, -1))
    depth = torch.where(hit, zbuf, torch.zeros_like(zbuf)).view(H, W)
    tc = tid.clamp(min=0)
    o = tri_obj[tc]
    seg = torch.where(hit, obj_inst[o], torch.full_like(tid, -1)).view(H, W)
    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    N = torch.nn.functional.normalize(torch.cross(b - a, c - a, dim=1), dim=1)
    normal = (N[tc] * hit[:, None]).view(H, W, 3)
    ta = albedo[tri_obj] if tri_albedo is None else tri_albedo                  # (T,3) 0..1
    alb = (ta[tc] * hit[:, None]).view(H, W, 3)
    L = torch.as_tensor(LIGHT_CV if light is None else np.asarray(light, np.float64) / np.linalg.norm(light), device=V.device, dtype=N.dtype)
    sa = ta if shade_albedo is None else shade_albedo
    A255 = torch.round(sa.clamp(0, 1).to(torch.float64) * 255).to(N.dtype)                         # (T,3)
    if corner_n is None:
        s = ambient + diffuse * (N[:, 0] * L[0] + N[:, 1] * L[1] + N[:, 2] * L[2]).abs()
        S = (A255 * s[:, None]).clamp(max=255.0).add(0.5).to(torch.uint8)       # (T,3)
        shade = (S[tc] * hit[:, None]).view(H, W, 3)
    else:
        yy, xx = torch.meshgrid(torch.arange(H, device=V.device), torch.arange(W, device=V.device), indexing="ij")
        zz = torch.where(hit, zbuf, torch.ones_like(zbuf))
        qx = (xx.reshape(-1).to(V.dtype) + 0.5 - cx) / fx * zz
        qy = (yy.reshape(-1).to(V.dtype) + 0.5 - cy) / fy * zz
        Ft = F[tc]
        pa, pb, pc = Vc[Ft[:, 0]], Vc[Ft[:, 1]], Vc[Ft[:, 2]]
        e0x, e0y, e0z = pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1], pb[:, 2] - pa[:, 2]
        e1x, e1y, e1z = pc[:, 0] - pa[:, 0], pc[:, 1] - pa[:, 1], pc[:, 2] - pa[:, 2]
        e2x, e2y, e2z = qx - pa[:, 0], qy - pa[:, 1], zz - pa[:, 2]
        d00 = e0x * e0x + e0y * e0y + e0z * e0z
        d01 = e0x * e1x + e0y * e1y + e0z * e1z
        d11 = e1x * e1x + e1y * e1y + e1z * e1z
        d20 = e2x * e0x + e2y * e0y + e2z * e0z
        d21 = e2x * e1x + e2y * e1y + e2z * e1z
        den = d00 * d11 - d01 * d01
        good = den > tiny
        dens = torch.where(good, den, torch.ones_like(den))
        third = torch.full_like(den, 1.0 / 3.0)
        w1 = torch.where(good, ((d11 * d20 - d01 * d21) / dens).clamp(0.0, 1.0), third)
        w2 = torch.where(good, ((d00 * d21 - d01 * d20) / dens).clamp(0.0, 1.0), third)
        w0 = torch.where(good, (1.0 - w1 - w2).clamp(0.0, 1.0), third)
        cn = corner_n[tc]                                                        # (HW,3,3) 局部坐标
        nx = w0 * cn[:, 0, 0] + w1 * cn[:, 1, 0] + w2 * cn[:, 2, 0]
        ny = w0 * cn[:, 0, 1] + w1 * cn[:, 1, 1] + w2 * cn[:, 2, 1]
        nz = w0 * cn[:, 0, 2] + w1 * cn[:, 1, 2] + w2 * cn[:, 2, 2]
        nl = torch.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
        Lw = Rwc @ L                                                             # 光方向：相机系 → 世界
        Lo = torch.einsum("oji,j->oi", poses[:, :3, :3], Lw)                     # → 每个物体的局部坐标
        Lo = Lo / (Lo.norm(dim=1, keepdim=True) + tiny)
        lo = Lo[o]
        sv = ambient + diffuse * ((nx * lo[:, 0] + ny * lo[:, 1] + nz * lo[:, 2]) / nl).abs()
        flat = (corner_n - corner_n[:, :1]).abs().amax(dim=(1, 2)) < 1e-9          # 三个角法线相同的三角形整片一个值（同 rast_numba7）
        lt = Lo[tri_obj]
        sf = ambient + diffuse * (corner_n[:, 0, 0] * lt[:, 0] + corner_n[:, 0, 1] * lt[:, 1] + corner_n[:, 0, 2] * lt[:, 2]).abs()
        sv = torch.where(flat[tc], sf[tc], sv)
        shade = ((A255[tc] * sv[:, None]).clamp(max=255.0).add(0.5).to(torch.uint8) * hit[:, None]).view(H, W, 3)
    return depth, normal, seg, alb, shade, (zbuf, tid, o, hit)


@torch.no_grad()
def flow_from_prev(zt, K, H, W, poses, pposes, Twc, pTwc):
    zbuf, tid, o, hit = zt
    fx, fy, cx, cy = K
    dev, dt = zbuf.device, zbuf.dtype
    poses, pposes, Twc, pTwc = poses.to(dt), pposes.to(dt), Twc.to(dt), pTwc.to(dt)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    px, py = xx.reshape(-1).to(dt) + 0.5, yy.reshape(-1).to(dt) + 0.5
    z = torch.where(hit, zbuf, torch.ones_like(zbuf))
    Pc = torch.stack([(px - cx) / fx * z, (py - cy) / fy * z, z], 1)
    X = Pc @ Twc[:3, :3].T + Twc[:3, 3]
    Po, Qo = poses[o], pposes[o]
    L = torch.einsum("nji,nj->ni", Po[:, :3, :3], X - Po[:, :3, 3])
    Xp = torch.einsum("nij,nj->ni", Qo[:, :3, :3], L) + Qo[:, :3, 3]
    Cc = (Xp - pTwc[:3, 3]) @ pTwc[:3, :3]
    cz = Cc[:, 2].clamp(min=1e-4)
    fl = torch.stack([fx * Cc[:, 0] / cz + cx - px, fy * Cc[:, 1] / cz + cy - py], 1) * hit[:, None]
    return fl.view(H, W, 2)
