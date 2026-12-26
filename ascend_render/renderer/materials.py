"""Deferred lighting, perspective UVs, bilinear sampling and shadow mapping on Ascend."""

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .strip import dev
from .texture import Pyramid


def dot(a, b):
    return (a * b).sum(1, True)


def unit(x):
    return x * torch.rsqrt(dot(x, x).clamp_min(1e-14))


def vec(x):
    return dev(np.float32(x))


def to_world(cam, s):
    p = torch.arange(s, device=cam.device, dtype=torch.float32) - (0.5 * s - 0.5)
    c = cam[:, None, None]
    ray = (
        c[..., 9:12]
        + (p[None, None, :, None] * c[..., 3:6] - p[None, :, None, None] * c[..., 6:9]) / c[..., 12:]
    )
    return c[..., :3].permute(0, 3, 1, 2), ray.permute(0, 3, 1, 2).contiguous()


def points(rays, z):
    eye, ray, view = rays
    return eye + ray * z.clamp_max(1600), view


@triton.jit
def _tangent(P, i, D: tl.constexpr, A: tl.constexpr):
    x = tl.load(P + i)
    y = tl.load(P + i + A)
    z = tl.load(P + i + 2 * A)
    ax = tl.load(P + i + D) - x
    ay = tl.load(P + i + A + D) - y
    az = tl.load(P + i + 2 * A + D) - z
    bx = x - tl.load(P + i - D)
    by = y - tl.load(P + i + A - D)
    bz = z - tl.load(P + i + 2 * A - D)
    near = ax * ax + ay * ay + az * az < bx * bx + by * by + bz * bz
    return tl.where(near, ax, bx), tl.where(near, ay, by), tl.where(near, az, bz)


@triton.jit
def _normals(P, FG, ROOM, V, SLOT, N, S: tl.constexpr, B: tl.constexpr):
    # Use the shorter difference at depth discontinuities, then select interpolated robot normals.
    row = tl.program_id(0)
    view = row // S
    a: tl.constexpr = S * S
    w: tl.constexpr = S + 2
    off = tl.arange(0, B)
    x = off
    if B != S:
        x = tl.minimum(off, S - 1)
    i = (view * 3 * w + row % S + 1) * w + 1 + x
    ax, ay, az = _tangent(P, i, 1, w * w)
    bx, by, bz = _tangent(P, i, -w, w * w)
    f = (view * 3 * S + row) * S + x
    n = (view * 2 * S + row) * S + x
    arm = tl.load(FG + f + 3 * a) < tl.load(ROOM + f + 3 * a)
    nx = tl.where(arm, tl.load(FG + f) - 4.0 * tl.load(SLOT + row * S + x), ay * bz - az * by)
    ny = tl.where(arm, tl.load(FG + f + a), az * bx - ax * bz)
    nz = tl.where(arm, tl.load(FG + f + 2 * a), ax * by - ay * bx)
    facing = nx * tl.load(V + n) + ny * tl.load(V + n + a) + nz * tl.load(V + n + 2 * a)
    inv = tl.where(facing < 0.0, -1.0, 1.0) / tl.sqrt(tl.maximum(1.0e-14, nx * nx + ny * ny + nz * nz))
    index = (view * 2 * S + row) * S + off
    tl.store(N + index, nx * inv, off < S)
    tl.store(N + index + a, ny * inv, off < S)
    tl.store(N + index + 2 * a, nz * inv, off < S)


def normal(P, fg, room, V, slot):
    s = P.shape[-1]
    pad = F.pad(P, (1, 1, 1, 1), mode="replicate").contiguous()
    n = torch.empty_like(P, memory_format=torch.contiguous_format)
    _normals[(len(P) * s,)](
        pad,
        fg.contiguous(),
        room.contiguous(),
        V.contiguous(),
        slot.contiguous(),
        n,
        s,
        triton.next_power_of_2(s),
    )
    return n


@triton.jit
def _occlusion(X, Y, S: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    w: tl.constexpr = S + 48
    idx = tl.arange(0, B)
    if B != S:
        idx = tl.minimum(idx, S - 1)
    at = ((row // S) * w + row % S + 24) * w + idx + 24
    z = tl.load(X + at)
    a = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(3):
        r = 3 if k == 0 else 10 if k == 1 else 24
        for j in tl.static_range(4):
            off = r * (1 if j == 0 else w if j == 1 else w + 1 if j == 2 else w - 1)
            dl = z - tl.load(X + at - off)
            dr = z - tl.load(X + at + off)
            u = tl.minimum(1.0, tl.maximum(0.0, (dl + dr - 0.18) * (1.0 / (0.5 + r * 0.15))))
            v = tl.minimum(1.0, tl.maximum(0.0, 1.0 - tl.maximum(tl.abs(dl), tl.abs(dr)) * (1.0 / 35.0)))
            a += u * v
    tl.store(Y + row * S + tl.arange(0, B), a, tl.arange(0, B) < S)


def ambient(z):
    s = z.shape[-1]
    pad = F.pad(z, (24, 24, 24, 24), mode="replicate").contiguous()
    a = torch.empty(z.shape, device=z.device)
    _occlusion[(z.numel() // s,)](pad, a, s, triton.next_power_of_2(s))
    return 1 - F.avg_pool2d(a, 5, 1, 2) * 0.058


class Materials:
    def __init__(self, pages, texmap, palette, ids=None, mip=False):
        self.fills = None
        self.shadow_share = self.light_gain = 1.0
        self.palette = palette
        # One lookup for the visible surface, sharing roughness, metallic and UV mode.
        room = vec(texmap)
        self.pages = len(room)
        rough = torch.where(palette[:, :1] > 0.75, 0.31, 0.43)
        arm = torch.cat((rough, torch.zeros_like(palette[:, 1:]), palette.square() * 0.82), 1)
        self.params = torch.cat((F.pad(room, (0, 3)), arm))
        self.arm_count = len(palette)
        self.indexed = ids is not None
        if self.indexed:
            room_ids, arm_ids = ids
            table = np.int32(room_ids + arm_ids)
            indices = table[:, 0].copy()
            indices[len(room_ids) :] += self.pages
            meta = np.float32(table)
            meta[len(room_ids) :, 0] = 0
            self.params = torch.cat([self.params.index_select(0, dev(indices)), vec(meta)], 1)
            self.pages, self.arm_count = len(room_ids), len(arm_ids)
        self.pyramid = Pyramid(pages) if mip else None
        if mip:
            return
        self.size = 512
        s = self.size
        layers = [torch.zeros((s, s, 3), device="npu")]
        for p in pages:
            t = dev(p).permute(2, 0, 1)[None].float() / 255.0
            if t.shape[-1] >= s and t.shape[-2] >= s and t.shape[-1] == t.shape[-2] and t.shape[-1] % s == 0:
                t = F.avg_pool2d(t, t.shape[-1] // s)
            else:
                t = F.interpolate(t, size=(s, s), mode="bilinear", align_corners=False)
            layers.append(t[0].permute(1, 2, 0))
        tex = torch.stack(layers)
        # Store the four bilinear neighbours together, without altering interpolation.
        row = torch.cat((tex, tex.roll(-1, 2)), -1)
        self.table = torch.cat((row, row.roll(-1, 1)), -1).view(-1, 12)

    def sample(self, page, u, v):
        if self.pyramid is not None:
            return self.pyramid.sample(page, u, v)
        s = self.size
        x = (u - u.floor()) * s - 0.5
        y = (v - v.floor()) * s - 0.5
        ix = x.floor()
        iy = y.floor()
        fx = (x - ix)[:, None]
        fy = (y - iy)[:, None]
        base = page.int() * (s * s)

        i = torch.where(ix < 0, ix + s, ix).int()
        j = torch.where(iy < 0, iy + s, iy).int()
        ids = (base + j * s + i).reshape(-1)
        a, b, c, d = (
            self.table.index_select(0, ids)
            .reshape(*page.shape, 12)
            .permute(0, 3, 1, 2)
            .contiguous()
            .chunk(4, 1)
        )
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def shade(self, fg, room, rays, cam, shadow, shading_normal=None):
        hit = fg[:, 3:] < room[:, 3:]
        z = torch.minimum(fg[:, 3:], room[:, 3:])
        P, V = points(rays, z)
        page = room[:, 2].round().clamp(0, self.pages - 1)
        slot = (fg[:, 0] * 0.25).round().clamp(0, self.arm_count - 1)
        surface = torch.where(hit[:, 0], slot + self.pages, page)
        info = (
            self.params.index_select(0, surface.int().flatten())
            .view(*page.shape, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        rough, metal, kind, color = info[:, :6].split((1, 1, 1, 3), 1)
        if self.indexed:
            page = info[:, 6]
        top = kind[:, 0] == 1
        wall = kind[:, 0] == 2
        u = torch.where(top | wall, P[:, 1] * 0.014, room[:, 0])
        v = torch.where(top, -P[:, 0] * 0.014, room[:, 1])
        v = torch.where(wall, -P[:, 2] * 0.014, v)
        tex = self.sample(page, u, v).square()
        base = torch.where(hit, color, tex)
        rough = rough.clamp(0.24, 0.95)
        N = (
            normal(P, fg, room, V, slot)
            if shading_normal is None
            else unit(torch.where(dot(shading_normal, V) < 0, -shading_normal, shading_normal))
        )
        vis, dist, fx, fy = visibility(P, cam, shadow, self.fills) if shadow is not None else (None,) * 4
        ao = ambient(z.clamp_max(1600.0))
        rgb = torch.empty_like(P, memory_format=torch.contiguous_format)
        _brdf[(z.numel() // 256,)](
            P.contiguous(),
            N.contiguous(),
            V.contiguous(),
            base.contiguous(),
            rough.contiguous(),
            metal.contiguous(),
            vis,
            dist,
            fx,
            fy,
            ao.contiguous(),
            rgb,
            cam,
            self.sky,
            self.fills,
            z.shape[-1] ** 2,
            z.numel(),
            self.shadow_share,
            self.light_gain,
        )
        if self.indexed:
            return rgb, z[:, 0] * 0.01, info[:, 7]
        return rgb, z[:, 0] * 0.01


def lamp_cam(m, d, size):
    # A scene may provide a fixed key light instead of inferring it from a camera pair.
    key = next((i for i in range(m.nlight) if m.light(i).name == "ascend_key"), None)
    share = gain = 1.0
    fills = None
    if key is not None:
        # The ambient part of the authored light is not occluded by the shadow map.
        direct = float(m.light_diffuse[key].sum())
        fill = float(m.light_ambient[key].sum())
        gain = (direct + fill) / 3.0
        share = direct / max(direct + fill, 1e-8)
        # Only explicitly paired, fixed fill lights and a horizontal, world-aligned
        # worktop opt in. Pack two (xyz, gain) lights, top center and half-extents in cm.
        lights = {m.light(i).name: i for i in range(m.nlight)}
        pair = [lights.get("ascend_fill_" + s) for s in ("left", "right")]
        table = next((g for g in range(m.ngeom) if m.geom(g).name == "ascend_worktop"), None)
        if None not in pair and table is not None:
            target = d.geom_xpos[table] * [-100, 100, 100]
            target[2] += 100 * m.geom_size[table, 2]
            width = 200 * max(m.geom_size[table, :2]) + 20
            pos = d.light_xpos[pair] * [-100, 100, 100]
            fills = vec(
                np.r_[np.c_[pos, m.light_diffuse[pair].mean(1)].ravel(), target, 100 * m.geom_size[table, :2]]
            )
        c = d.light_xpos[key] * [-100, 100, 100]
        f = d.light_xdir[key] * [-1, 1, 1]
    else:
        ids = [m.camera("robot0_agentview_" + side).id for side in ("left", "right")]
        eyes = d.cam_xpos[ids] * [-100, 100, 100]
        side = eyes[1] - eyes[0]
        side /= np.linalg.norm(side)
        front = np.cross(side, [0.0, 0.0, 1.0])
        c = eyes.mean(0) + side * 61 + front * 12
        c[2] = 216
        f = eyes.mean(0) + front * 100 - c
        f[2] = 110 - c[2]
    f /= np.linalg.norm(f)
    up = [0, 0, 1] if abs(f[2]) < 0.99999 else [0, 1, 0]
    r = np.cross(up, f)
    r /= np.linalg.norm(r)
    # Narrow the distant key's field to the worktop plus a 10 cm margin.
    focal = size * np.linalg.norm(c - target) / width if fills is not None else size * 0.50
    return vec(np.r_[c, r, np.cross(f, r), f, focal][None]), share, gain, fills


@triton.jit
def _project_light(P, CAM, FILLS, IDX, DIST, FX, FY, S: tl.constexpr, AREA: tl.constexpr):
    # Project each camera sample once. Store fractional coordinates in FP32.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    j = i + ((tl.program_id(0) * 256) // AREA) * (2 * AREA)
    a = tl.load(P + j) - tl.load(CAM)
    b = tl.load(P + j + AREA) - tl.load(CAM + 1)
    c = tl.load(P + j + 2 * AREA) - tl.load(CAM + 2)
    d = a * tl.load(CAM + 9) + b * tl.load(CAM + 10) + c * tl.load(CAM + 11)
    scale = tl.load(CAM + 12) / tl.maximum(1.0, d)
    x = S * 0.5 + scale * (a * tl.load(CAM + 3) + b * tl.load(CAM + 4) + c * tl.load(CAM + 5))
    y = S * 0.5 - scale * (a * tl.load(CAM + 6) + b * tl.load(CAM + 7) + c * tl.load(CAM + 8))
    valid = (x > 2.0) & (x < S - 3.0) & (y > 2.0) & (y < S - 3.0) & (d > 1.0)
    x = tl.minimum(S - 3.0, tl.maximum(2.0, x))
    y = tl.minimum(S - 3.0, tl.maximum(2.0, y))
    ix = x.to(tl.int32)
    iy = y.to(tl.int32)
    index = iy * S + ix
    if FILLS is not None:
        # The second map contains visibility on the horizontal receiver, not depth.
        table = tl.abs(tl.load(P + j + 2 * AREA) - tl.load(FILLS + 10)) < 0.025
        table = table & (tl.abs(tl.load(P + j) - tl.load(FILLS + 8)) <= tl.load(FILLS + 11))
        table = table & (tl.abs(tl.load(P + j + AREA) - tl.load(FILLS + 9)) <= tl.load(FILLS + 12))
        d = tl.where(table, 0.0, d)  # zero marks prefiltered visibility for the BRDF
        index = tl.where(table, index + S * S, index)
    tl.store(IDX + i, index)
    tl.store(DIST + i, tl.where(valid, d, -1.0))
    tl.store(FX + i, x - ix.to(tl.float32))
    tl.store(FY + i, y - iy.to(tl.float32))


def worktop_visibility(cam, z, height):
    """Filter occlusion in light space. Penumbra grows with caster height (cm)."""
    _, ray = to_world(cam[None], z.shape[0])
    gap = (cam[2] - height) + ray[0, 2] * z
    # Blend continuously between contact, middle and distant casters.
    blocked = ((gap - 0.25) / 0.65).clamp(0, 1)
    middle = ((gap - 2) / 8).clamp(0, 1)
    far = ((gap - 10) / 18).clamp(0, 1)

    def tent(mask, size):
        a = F.avg_pool2d(mask[None, None], size, 1, size // 2)
        return F.avg_pool2d(a, size, 1, size // 2)[0, 0]

    occlusion = blocked - middle + tent(middle - far, 3) + tent(far, 5)
    # Counteract highlight compression so the transition stays visible on white.
    return (1 - occlusion.clamp(0, 1)).square()


def visibility(P, cam, z, fills):
    s = z.shape[1]
    count = P.numel() // 3
    idx = torch.empty(count, device=P.device, dtype=torch.int32)
    dist, fx, fy = torch.empty((3, count), device=P.device).unbind()
    _project_light[(count // 256,)](P.contiguous(), cam, fills, idx, dist, fx, fy, s, P.shape[-1] ** 2)
    # Fetch all nine depths together. Texel centers are at i + 0.5.
    if fills is not None:
        z = torch.cat((z, worktop_visibility(cam, z, fills[10])), 0)
    # The projection margin excludes taps across the seam between maps.
    pad = F.pad(z, (1, 1, 1, 1))
    pcf = torch.stack([pad[y : y + z.shape[0], x : x + s] for y in range(3) for x in range(3)], -1)
    hits = pcf.view(-1, 9).index_select(0, idx).T.contiguous()
    return hits, dist, fx, fy


@triton.jit
def _brdf(
    P,
    N,
    V,
    BASE,
    ROUGH,
    METAL,
    VIS,
    DIST,
    FX,
    FY,
    AO,
    OUT,
    CAM,
    SKY,
    FILLS,
    AREA: tl.constexpr,
    PIX: tl.constexpr,
    SHADOW_SHARE: tl.constexpr,
    LIGHT_GAIN: tl.constexpr,
):
    # One contiguous block within a camera. Color planes share geometry and shadow.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    j = i + ((tl.program_id(0) * 256) // AREA) * (2 * AREA)
    x = tl.load(CAM) - tl.load(P + j)
    y = tl.load(CAM + 1) - tl.load(P + j + AREA)
    z = tl.load(CAM + 2) - tl.load(P + j + 2 * AREA)
    inv = 1.0 / tl.sqrt(x * x + y * y + z * z + 1.0e-10)
    x = x * inv
    y = y * inv
    z = z * inv
    nx = tl.load(N + j)
    ny = tl.load(N + j + AREA)
    nz = tl.load(N + j + 2 * AREA)
    vx = tl.load(V + j)
    vy = tl.load(V + j + AREA)
    vz = tl.load(V + j + 2 * AREA)
    if FILLS is not None:
        x = -tl.load(CAM + 9)
        y = -tl.load(CAM + 10)
        z = -tl.load(CAM + 11)
        bounce = tl.full((256,), 0.0, tl.float32)
        for offset in tl.static_range(0, 8, 4):
            dx = tl.load(FILLS + offset) - tl.load(P + j)
            dy = tl.load(FILLS + offset + 1) - tl.load(P + j + AREA)
            dz = tl.load(FILLS + offset + 2) - tl.load(P + j + 2 * AREA)
            d2 = tl.maximum(100.0, dx * dx + dy * dy + dz * dz)
            cos = tl.maximum(0.0, nx * dx + ny * dy + nz * dz) / tl.sqrt(d2)
            bounce += tl.load(FILLS + offset + 3) * cos * (4300.0 / d2)
        # White work surfaces return light to nearby upright faces.
        edge_x = tl.load(FILLS + 11) - tl.abs(tl.load(P + j) - tl.load(FILLS + 8))
        edge_y = tl.load(FILLS + 12) - tl.abs(tl.load(P + j + AREA) - tl.load(FILLS + 9))
        cover = tl.minimum(1.0, tl.maximum(0.0, tl.minimum(edge_x, edge_y) / 8.0))
        height = tl.abs(tl.load(P + j + 2 * AREA) - tl.load(FILLS + 10))
        bounce += 0.20 * cover * (1.0 - tl.abs(nz)) * tl.maximum(0.0, 1.0 - height / 24.0)
    nv = tl.minimum(1.0, tl.maximum(0.01, nx * vx + ny * vy + nz * vz))
    nl = tl.minimum(1.0, tl.maximum(0.0, nx * x + ny * y + nz * z))
    vh = tl.sqrt(tl.maximum(0.00001, 0.5 + 0.5 * (vx * x + vy * y + vz * z)))
    nh = tl.minimum(1.0, (nv + nl) / (2.0 * vh))
    r = tl.load(ROUGH + i)
    m = tl.load(METAL + i)
    ao = tl.load(AO + i)
    if VIS is None:
        v = 1.0
    else:
        dist = tl.load(DIST + i)
        bias = 1.25 + dist * (2.85 / 256.0) * tl.sqrt(tl.maximum(0.0, 1.0 - nl * nl)) / tl.maximum(0.18, nl)
        if FILLS is not None:
            bias = 0.38 + dist / tl.load(CAM + 12) * tl.sqrt(tl.maximum(0.0, 1.0 - nl * nl)) / tl.maximum(
                0.18, nl
            )
        v = tl.full((256,), 0.0, tl.float32)
        fx = tl.load(FX + i)
        fy = tl.load(FY + i)
        # Separable quadratic B-spline weights give continuous values and first derivatives.
        left = 0.5 * (1.0 - fx) * (1.0 - fx)
        right = 0.5 * fx * fx
        top = 0.5 * (1.0 - fy) * (1.0 - fy)
        bottom = 0.5 * fy * fy
        for tap in tl.static_range(9):
            wx = left if tap % 3 == 0 else right if tap % 3 == 2 else 1.0 - left - right
            wy = top if tap // 3 == 0 else bottom if tap // 3 == 2 else 1.0 - top - bottom
            sample = tl.load(VIS + tap * PIX + i)
            delta = sample - dist + bias
            q = tl.minimum(1.0, tl.maximum(0.0, delta * 0.55 + 0.5))
            weight = q * q * (3.0 - 2.0 * q)
            if FILLS is not None:
                weight = tl.where(dist == 0.0, sample, weight)
            v += weight * wx * wy
        v = tl.where(dist < 0.0, 1.0, v)
        if SHADOW_SHARE < 1.0 and FILLS is None:
            v = 1.0 - SHADOW_SHARE * (1.0 - v)
    k = (r + 1.0) * (r + 1.0) * 0.125
    a2 = r * r * r * r
    d = 1.0 + (a2 - 1.0) * nh * nh
    ggx = a2 / (4.0 * d * d * (nv * (1.0 - k) + k) * (nl * (1.0 - k) + k))
    rx = 2.0 * nv * nx - vx
    ry = 2.0 * nv * ny - vy
    rz = 2.0 * nv * nz - vz
    window = tl.maximum(0.0, rx * tl.load(SKY) + ry * tl.load(SKY + 1) + rz * tl.load(SKY + 2))
    w3 = window * window * window
    reflection = (1.0 - 0.75 * r) * (0.225 + 0.185 * rz + 2.35 * w3 * w3 * w3 * w3)
    h = 1.0 - vh
    grazing = 1.0 - nv
    for ch in tl.static_range(3):
        cool = 0.87 if ch == 0 else 0.94 if ch == 1 else 1.06
        warm = 1.075 if ch == 0 else 1.0 if ch == 1 else 0.915
        b = tl.load(BASE + j + ch * AREA)
        f0 = 0.042 + (b - 0.042) * m
        f = f0 + (1.0 - f0) * h * h * h * h * h
        direct = ((1.0 - m) * (1.0 - f) * b + ggx * f) * nl * v
        env = (f0 + (1.0 - f0) * grazing * grazing * grazing * grazing * grazing) * reflection
        fill = b * (1.0 - m) * (0.232 + 0.14 * nv + 0.115 * tl.maximum(nz, 0.0))
        if FILLS is not None:
            diffuse = b * (1.0 - m) * ((1.0 - SHADOW_SHARE) * LIGHT_GAIN + bounce)
            key = ((1.0 - m) * b + 0.18 * ggx * f) * nl * v * SHADOW_SHARE * LIGHT_GAIN
            light = ao * (diffuse + key + 0.22 * env)
            light *= 1.035 if ch == 2 else 1.0
            # Soft shoulder preserves detail on white plastic and the tabletop.
            excess = tl.maximum(light - 0.84, 0.0)
            mapped = tl.minimum(light, 0.84) + 0.16 * excess / (excess + 0.085)
        else:
            light = ao * (cool * (fill + env) + 0.94 * warm * direct)
            if LIGHT_GAIN != 1.0:
                light = light * LIGHT_GAIN
            mapped = light / (1.0 + 0.195 * light + 0.105 * light * light)
        tl.store(OUT + j + ch * AREA, tl.minimum(1.0, tl.maximum(0.0, mapped)))
