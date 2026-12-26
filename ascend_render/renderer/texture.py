"""NPU trilinear texture sampling with wrapped UVs and seam-safe footprints."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .strip import dev


@triton.jit
def _footprint(U, V, PAGE, LOD, W: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, B)
    i = row * W + tl.minimum(x, W - 1)
    u = tl.load(U + i)
    v = tl.load(V + i)
    pg = tl.load(PAGE + i)
    # Pick a one-sided difference on the same surface at silhouettes and UV seams.
    rho = tl.full((B,), 0.0, tl.float32)
    for axis in tl.static_range(2):
        best = tl.full((B,), 1.0, tl.float32)
        for sign in tl.static_range(2):
            step = 2 * sign - 1
            if axis == 0:
                valid = (x + step >= 0) & (x + step < W)
                j = i + step
            else:
                valid = (row % W + step >= 0) & (row % W + step < W)
                j = i + step * W
            j = tl.where(valid, j, i)
            du = tl.load(U + j) - u
            dv = tl.load(V + j) - v
            ok = valid & (tl.load(PAGE + j) == pg)
            best = tl.minimum(best, tl.where(ok, du * du + dv * dv, 1.0))
        rho = tl.maximum(rho, tl.where(best < 0.04, best, 0.0))
    # Bias towards the finer level to retain detail under temporal accumulation.
    level = tl.maximum(0.0, 0.5 * tl.log2(tl.maximum(rho, 1.0e-10)) + 8.70)
    tl.store(LOD + i, tl.minimum(level, 9.0), x < W)


class Pyramid:
    def __init__(self, pages):
        size = 1024
        levels = []
        # Store each wrapped bilinear neighbourhood as one compact gather.
        tiles = [torch.zeros((3, size, size), dtype=torch.uint8, device="npu")]
        for pixels in pages:
            t = dev(pixels).permute(2, 0, 1)[None].float()
            if t.shape[-2:] != (size, size):
                if t.shape[-2:] == (2 * size, 2 * size):
                    t = F.avg_pool2d(t, 2)
                else:
                    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
            tiles.append(t[0].round().byte())
        t = torch.stack(tiles)
        del tiles
        offsets = []
        while True:
            s = t.shape[-1]
            offsets.append((sum(len(p) for p in levels), s))
            tex = t.permute(0, 2, 3, 1)
            row = torch.cat((tex, tex.roll(-1, 2)), -1)
            levels.append(torch.cat((row, row.roll(-1, 1)), -1).reshape(-1, 12))
            if s == 1:
                break
            t = F.avg_pool2d(t.half(), 2).round().byte()
        self.table = torch.cat(levels)
        self.offsets = torch.tensor(offsets, device="npu", dtype=torch.int32)

    def sample(self, page, u, v):
        s = u.shape[-1]
        lod = torch.empty_like(u, memory_format=torch.contiguous_format)
        _footprint[(u.numel() // s,)](
            u.contiguous(), v.contiguous(), page.contiguous(), lod, s, triton.next_power_of_2(s)
        )
        level = lod.int()
        blend = (lod - level.float())[:, None]
        idx = torch.stack((level, level + 1))
        off, res = self.offsets.index_select(0, idx.flatten()).T.contiguous().view(2, *idx.shape)
        x = (u - u.floor()) * res.float() - 0.5
        y = (v - v.floor()) * res.float() - 0.5
        ix, iy = x.floor(), y.floor()
        fx, fy = (x - ix)[:, :, None], (y - iy)[:, :, None]
        i = torch.where(ix < 0, ix + res, ix).int()
        j = torch.where(iy < 0, iy + res, iy).int()
        addr = off + (page.int() * res + j) * res + i
        a, b, c, d = (
            self.table.index_select(0, addr.flatten())
            .float()
            .view(*idx.shape, 12)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
            .chunk(4, 2)
        )
        lo, hi = ((a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy).unbind()
        return (lo + (hi - lo) * blend) * (1.0 / 255.0)
