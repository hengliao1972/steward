"""Single-sample RGB resolve. All transforms and filtering stay on the NPU."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


class History:
    def __init__(self, p, n, size):
        self.pose = torch.zeros_like(p)
        self.frame = p.new_zeros((n, 5, size, size))

    def reset(self):
        self.frame.zero_()

    def reproject(self, local, intrinsic):
        # Project the current body-local hit through the previous rigid pose and camera.
        body, u, v, w = local
        n, s, _ = body.shape
        r = self.pose.index_select(0, body.int().flatten()).T.contiguous().view(16, n, s, s)
        cam = self.pose[-n:].T[:, :, None, None]
        x, y, z = [r[i] * u + r[i + 1] * v + r[i + 2] * w + r[i + 3] - cam[i + 3] for i in (0, 4, 8)]
        a, b, d = [cam[i] * x + cam[i + 4] * y + cam[i + 8] * z for i in range(3)]
        scale = intrinsic[:, 0, None, None] * (2.0 / s) / d.clamp_min(1.2)
        grid = torch.stack((a * scale, b * scale), -1).clamp(-2.0, 2.0)
        last = F.grid_sample(self.frame, grid, align_corners=False)
        # Discard the previous sample on disocclusion or at a rigid-body boundary.
        valid = (d > 1.2) & ((last[:, 3] - d).abs() < 0.5 + 0.012 * d) & ((last[:, 4] - body).abs() < 0.1)
        return last[:, :3], valid.float()

    def resolve(self, rgb, depth, local, p, intrinsic):
        last, confidence = self.reproject(local, intrinsic)
        output = resolve(rgb, last, confidence)
        self.frame.copy_(torch.cat((output, depth[:, None].clamp_max(16) * 100, local[0][:, None]), 1))
        self.pose.copy_(p)
        return output


@triton.jit
def _edges(X, H, VALID, Y, W: tl.constexpr, B: tl.constexpr, TEMP: tl.constexpr):
    row = tl.program_id(0)
    pad: tl.constexpr = W + 2
    i = tl.arange(0, B)
    x = tl.minimum(i, W - 1)
    j = ((row // W) * pad + row % W + 1) * pad + 1 + x
    center = tl.load(X + j)
    up = tl.load(X + j - pad)
    down = tl.load(X + j + pad)
    left = tl.load(X + j - 1)
    right = tl.load(X + j + 1)
    # A staircase has curvature on both axes. Leave straight edges and texture alone.
    kx = 2 * center - left - right
    ky = 2 * center - up - down
    corner = tl.minimum(tl.abs(kx), tl.abs(ky))
    mix = tl.minimum(0.32, tl.maximum(0.0, (corner - 0.048) * 2.65))
    # Recover low-contrast texture detail and avoid boosting silhouettes.
    span = tl.maximum(tl.maximum(left, right), tl.maximum(up, down)) - tl.minimum(
        tl.minimum(left, right), tl.minimum(up, down)
    )
    detail = tl.maximum(0.0, 1.0 - 3.4 * span) * 0.72
    residual = tl.minimum(0.027, tl.maximum(-0.027, 0.25 * detail * (kx + ky)))
    cur = tl.maximum(0.0, tl.minimum(1.0, center - 0.25 * mix * (kx + ky) + residual))
    if TEMP:
        h = tl.load(H + row * W + x)
        ok = tl.load(VALID + ((row // (W * 3)) * W + row % W) * W + x)
        lo = tl.minimum(center, tl.minimum(tl.minimum(left, right), tl.minimum(up, down)))
        hi = tl.maximum(center, tl.maximum(tl.maximum(left, right), tl.maximum(up, down)))
        # Clamp to this frame's cross to keep changing occlusion edges responsive.
        prev = tl.maximum(lo, tl.minimum(hi, h))
        blend = (0.42 + tl.minimum(0.25, span)) * ok / (1.0 + 4.0 * tl.abs(h - cur))
        cur = cur + blend * (prev - cur)
    tl.store(Y + row * W + i, cur, i < W)


def resolve(rgb, last=None, valid=None):
    s = rgb.shape[-1]
    out = torch.empty_like(rgb)
    padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate").contiguous()
    _edges[(rgb.numel() // s,)](
        padded,
        rgb if last is None else last.contiguous(),
        rgb if valid is None else valid.contiguous(),
        out,
        s,
        triton.next_power_of_2(s),
        last is not None,
    )
    return out
