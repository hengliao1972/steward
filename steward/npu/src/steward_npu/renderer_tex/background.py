"""MuJoCo perspective depth clear value and skybox sampling for T4."""

import numpy as np


def clear_depth(near, far):
    """Reproduce MuJoCo 3.3's float32 reversed-Z coefficients and float64 inversion at zero."""
    n, f = np.float32(near), np.float32(far)
    if not 0 < n < f or not np.isfinite(f):
        raise ValueError("Invalid perspective clipping planes")
    c = -(f + n) / (f - n)
    d = -(np.float32(2) * f * n) / (f - n)
    c = np.float32(-0.5) * c - np.float32(0.5)
    d = np.float32(-0.5) * d
    if c <= 0:
        raise ValueError("MuJoCo projection loses far depth at this near/far ratio")
    return float(np.float32(float(d) / float(c)))


def paint_sky(rgb, misses, cube, intrinsics, world_from_camera):
    """Sample a MuJoCo skybox at uncovered pixel centers after RGB and IDs reach the host."""
    row, col = np.nonzero(misses)
    if not row.size:
        return
    fx, fy, cx, cy = intrinsics
    rx = (col.astype(np.float32) + 0.5 - cx) / fx
    ry = (row.astype(np.float32) + 0.5 - cy) / fy
    rotation = np.asarray(world_from_camera, np.float32)[:3, :3]
    # MuJoCo maps world (X, Y, Z) to cubemap (X, Z, -Y).
    x, z, y = (r[0] * rx + r[1] * ry + r[2] for r in rotation)
    z = -z
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    major_x = (ax >= ay) & (ax >= az)
    major_y = ~major_x & (ay >= az)
    face = np.where(major_x, x < 0, np.where(major_y, 2 + (y < 0), 4 + (z < 0)))
    u = np.where(major_x, np.where(x < 0, z, -z), np.where(major_y | (z >= 0), x, -x))
    v = np.where(major_y, np.where(y < 0, -z, z), -y)
    n = cube.shape[1]
    scale = (0.5 * n) / np.maximum(np.maximum(ax, ay), az)
    u = np.clip(u * scale + (n - 1) * 0.5, 0, n - 1)
    v = np.clip(v * scale + (n - 1) * 0.5, 0, n - 1)
    i, j = u.astype(np.int32), v.astype(np.int32)
    i1, j1 = np.minimum(i + 1, n - 1), np.minimum(j + 1, n - 1)
    du = (u - i.astype(np.float32))
    dv = (v - j.astype(np.float32))
    # The last column and row clamp to the same face at a cube edge.
    data = cube.reshape(-1, 3)
    base = face * (n * n)

    def sample(y, x):
        return np.take(data, base + y * n + x, axis=0)

    a, b, c, d = sample(j, i), sample(j, i1), sample(j1, i), sample(j1, i1)
    u0, v0 = 1 - du, 1 - dv
    w00, w01, w10, w11 = u0 * v0, du * v0, u0 * dv, du * dv
    # Keep arithmetic one-dimensional to avoid broadcasting across interleaved RGB.
    colors = np.empty((row.size, 3), np.uint8)
    for channel in range(3):
        value = a[:, channel] * w00 + b[:, channel] * w01 + c[:, channel] * w10 + d[:, channel] * w11
        colors[:, channel] = np.rint(value)
    rgb[row, col] = colors
