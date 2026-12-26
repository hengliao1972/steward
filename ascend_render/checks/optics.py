"""Check the texture pyramid and optical layers on a real NPU scene."""

from contextlib import closing

import numpy as np
import torch

from tasks import create
from views import Cameras
from renderer.texture import Pyramid


@torch.no_grad()
def check():
    # Exact texel centres at native resolution, then a footprint spanning many texels.
    checker = (np.indices((1024, 1024)).sum(0) % 2 * 255).astype(np.uint8)
    pyramid = Pyramid([np.repeat(checker[..., None], 3, axis=-1)])
    line = (torch.arange(64, device="npu", dtype=torch.float32) + 0.5) / 1024
    u = line.view(1, 1, -1).expand(1, 64, 64).contiguous()
    v = u.transpose(1, 2).contiguous()
    page = torch.ones_like(u)
    detail = pyramid.sample(page, u, v)
    assert detail.max() > 0.99 and detail.min() < 0.01
    torch.testing.assert_close(pyramid.sample(page, u + 1, v - 1), detail)
    filtered = pyramid.sample(page, u * 16, v * 16)
    assert (filtered - 0.5).abs().max() < 0.01
    del pyramid
    w, _ = create("grasp")
    with closing(Cameras(w, backend="t2", ss=1, temporal=False, segmentation=True)) as cams:
        view = cams.views[0]
        layers = view.layers
        assert layers.glass is not None and layers.mirror is not None
        with torch.npu.stream(view.stream):
            full, depth, seg = view.draw()
            mirror = layers.mirror
            layers.mirror = None
            try:
                matte, z, ids = view.draw()
            finally:
                layers.mirror = mirror
            torch.testing.assert_close(depth, z, rtol=0, atol=0)
            torch.testing.assert_close(seg, ids, rtol=0, atol=0)
            glass = layers.glass
            layers.glass = None
            try:
                clear, back, behind = view.draw()
            finally:
                layers.glass = glass
            glass_mask = seg[..., 0] != behind[..., 0]
            assert (depth[glass_mask] <= back[glass_mask] + 1e-6).logical_or(back[glass_mask] == 0).all()
            reflection_pixels = int((full != matte).any(-1).sum())
            glass_pixels = int((full != clear).any(-1).sum())
            print("Optics", reflection_pixels, glass_pixels, "pixels")
            assert reflection_pixels > 0 and glass_pixels > 0 and glass_mask.any()
    print("PASS mip, transparency, planar reflection")


if __name__ == "__main__":
    check()
