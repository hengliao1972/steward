"""CPU-visible reference from Steward's stock npu_tex backend."""

import os

import numpy as np
import torch

from views import NAMES


class Stock:
    def __init__(self, w, size=256, segmentation=True):
        from steward.world.rendering import world_renderer

        if os.environ.get("STEWARD_RENDER_BACKEND") != "npu_tex":
            raise RuntimeError("Use run_t2.sh with NPU_DEVICE set for the reference renderer")
        self.world = w
        self.segmentation = segmentation
        self.r = world_renderer(w.model, size, size, scene=w.template)
        self.cameras = ["robot0_" + name for name in NAMES]

    def capture(self, d):
        r = self.r
        rows = []
        for name in self.cameras:
            r.update_scene(d, camera=name)
            self.world._shade(r)
            row = [r.render()]
            r.enable_depth_rendering()
            row.append(r.render())
            r.disable_depth_rendering()
            if self.segmentation:
                r.enable_segmentation_rendering()
                row.append(r.render())
                r.disable_segmentation_rendering()
            rows.append(row)
        return [tuple(torch.from_numpy(np.stack(x)) for x in zip(*rows))]

    def submit(self, d):
        self.output = self.capture(d)

    def finish(self, balance=False):
        return self.output

    def close(self):
        self.r.close()
