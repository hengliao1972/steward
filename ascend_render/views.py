"""Three-view RGB-D on one device or one device per camera."""

import torch

from renderer.view import View

NAMES = ("agentview_left", "agentview_right", "eye_in_hand")


class Cameras:
    """Synchronized RGB-D, optionally with int32 MuJoCo geom pairs or body IDs.

    With segmentation=True returns (rgb, depth_m, [objid,objtype]) per device.
    With segmentation="body" the third tensor contains body IDs only. Background
    is -1. For T2 ss=1, temporal=False disables motion history for independent frames.
    sites=True includes visible markers as (site_id, 6) or their parent body IDs.
    Both backends cast shadows by default. Set shadows=False to disable them.
    Graph outputs are reused on the next submit. Clone them for retention.
    """

    @torch.no_grad()
    def __init__(
        self,
        w,
        size=256,
        ss=2,
        devices=1,
        *,
        segmentation=False,
        backend="strip",
        temporal=True,
        sites=False,
        shadows=True,
    ):
        if segmentation not in (False, True, "body"):
            raise ValueError("segmentation must be False, True or body")
        if backend not in ("strip", "t2"):
            raise ValueError(backend)
        if devices not in (1, 3) or devices > torch.npu.device_count():
            raise ValueError("Select one or three visible Ascend devices")
        if size < 32 or size % 16 or ss not in (1, 2) or size * ss > 1024:
            raise ValueError("Use sizes divisible by 16 and ss=1 or 2")
        self.pending = False
        self.views = []
        cams = [w.model.camera("robot0_" + name).id for name in NAMES]
        for i in range(devices):
            with torch.npu.device(i), torch.npu.stream(torch.npu.Stream()):
                self.views.append(
                    View(w, cams[i::devices], size, ss, segmentation, backend, temporal, sites, shadows)
                )

    @torch.no_grad()
    def capture(self, d, balance=False):
        self.submit(d)
        return self.finish(balance)

    @torch.no_grad()
    def submit(self, d):
        if self.pending:
            raise RuntimeError("Finish the previous frame before submitting")
        self.pending = True
        for i, view in enumerate(self.views):
            with torch.npu.device(i), torch.npu.stream(view.stream):
                view.submit(d)

    @torch.no_grad()
    def finish(self, balance=False):
        if not self.pending:
            raise RuntimeError("No pending frame")
        for i, view in enumerate(self.views):
            with torch.npu.device(i), torch.npu.stream(view.stream):
                view.finish(balance)
        self.pending = False
        return [v.output for v in self.views]

    def reset_history(self):
        """Call after a cut or episode reset if the clock continues across episodes."""
        if self.pending:
            raise RuntimeError("Finish the previous frame first")
        for view in self.views:
            view.last_time = None

    def close(self):
        for i, view in enumerate(self.views):
            with torch.npu.device(i):
                view.close()
