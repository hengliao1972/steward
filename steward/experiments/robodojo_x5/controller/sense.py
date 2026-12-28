"""Depth is distance along the optical axis in meters."""

import numpy as np

from .device import Device, kin


class X5(Device):
    def cloud(self, view="front"):
        if view not in self.clouds:
            self.clouds[view] = unproject(self.depth[view], self.cam[view])
        return self.clouds[view]


def unproject(d, c):
    v, u = np.indices(d.shape)
    rays = np.stack([(u - c.cx) / c.fx, (c.cy - v) / c.fy, -np.ones_like(v)], axis=-1)
    d = np.where(np.isfinite(d) & (d > 0) & (d < 3), d, np.nan)
    xyz = (rays * d[:, :, None]) @ c.pose[:3, :3].T + c.position
    return (xyz - [0, 0, kin.TABLE_Z]) * 1000
