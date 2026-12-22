"""Expose anonymous SAPIEN masks from the rendered ManiSkill 3 camera frame."""

import io
import numpy as np


def prepare():
    """Add actor masks to RGB-D frames without rendering again or exposing actor IDs."""
    from mani_skill.agents.controllers.utils.kinematics import Kinematics, PinocchioModel
    from maniskill3_port import ManiSkill3Port

    if PinocchioModel is None:
        # The Torch solver also runs on CPU when the SAPIEN wheel omits Pinocchio.
        Kinematics._setup_cpu = Kinematics._setup_gpu

    original_sensors = ManiSkill3Port.sensors
    original_rgbd = ManiSkill3Port.rgbd

    def sensors(self):
        return dict(original_sensors(self), masks=True)

    def rgbd(self, cam):
        cam = cam or next(iter(self.cameras))
        with np.load(io.BytesIO(original_rgbd(self, cam))) as packet:
            sensor = self.u._sensors[cam]
            texture = sensor.get_obs(rgb=False, depth=False, position=False, segmentation=True)
            labels = texture["segmentation"][0, :, :, 0].cpu().numpy()
            values, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
            colors = np.zeros(len(values), dtype=np.uint8)
            visible = np.flatnonzero(values)
            largest = visible[np.argsort(-counts[visible])[:255]]
            colors[largest] = np.random.default_rng().choice(255, len(largest), replace=False) + 1
            mask = colors[index].reshape(labels.shape)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, mask=mask, **packet)
            return buffer.getvalue()

    # Preserve the original class so planar_bridge can wrap its motion and clock methods.
    ManiSkill3Port.sensors = sensors
    ManiSkill3Port.rgbd = rgbd
