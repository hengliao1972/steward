"""Keyless checks for frozen dual-X5 image comparisons."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import compare_demo_views as views


def pad_overlap_mm(frames):
    """Separating-axis overlap of each USD finger pad with each 35 mm block."""
    # Tip-most 15 mm of the X5 collision mesh, in millimetres in link 7/8.
    centers = np.array([[63.500004, -22.994417, -1.1968077], [63.500004, 22.994417, -1.1968073]] * 2)
    half = np.array([7.5000005, 1.4999993, 9.16396])
    pads = [views.NAMES.index(f"{side}_link{i}") for side in "LR" for i in (7, 8)]
    p = frames[:, None, pads]
    b = frames[:, 1:4, None]
    pr, br = p[..., :3, :3], b[..., :3, :3]
    offset = 1000 * (p[..., :3, 3] - b[..., :3, 3]) + (pr @ centers[..., None])[..., 0]

    def overlap(axis):
        length = np.linalg.norm(axis, axis=-1)
        axis = axis / np.maximum(length, 1e-12)[..., None]
        pad = (np.abs((axis[..., None, :] @ pr)[..., 0, :]) * half).sum(axis=-1)
        block = np.abs((axis[..., None, :] @ br)[..., 0, :]).sum(axis=-1) * 17.5
        return np.where(length > 1e-7, pad + block - abs((axis * offset).sum(-1)), np.inf)

    axes = [r[..., i] for r in (pr, br) for i in range(3)]
    axes.extend(np.cross(pr[..., i], br[..., j]) for i in range(3) for j in range(3))
    return np.maximum(0, np.minimum.reduce([overlap(axis) for axis in axes]))


def test_frozen_pads_stop_at_the_block_surface():
    path = Path(__file__).parent/"examples"/"episode_0000001-poses.npz"
    matrices, cameras = views.read_poses(path)
    assert cameras.shape == (views.STEPS, 3, 4, 4)
    assert pad_overlap_mm(matrices).max() < .1
    # Driving the finger to its command ignores the block's contact reaction.
    finger = matrices[52, views.NAMES.index("R_link7")]
    finger[:3, 3] -= .0108 * finger[:3, 1]
    assert pad_overlap_mm(matrices[52:53]).max() > 10.
    np.testing.assert_allclose(matrices[..., 3, :], np.broadcast_to([0, 0, 0, 1], matrices[..., 3, :].shape))


def test_frozen_order_and_values(tmp_path, monkeypatch):
    poses = np.tile(np.eye(4), (views.STEPS, len(views.NAMES), 1, 1))
    monkeypatch.setattr(views, "POSE_SHA256", hashlib.sha256(poses.tobytes()).hexdigest())
    cameras = poses[:, :3].copy()
    monkeypatch.setattr(views, "CAMERA_SHA256", hashlib.sha256(cameras.tobytes()).hexdigest())
    path = tmp_path/"poses.npz"
    np.savez(path, names=views.NAMES, frames=poses)
    with pytest.raises(ValueError, match="synchronized"):
        views.read_poses(path)
    np.savez(path, names=views.NAMES, frames=poses, cameras=cameras)
    np.testing.assert_array_equal(views.read_poses(path)[0], poses)
    np.savez(path, names=views.NAMES, frames=poses, cameras=cameras+1)
    with pytest.raises(ValueError, match="frozen"):
        views.read_poses(path)
    for names, frames in ((views.NAMES[::-1], poses), (views.NAMES, poses[:-1]),
                          (views.NAMES, poses.astype("f")), (views.NAMES, poses+1)):
        np.savez(path, names=names, frames=frames, cameras=cameras)
        with pytest.raises(ValueError, match="frozen"):
            views.read_poses(path)


@pytest.mark.parametrize("frames", [[], [-1], [268], [1, 1]])
def test_no_empty_duplicate_or_wrapped_indices(tmp_path, frames):
    with pytest.raises(ValueError, match="distinct"):
        views.compare(tmp_path/"out", {}, None, None, frames, None, None)


def test_each_renderer_receives_recorded_intrinsics_and_synchronized_mounts(tmp_path):
    data = io.BytesIO()
    Image.new("RGB", (640, 480)).save(data, format="JPEG")
    poses = np.tile(np.eye(4), (2, len(views.NAMES), 1, 1))
    poses[1, 0, 0, 3] = 2.
    cameras = np.tile(np.eye(4), (2, 3, 1, 1))
    recording = {}
    for i, camera in enumerate(views.CAMERAS):
        cameras[1, i, 1, 3] = i
        recording["vision/"+camera] = {"intrinsic_matrix": np.diag([10+i, 10+i, 1]),
                                       "colors": [b"", data.getvalue()]}

    class View:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def render(self, scene, optical, spec):
            assert scene["table"][0, 3] == 2.
            assert spec["K"][0, 0] == 10+self.calls
            assert optical[1, 3] == self.calls
            np.testing.assert_array_equal(np.diag(optical), [1, 1, 1, 1])
            self.calls += 1
            return np.full((480, 640, 3), self.value, np.uint8), np.full((480, 640), self.value, np.uint16)

        def evidence(self):
            return {"frames": self.calls}

    out = tmp_path/"out"
    report = views.compare(out, recording, poses, cameras, [1], View(100), View(90))
    assert report["cpu"]["overall"]["mae_255"] == 100
    assert report["npu"]["overall"]["mae_255"] == 90
    assert report["npu_view"]["frames"] == 3
    assert report["depth_cpu_npu"] == {"mae_mm": 10., "over_1mm_fraction": 1.}
    assert (out/"report.json").is_file()
    with pytest.raises(FileExistsError):
        views.compare(out, recording, poses, cameras, [1], View(100), View(90))
