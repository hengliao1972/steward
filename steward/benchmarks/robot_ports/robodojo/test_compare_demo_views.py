"""Keyless checks for frozen dual-X5 image comparisons."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import compare_demo_views as views


def test_published_poses_match_the_recording_fixture():
    path = Path(__file__).parent/"examples"/"episode_0000001-poses.npz"
    matrices = views.read_poses(path)
    np.testing.assert_allclose(matrices[..., 3, :], np.broadcast_to([0, 0, 0, 1], matrices[..., 3, :].shape))


def test_frozen_order_and_values(tmp_path, monkeypatch):
    poses = np.tile(np.eye(4), (views.STEPS, len(views.NAMES), 1, 1))
    monkeypatch.setattr(views, "POSE_SHA256", hashlib.sha256(poses.tobytes()).hexdigest())
    path = tmp_path/"poses.npz"
    np.savez(path, names=views.NAMES, frames=poses)
    np.testing.assert_array_equal(views.read_poses(path), poses)
    for names, frames in ((views.NAMES[::-1], poses), (views.NAMES, poses[:-1]),
                          (views.NAMES, poses.astype("f")), (views.NAMES, poses+1)):
        np.savez(path, names=names, frames=frames)
        with pytest.raises(ValueError, match="frozen"):
            views.read_poses(path)


@pytest.mark.parametrize("frames", [[], [-1], [268], [1, 1]])
def test_no_empty_duplicate_or_wrapped_indices(tmp_path, frames):
    with pytest.raises(ValueError, match="distinct"):
        views.compare(tmp_path/"out", {}, None, frames, None, None)


def test_each_renderer_receives_recorded_calibration_and_identical_poses(tmp_path):
    data = io.BytesIO()
    Image.new("RGB", (640, 480)).save(data, format="JPEG")
    poses = np.tile(np.eye(4), (2, len(views.NAMES), 1, 1))
    poses[1, 0, 0, 3] = 2.
    recording = {}
    for i, camera in enumerate(views.CAMERAS):
        matrices = np.tile(np.eye(4), (2, 1, 1))
        matrices[1, 1, 3] = i
        recording["vision/"+camera] = {"intrinsic_matrix": np.diag([10+i, 10+i, 1]),
                                       "extrinsic_matrix": matrices, "colors": [b"", data.getvalue()]}

    class View:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def render(self, scene, optical, spec):
            assert scene["table"][0, 3] == 2.
            assert spec["K"][0, 0] == 10+self.calls
            assert optical[1, 3] == self.calls
            np.testing.assert_array_equal(np.diag(optical), [1, -1, -1, 1])
            self.calls += 1
            return np.full((480, 640, 3), self.value, np.uint8), np.full((480, 640), self.value, np.uint16)

        def evidence(self):
            return {"frames": self.calls}

    out = tmp_path/"out"
    report = views.compare(out, recording, poses, [1], View(100), View(90))
    assert report["cpu"]["overall"]["mae_255"] == 100
    assert report["npu"]["overall"]["mae_255"] == 90
    assert report["npu_view"]["frames"] == 3
    assert report["depth_cpu_npu"] == {"mae_mm": 10., "over_1mm_fraction": 1.}
    assert (out/"report.json").is_file()
    with pytest.raises(FileExistsError):
        views.compare(out, recording, poses, [1], View(100), View(90))
