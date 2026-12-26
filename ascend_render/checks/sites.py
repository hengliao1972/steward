"""Check visible sites against stock npu_tex at identical RoboCasa poses."""

from contextlib import closing

import numpy as np
from PIL import Image

from checks import KEYS
from checks.reference import Stock
from tasks import ROOT, actions, create
from views import Cameras


def switches(w, cams, seg):
    m = w.model
    mask = seg[..., 1] == 6
    ids = np.unique(seg[..., 0][mask])
    assert len(ids)
    original = m.site_rgba.copy()
    groups = m.site_group.copy()
    try:
        m.site_rgba[ids, :3] = (0, 1, 0)
        rgb, _, labels = cams.capture(w.data)[0]
        assert np.array_equal(seg, labels.cpu().numpy())
        assert (rgb.cpu().numpy()[mask, 1] > 0).all()
        m.site_group[ids] = 3
        hidden = cams.capture(w.data)[0][2].cpu().numpy()
        assert not np.isin(hidden[..., 0][hidden[..., 1] == 6], ids).any()
        m.site_group[:] = groups
        m.site_rgba[:, 3] = 0
        assert not (cams.capture(w.data)[0][2].cpu().numpy()[..., 1] == 6).any()
    finally:
        m.site_group[:] = groups
        m.site_rgba[:] = original
    rgb, _, labels = cams.capture(w.data)[0]
    assert np.array_equal(seg, labels.cpu().numpy())
    assert (rgb.cpu().numpy()[mask, 0] > 0).all()


def check(task, frame):
    w, _ = create(task)
    out = ROOT / "results/sites"
    out.mkdir(parents=True, exist_ok=True)
    with closing(Stock(w)) as ref, closing(
        Cameras(w, ss=1, backend="t2", sites=True, segmentation=True)
    ) as cams:
        for i, action in enumerate(actions(w, task)):
            w.step_pandaomron(action)
            current = cams.capture(w.data)[0]
            if i not in KEYS[task]:
                continue
            rgb, depth, seg = (x.cpu().numpy() for x in current)
            base, z, labels = (x.numpy() for x in ref.capture(w.data)[0])
            expected, actual = labels[..., 1] == 6, seg[..., 1] == 6
            assert expected.any()
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(seg[actual], labels[expected])
            np.testing.assert_array_equal(rgb[actual], base[expected])
            dz = np.abs(depth[actual] - z[expected])
            print(f"{task} {i} pixels={expected.sum()} max_depth_error_m={dz.max():.3g}", flush=True)
            assert dz.max() < 1e-4
            if i == frame:
                pair = np.vstack((np.hstack(base), np.hstack(rgb)))
                Image.fromarray(pair).save(out / f"{task}-{i}.png")
                if task == "grasp":
                    switches(w, cams, seg)


if __name__ == "__main__":
    check("grasp", 57)
    check("doors", 142)
