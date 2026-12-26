"""Cross-check three-view MuJoCo geometry IDs on real grasp and cabinet trajectories."""

import json

import numpy as np
import torch
from PIL import Image

from checks import KEYS
from checks.reference import Stock
from tasks import ROOT, actions, create
from views import Cameras

OUT = ROOT / "results/checks"


def reference(w, task):
    stock = Stock(w)
    try:
        for i, a in enumerate(actions(w, task)):
            w.step_pandaomron(a)
            if i in KEYS[task]:
                seg = stock.capture(w.data)[0][2].numpy()
                np.savez_compressed(OUT / f"{task}{i}-ref.npz", seg=seg, q=w.data.qpos)
    finally:
        stock.close()


def test(task, backend, ss):
    w, _ = create(task)
    m = w.model
    cameras = Cameras(w, ss=ss, backend=backend, segmentation=True)
    rows = []
    # Consistent integer-ID colours, shared across cameras and time.
    lut = np.random.default_rng(23).integers(50, 241, (m.ngeom + 1, 3), dtype=np.uint8)
    lut[0] = 0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == m.body("door_obj_main").id:
            lut[g + 1] = [255, 96, 22]
    colors = torch.tensor(lut, device="npu")
    torch.npu.synchronize()
    try:
        for i, a in enumerate(actions(w, task)):
            w.step_pandaomron(a)
            rgb, z, seg = cameras.capture(w.data, i % 10 == 0)[0]
            assert seg.dtype == torch.int32 and seg.shape == (3, 256, 256, 2)
            assert rgb.device == z.device == seg.device
            if i not in KEYS[task]:
                continue
            with np.load(OUT / f"{task}{i}-ref.npz") as ref:
                np.testing.assert_array_equal(ref["q"], w.data.qpos)
                gt = ref["seg"]
            ids = seg.cpu().numpy()
            g, k = ids[..., 0], ids[..., 1]
            assert np.all(((k == 5) & (g >= 0) & (g < m.ngeom)) | ((k == -1) & (g == -1)))
            np.testing.assert_array_equal(g < 0, z.cpu().numpy() == 0)
            assert np.isfinite(z.cpu().numpy()).all()
            match = (ids == gt).all(-1)
            focus = np.flatnonzero(m.geom_bodyid == m.body("door_obj_main").id)
            obj = np.isin(g, focus)
            target = (gt[..., 1] == 5) & np.isin(gt[..., 0], focus)
            inter = int((obj & target).sum())
            union = int((obj | target).sum())
            rows.append(dict(frame=i, match=match.mean((1, 2)).tolist(), intersection=inter, union=union))
            if backend == "t2":
                mask = colors.index_select(0, seg[..., 0].reshape(-1).contiguous() + 1).reshape_as(rgb)
                pair = torch.cat((torch.cat(rgb.unbind(), 1), torch.cat(mask.unbind(), 1)))
                Image.fromarray(pair.cpu().numpy()).save(OUT / f"{task}{i}-ss{ss}.png")
                if i in (57, 380):
                    np.savez_compressed(
                        OUT / f"{task}{i}-ss{ss}.npz", seg=ids, depth=z.cpu().numpy(), rgb=rgb.cpu().numpy()
                    )
    finally:
        cameras.close()
    matches = np.array([r["match"] for r in rows])
    out = dict(
        task=task,
        backend=backend,
        ss=ss,
        frames=i + 1,
        mean=matches.mean(),
        minimum=matches.min(),
        object_iou=sum(r["intersection"] for r in rows) / max(1, sum(r["union"] for r in rows)),
    )
    print(out, flush=True)
    (OUT / f"{task}-{backend}-ss{ss}-check.json").write_text(
        json.dumps(dict(out, frames_checked=rows), indent=2)
    )
    assert out["mean"] > 0.93 and out["object_iou"] > 0.8


def smoke():
    w, _ = create("grasp")
    for backend, ss in (("strip", 2), ("t2", 1)):

        def capture(seg):
            cameras = Cameras(w, ss=ss, backend=backend, segmentation=seg)
            try:
                return tuple(x.cpu().numpy() for x in cameras.capture(w.data)[0])
            finally:
                cameras.close()

        rgb0, z0 = capture(False)
        rgb, z, seg = capture(True)
        rgb1, z1, body = capture("body")
        geom = seg[..., 0]
        np.testing.assert_array_equal(body, np.where(geom < 0, -1, w.model.geom_bodyid[geom]))
        np.testing.assert_array_equal(z0, z)
        np.testing.assert_array_equal(z1, z)
        np.testing.assert_array_equal(rgb1, rgb)
        diff = np.abs(rgb.astype(float) - rgb0).mean()
        print(backend, "body IDs", np.unique(body).size, "RGB MAE", diff, flush=True)
        assert body.dtype == np.int32 and diff < 0.1


def export_body(task, key):
    """Compare the body-ID mode against the saved geometry-ID sample."""
    w, _ = create(task)
    m = w.model
    cameras = Cameras(w, backend="t2", ss=1, segmentation="body")
    labels = [
        dict(geom_id=g, geom=m.geom(g).name, body_id=int(b), body=m.body(int(b)).name)
        for g, b in enumerate(m.geom_bodyid)
    ]
    (OUT / f"{task}-labels.json").write_text(json.dumps(labels, indent=2))
    lut = np.random.default_rng(73).integers(50, 224, (m.nbody + 1, 3), dtype=np.uint8)
    lut[0] = 0
    lut[m.body("door_obj_main").id + 1] = [255, 96, 22]
    try:
        # Match the time history of the saved geometry-ID sequence.
        for i, action in enumerate(actions(w, task)):
            w.step_pandaomron(action)
            rgb, z, body = cameras.capture(w.data)[0]
            if i == key:
                break
        with np.load(OUT / f"{task}{key}-ss1.npz") as ref:
            g = ref["seg"][..., 0]
            np.testing.assert_array_equal(body.cpu().numpy(), np.where(g < 0, -1, m.geom_bodyid[g]))
            np.testing.assert_array_equal(z.cpu().numpy(), ref["depth"])
            np.testing.assert_array_equal(rgb.cpu().numpy(), ref["rgb"])
        mask = torch.tensor(lut, device="npu").index_select(0, body.flatten() + 1).reshape_as(rgb)
        pair = torch.cat((torch.cat(rgb.unbind(), 1), torch.cat(mask.unbind(), 1)))
        Image.fromarray(pair.cpu().numpy()).save(OUT / f"{task}{key}-body.png")
        np.save(OUT / f"{task}{key}-body.npy", body.cpu().numpy())
        print("PASS", task, key, flush=True)
    finally:
        cameras.close()


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("smoke", "ref", "body", "t2", "strip"))
    cli.add_argument("ss", nargs="?", choices=(1, 2), type=int, default=1)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        smoke()
    elif args.mode == "body":
        export_body("grasp", 57)
        export_body("doors", 380)
    else:
        for task in KEYS:
            if args.mode == "ref":
                reference(create(task)[0], task)
            else:
                test(task, args.mode, args.ss)
