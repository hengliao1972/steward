"""Time an entire action sequence with synchronized RGB-D or one frame in flight."""

import argparse
import json

import numpy as np
import torch
from PIL import Image

from checks.timing import output_tag, run_sequence
from tasks import ROOT, actions, create
from views import Cameras


def contacts(m, d):
    pairs = d.contact.geom
    fingers, doors = set(), set()
    for pair in pairs:
        for a, b in (pair, pair[::-1]):
            name = m.geom(a).name
            if not name.startswith("gripper0_"):
                continue
            other = m.geom(b).name
            if other.startswith("door_obj_") and "finger" in name:
                fingers.add(name.split("finger")[1][0])
            for side in ("left", "right"):
                if other.startswith("hingecabinet_2_left_group_1_" + side + "_door"):
                    doors.add(side)
    return len(fingers), sorted(doors)


def measure(
    task,
    size,
    devices,
    pipeline=False,
    backend="strip",
    ss=2,
    segmentation=False,
    host=False,
    sites=False,
    shadows=True,
):
    if backend == "stock":
        shadows = False  # The stock renderer does not use the ascend_render shadow pass.
        sites = True
        if pipeline or devices != 1:
            raise ValueError("The npu_tex reference is synchronous and uses one NPU")
        ss, host = 1, True
    w, checks = create(task)
    m, d = w.model, w.data
    hinges = [m.joint(c["joint"]).qposadr[0] for c in checks]
    obj = d.body("door_obj_main")
    z0 = obj.xpos[2]
    out = ROOT / "results/benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    tag = output_tag(f"{task}-{size}-{devices}", pipeline, backend, ss, segmentation, host)
    if sites and backend != "stock":
        tag += "-sites"
    if not shadows and backend != "stock":
        tag += "-no-shadows"
    if backend == "stock":
        from checks.reference import Stock

        cameras = Stock(w, size, segmentation)
    else:
        cameras = Cameras(
            w, size, ss, devices, backend=backend, segmentation=segmentation, sites=sites, shadows=shadows
        )

    def observe():
        fingers, doors = contacts(m, d)
        return dict(
            fingers=fingers, doors=doors, rise=float(obj.xpos[2] - z0), hinges=d.qpos[hinges].tolist()
        )

    try:
        rows, elapsed, images = run_sequence(
            w, cameras, actions(w, task), pipeline=pipeline, host=host, observe=observe
        )
        assert all(
            torch.isfinite(z).all() and rgb.device.type == ("cpu" if host else "npu") for rgb, z, *_ in images
        )
        pixels = np.concatenate([x.cpu().numpy() for x, *_ in images])
        Image.fromarray(np.concatenate(pixels, axis=1)).save(out / (tag + ".png"))
        if segmentation:
            seg = np.concatenate([s.cpu().numpy() for _, _, s in images])
            assert seg.shape == (3, size, size, 2) and seg.dtype == np.int32
            gid, kind = seg[..., 0], seg[..., 1]
            valid = ((kind == 5) & (gid >= 0) & (gid < m.ngeom)) | ((kind == -1) & (gid == -1))
            if sites:
                # The upstream renderer also labels visible MuJoCo sites.
                valid |= (kind == 6) & (gid >= 0) & (gid < m.nsite)
            assert valid.all()
            assert all(len(np.unique(ids)) > 1 for ids in gid)
            np.save(out / (tag + "-seg.npy"), seg)
    finally:
        cameras.close()
    ms = np.array([r["ms"] for r in rows])
    contact = [r["ms"] for r in rows if r["fingers"] == 2 or r["doors"]]
    if task == "grasp":
        passed = all(r["rise"] > 0.10 and r["fingers"] == 2 for r in rows[-20:])
    else:
        passed = all(c["min"] <= q <= c["max"] for r in rows[-10:] for c, q in zip(checks, r["hinges"])) and {
            s for r in rows for s in r["doors"]
        } == {"left", "right"}
    result = dict(
        task=task,
        host=host,
        sites=sites,
        shadows=shadows,
        backend=backend,
        ss=ss,
        segmentation=segmentation,
        over33=int(sum(ms > 1000 / 30)),
        pipeline=pipeline,
        size=size,
        devices=devices,
        passed=passed,
        frames=len(rows),
        seconds=elapsed,
        fps=len(rows) / elapsed,
        p95_ms=np.percentile(ms, 95),
        over50=int(sum(ms > 50)),
        physics_ms=np.mean([r["physics_ms"] for r in rows]),
        contact_frames=len(contact),
        contact_fps=1000 / np.mean(contact) if contact else None,
        final=rows[-1],
    )
    print(json.dumps(result), flush=True)
    (out / (tag + ".json")).write_text(json.dumps(dict(result, samples=rows), indent=2))
    return passed


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--size", type=int, default=256)
    cli.add_argument("--devices", type=int, choices=(1, 3), default=1)
    cli.add_argument("--task", nargs="+", choices=("doors", "grasp"), default=["grasp", "doors"])
    cli.add_argument(
        "--pipeline", action="store_true", help="Overlap the next CPU step with the current NPU frame"
    )
    cli.add_argument("--backend", choices=["strip", "t2", "stock"], default="strip")
    cli.add_argument("--ss", type=int, choices=[1, 2], default=2)
    cli.add_argument("--segmentation", action="store_true")
    cli.add_argument("--host", action="store_true", help="Time synchronous readback of every output")
    cli.add_argument("--sites", action="store_true", help="Include visible MuJoCo sites as in npu_tex")
    cli.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cast static and dynamic shadows on strip and t2 (default: on)",
    )
    args = cli.parse_args()
    if not all(
        [
            measure(
                t,
                args.size,
                args.devices,
                args.pipeline,
                args.backend,
                args.ss,
                args.segmentation,
                args.host,
                args.sites,
                args.shadows,
            )
            for t in args.task
        ]
    ):
        raise SystemExit("Task check failed")
