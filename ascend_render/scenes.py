"""Same-step generalization probes. No success predicate for these motion tests."""

import json

import numpy as np
import torch
from PIL import Image

from checks.timing import output_tag, run_sequence
from tasks import ROOT, create
from views import Cameras

SCENES = ("load-dishwasher", "prepare-coffee", "store-leftovers-in-bowl")


def probe_actions():
    for i in range(64):
        action = np.zeros(12)
        action[1] = 0.55 * np.cos(np.pi / 32 * (i + 0.5))
        action[2] = -0.44 * np.sin(np.pi / 16 * (i + 0.5))
        action[6], action[11] = -1, 1
        yield action


def check(scene, pipeline=False, backend="strip", ss=2, segmentation=False, sites=False, shadows=True):
    w, _ = create("probe", scene)
    c = Cameras(w, backend=backend, ss=ss, segmentation=segmentation, sites=sites, shadows=shadows)
    v = c.views[0]
    path = ROOT / "results/benchmarks"
    path.mkdir(parents=True, exist_ok=True)
    try:
        rows, seconds, images = run_sequence(w, c, probe_actions(), pipeline=pipeline)
        rgb, z, *mask = images[0]
        assert rgb.shape == (3, 256, 256, 3) and torch.isfinite(z).all()
        coverage = (z > 0).float().mean((1, 2)).cpu().tolist()
        frame = rgb.cpu().numpy()
        assert min(coverage) > 0.4 and min(frame.std((1, 2, 3))) > 4
        scene = output_tag(scene, pipeline, backend, ss, segmentation) + ("-sites" if sites else "")
        if not shadows:
            scene += "-no-shadows"
        if segmentation:
            ids = mask[0].cpu().numpy()
            assert ids.shape == (3, 256, 256, 2) and ids.dtype == np.int32
            np.testing.assert_array_equal(ids[..., 0] < 0, z.cpu().numpy() == 0)
            assert all(len(np.unique(g[..., 0])) > 1 for g in ids)
            np.save(path / (scene + "-seg.npy"), ids)
        Image.fromarray(np.hstack(frame)).save(path / (scene + ".png"))
        times = [r["ms"] for r in rows]
        stats = dict(
            pipeline=pipeline,
            sites=sites,
            shadows=shadows,
            scene=scene,
            frames=len(rows),
            seconds=seconds,
            fps=len(rows) / seconds,
            p95_ms=np.percentile(times, 95),
            over50=int(sum(x > 50 for x in times)),
            physics_ms=np.mean([r["physics_ms"] for r in rows]),
            coverage=coverage,
            triangles=(
                v.render.miss + (v.layers.glass.miss if v.layers.glass else 0)
                if v.fusion
                else v.robot.T + v.room.T
            ),
        )
        print(stats, flush=True)
        (path / (scene + ".json")).write_text(json.dumps(dict(**stats, samples=rows), indent=2))
    finally:
        c.close()


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--pipeline", action="store_true")
    cli.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    cli.add_argument("--backend", choices=("strip", "t2"), default="strip")
    cli.add_argument("--ss", type=int, choices=[1, 2], default=2)
    cli.add_argument("--segmentation", action="store_true")
    cli.add_argument("--sites", action="store_true", help="Include visible MuJoCo sites as in npu_tex")
    cli.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cast static and dynamic shadows on strip and t2 (default: on)",
    )
    args = cli.parse_args()
    for s in args.scene:
        check(s, args.pipeline, args.backend, args.ss, args.segmentation, args.sites, args.shadows)
