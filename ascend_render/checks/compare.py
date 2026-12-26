"""Export synchronized stock (top) and ascend_render (bottom) views at 20 Hz."""

import argparse
import json
import subprocess
from contextlib import closing

import numpy as np
from PIL import Image

from checks import KEYS
from checks.reference import Stock
from tasks import ROOT, actions, create
from views import Cameras


def compare(task, backend, ss, sites=False, shadows=True):
    w, _ = create(task)
    out = ROOT / "results/checks"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{task}-{backend}-ss{ss}" + ("-sites" if sites else "")
    if not shadows:
        stem += "-no-shadows"
    args = "ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 768x512 -framerate 20 -i pipe:0 -an -c:v libx264 -threads 4 -crf 14 -pix_fmt yuv420p -movflags +faststart".split()
    depth = []
    with closing(Stock(w, segmentation=False)) as ref, closing(
        Cameras(w, ss=ss, backend=backend, sites=sites, shadows=shadows)
    ) as cams:
        with subprocess.Popen([*args, str(out / f"{stem}.mp4")], stdin=subprocess.PIPE) as pipe:
            for i, a in enumerate(actions(w, task)):
                w.step_pandaomron(a)
                x, z1 = ref.capture(w.data)[0]
                y, z2 = cams.capture(w.data, i % 10 == 0)[0]
                pair = np.vstack((np.hstack(x.numpy()), np.hstack(y.cpu().numpy())))
                pipe.stdin.write(pair.tobytes())
                if i in KEYS[task]:
                    Image.fromarray(pair).save(out / f"{stem}-{i}.png")
                    z1, z2 = z1.numpy(), z2.cpu().numpy()
                    valid = (z1 > 0) & (z1 < 10) & (z2 > 0) & (z2 < 10)
                    err = np.abs(z1 - z2)[valid]
                    depth.append(
                        dict(
                            frame=i,
                            coverage=valid.mean(),
                            median_m=float(np.median(err)),
                            over_1cm=(err > 0.01).mean(),
                            over_5cm=(err > 0.05).mean(),
                        )
                    )
        if pipe.returncode:
            raise RuntimeError(f"ffmpeg exited with {pipe.returncode}")
    (out / f"{stem}-depth.json").write_text(json.dumps(depth, indent=2))
    print(stem, i + 1, "frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", nargs="+", choices=tuple(KEYS), default=list(KEYS))
    cli.add_argument("--backend", choices=("strip", "t2"), default="t2")
    cli.add_argument("--ss", type=int, choices=(1, 2), default=1)
    cli.add_argument("--sites", action="store_true", help="Include visible MuJoCo sites as in npu_tex")
    cli.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cast static and dynamic shadows on strip and t2 (default: on)",
    )
    args = cli.parse_args()
    for task in args.task:
        compare(task, args.backend, args.ss, args.sites, args.shadows)
