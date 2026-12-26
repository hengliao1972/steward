"""Capture initial CPU RGB-D views with separate scene loading and rendering times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from multiprocessing import get_context
import json
from pathlib import Path
import time

from PIL import Image
import numpy as np

from dojo_tasks import CONFIGS
from port import Rig, Port, layout_file
from usd_scene import UsdCpu


def rgb_file(task, camera):
    return task + ("" if camera == "cam_head" else "_"+camera) + ".png"


def preview(assets, task, out, wrists):
    rig = Rig("robodojo-arx-x5")
    path = layout_file(assets, task, 0, 0)
    start = time.perf_counter()
    backend = UsdCpu(rig.profile, assets, task, path)
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    port = Port(backend, rig.profile, folder, task, 0, 0)
    data = dict(load=time.perf_counter()-start, triangles=len(backend.view.faces), seconds={},
                textured=sum(m.texture is not None for m in backend.view.meshes.values()))
    for camera in port.camera_ids if wrists else ["cam_head"]:
        start = time.perf_counter()
        rgb, depth = port.frame(camera)
        data["seconds"][camera] = time.perf_counter()-start
        if (depth.shape != (480, 640) or rgb.shape != (480, 640, 3) or
                depth.dtype != np.uint16 or not depth.any() or rgb.std() < 2):
            raise RuntimeError(f"Invalid observation for {task}/{camera}")
        Image.fromarray(rgb).save(out / rgb_file(task, camera))
        Image.fromarray(depth).save(folder / (camera+"_mm.png"))
    port.command({"joints": {"L_joint1": .01}})
    data["steps"] = backend.steps
    (out / (task+".json")).write_text(json.dumps(data))
    print(task, data, flush=True)
    return data


def write_gallery(out, tasks, records):
    cameras = {"cam_head": "Head", "cam_left_wrist": "Left wrist", "cam_right_wrist": "Right wrist"}
    page = ['<!doctype html><html lang="en"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>RoboDojo CPU views</title><style>body{background:#f5f4ef;color:#202825;'
            'font:16px system-ui;margin:3%}section{display:flex;flex-wrap:wrap;gap:1rem}'
            'figure{flex:1 1 300px;margin:0}img{width:100%;height:auto}h2{overflow-wrap:anywhere}'
            'a{color:#046859}</style><h1>RoboDojo CPU views</h1>',
            '<p>Seed 0 · Layout 0 · 640 × 480 · <a href="timings.csv">Timings</a></p>',
            '<p>Select a view for full resolution. Depth is in millimeters. '
            'The first view includes the shared shadow pass.</p>']
    with (out / "timings.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "load_s", "head_s", "left_wrist_s", "right_wrist_s", "total_s", "triangles"])
        for task, data in zip(tasks, records, strict=True):
            times = data["seconds"]
            total = sum(times.values())
            writer.writerow([task, data["load"], *(times.get(c) for c in cameras), total, data["triangles"]])
            page.append(f'<h2 id="{task}">{task}</h2><p>Load {data["load"]:.2f} s · '
                        f'Render {total:.2f} s · {data["triangles"]:,} triangles</p><section>')
            for key, elapsed in times.items():
                file = rgb_file(task, key)
                page.append(f'<figure><a href="{file}"><img loading="lazy" width="640" height="480" '
                            f'src="{file}" alt="{task} {cameras[key]}"></a>'
                            f'<figcaption>{cameras[key]} · {elapsed:.2f} s · '
                            f'<a href="{task}/{key}_mm.png">Depth</a></figcaption></figure>')
            page.append("</section>")
    (out / "index.html").write_text("\n".join(page)+"\n</html>\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*CONFIGS, "all"])
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New or empty gallery directory")
    parser.add_argument("--wrists", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="Maximum simultaneous scenes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("choose an empty --out directory to avoid overwriting previous renders")
    tasks = CONFIGS if args.task == "all" else [args.task]
    render = partial(preview, args.assets, out=args.out, wrists=args.wrists)
    if args.jobs == 1:
        records = list(map(render, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)), mp_context=get_context("spawn")) as pool:
            records = list(pool.map(render, tasks))
    write_gallery(args.out, tasks, records)
    print(args.out / "index.html")


if __name__ == "__main__":
    main()
