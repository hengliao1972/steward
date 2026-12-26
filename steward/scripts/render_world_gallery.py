"""Render initial World frames using textured meshes on an assigned NPU or local MuJoCo."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import time
import traceback

import mujoco
import numpy as np
from PIL import Image

from preview_worlds import build_world, world_names
from steward.assets.world_files import mounted_variants
from steward.authoring.service import published_names
from steward.benchmark_download import installation, retired_world
from steward.scene.schema import SceneState
from steward.world import DEFAULT_WORLD_APPEARANCE
from steward.world.rendering import world_backend, world_renderer


def _mesh_backend() -> str:
    """Reject manual experiments before creating an output directory or loading assets."""
    backend = world_backend()
    if backend not in {"t4", "npu_tex", "mujoco"}:
        raise ValueError(f"Unsupported gallery backend {backend!r}. Select t4, npu_tex or mujoco with "
                         "STEWARD_RENDER_BACKEND. Experimental backends require a manual World run.")
    return backend


def installed_names(root: Path) -> list[str]:
    """List the published gallery without reviving paired Worlds from old local caches."""
    base = world_names()
    mount = installation()
    available = mounted_variants() if mount else published_names()
    if not mount or not root.resolve().is_relative_to(mount.resolve()):
        available.update(p.stem for p in (root / "scenarios").glob("*.json")
                         if (p.stem.startswith("open-") or p.stem.endswith("-open")) and not retired_world(p.stem))
    return base + sorted(available.difference(base))


def render_frame(name: str, root: Path, out: Path, width: int, height: int) -> dict:
    """Export an RGB frame with the visible geometry counts for the same camera."""
    backend = _mesh_backend()
    start = time.monotonic()
    model, data, camera, scene = build_world(name, root, width=width, height=height)
    with closing(world_renderer(model, height, width, scene=SceneState.from_dict(scene))) as renderer:
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        ids = renderer.render()
        renderer.disable_segmentation_rendering()
        if rgb.shape != (height, width, 3) or not rgb.std() or ids.shape != (height, width, 2):
            raise RuntimeError("Invalid RGB or segmentation frame")
        if depth.shape != (height, width) or not np.isfinite(depth).all():
            raise RuntimeError("Invalid depth frame")
        geoms = ids[:, :, 0][ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM]
        if not geoms.size or geoms.min() < 0 or geoms.max() >= model.ngeom:
            raise RuntimeError("Missing or out-of-range geometry IDs")
        visible = np.unique(geoms)
        record = dict(name=name, backend=backend, appearance=DEFAULT_WORLD_APPEARANCE,
                      width=width, height=height, visible_geoms=int(visible.size),
                      visible_meshes=int(np.count_nonzero(model.geom_type[visible] == mujoco.mjtGeom.mjGEOM_MESH)),
                      textures=model.ntex, elapsed_s=time.monotonic() - start)
        if backend in ("npu_tex", "t4"):
            record.update(device=os.environ["NPU_DEVICE"], timing=renderer.last_timing)
        Image.fromarray(rgb).save(out / f"{name}.jpg", quality=95, subsampling=0)
        (out / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record


def _can_resume(out: Path, name: str, width: int, height: int) -> bool:
    """Only reuse frames with matching backend, appearance and dimensions."""
    try:
        saved = json.loads((out / f"{name}.json").read_bytes())
        with Image.open(out / f"{name}.jpg") as img:
            if img.size != (width, height):
                return False
    except (OSError, ValueError):
        return False
    return (isinstance(saved, dict) and saved.get("name") == name and saved.get("backend") == world_backend()
            and saved.get("appearance") == DEFAULT_WORLD_APPEARANCE
            and saved.get("width") == width and saved.get("height") == height)


def main() -> None:
    """Render all scenes or a named subset, keeping successful frames on partial failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        backend = _mesh_backend()
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(exist_ok=True, parents=True)
    failed = []
    for name in args.names or installed_names(args.root):
        if args.resume and _can_resume(args.out, name, args.width, args.height):
            continue
        try:
            r = render_frame(name, args.root, args.out, args.width, args.height)
            print(name, r["backend"], r["visible_meshes"], r["textures"],
                  r["visible_geoms"], f'{r["elapsed_s"]:.2f}s', flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
        finally:
            if backend in ("npu_tex", "t4"):
                from steward_npu.renderer_tex.tex_renderer import clear_scene_cache
                clear_scene_cache()
    if failed:
        raise SystemExit(f"Failed to render {failed}")


if __name__ == "__main__":
    main()
