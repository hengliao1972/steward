"""Check four single-task RoboTwin reports and compare paired RGB-D snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .compare_reports import compute_depth_metrics, compute_rgb_metrics
else:
    from compare_reports import compute_depth_metrics, compute_rgb_metrics

MODES = {"native": "native_raster", "t2": "npu_tex", "t3": "t3_pre93", "t4": "t4"}


def metrics(reference, candidate):
    rgb, depth = reference
    other, z = candidate
    depth_stats = compute_depth_metrics(depth, z)
    if not depth_stats["valid"]:
        raise ValueError("No jointly valid depth pixels")
    valid = np.isfinite(depth) & np.isfinite(z) & (depth > 0.01) & (z > 0.01)
    err_mm = np.abs(depth[valid].astype(np.float64) - z[valid]) * 1000
    depth_stats.update(mae_mm=float(err_mm.mean()), rmse_mm=float(np.sqrt(np.mean(err_mm ** 2))),
                       pixels_gt_1mm=int((err_mm > 1).sum()))
    return dict(rgb=compute_rgb_metrics(rgb, other), depth=depth_stats,
                rgb_pixels_changed=int(np.any(rgb != other, axis=-1).sum()),
                depth_pixels_changed=int((depth != z).sum()))


def compare(root):
    """Only pool pixels when the camera layout, task, timing protocol and saved states match."""
    times, images = {}, {}
    for mode, actual in MODES.items():
        report = json.loads((root / mode / "result.json").read_bytes())
        result, = report["results"]
        config = report["config"].copy()
        config.pop("effective_save_snapshot")
        runtime = result["runtime"]
        if (report["requested_renderer"] != mode or report["renderer"] != actual
                or result["renderer"] != actual or result["shadows_active"] is not False):
            raise ValueError(f"Unexpected renderer or shadows for {mode}")
        if config["concurrency"] != 1 or config["effective_action_steps"] or config["warmup"] < 1:
            raise ValueError("Use a single warmed worker and zero action steps")
        if mode != "native" and (runtime["device"] != "npu:0" or not runtime["ready"]):
            raise ValueError(f"Missing NPU evidence for {mode}")
        if mode == "t4" and (not runtime["using_ascendc"]
                             or runtime["ascendc_captures"] != config["warmup"] + config["steps"]):
            raise ValueError("T4 did not use Ascend C throughout")
        if mode == "t3" and (not runtime["t3_blob"] or runtime["using_ascendc"]):
            raise ValueError("Expected the pre-fusion RoboTwin shader")
        folder = root / mode / result["task"] / actual
        state = json.loads((folder / "physics_state.json").read_bytes())
        state.pop("source_depth_unit")
        if state["depth_unit"] != "m":
            raise ValueError("Expected depth in metres")
        signature = (result["task"], result["seed"], result["cameras"], config, state,
                     report["hardware"]["sapien_version"])
        if mode == "native":
            baseline = signature
        elif signature != baseline:
            raise ValueError(f"Unpaired run for {mode}")
        samples = np.array(result["obs_ms"])
        if len(samples) != config["steps"] or not np.all(np.isfinite(samples) & (samples > 0)):
            raise ValueError(f"Invalid timings for {mode}")
        times[mode] = {f"p{p}": round(float(np.percentile(samples, p)), 3) for p in (50, 90, 99)}
        pairs = []
        for frame in ("frame0", "frame_last"):
            for camera, size in sorted(result["cameras"].items()):
                rgb, z = (np.load(folder / f"{frame}_{camera}_{suffix}.npy") for suffix in ("rgb", "depth_m"))
                if rgb.shape != (size["height"], size["width"], 3) or z.shape != rgb.shape[:2]:
                    raise ValueError(f"Unexpected snapshot dimensions for {mode}/{camera}")
                pairs.append((rgb.reshape(-1, 1, 3), z.ravel()))
        images[mode] = tuple(np.concatenate(group) for group in zip(*pairs, strict=True))
    unique = len({(rgb.tobytes(), z.tobytes()) for rgb, z in pairs})
    return dict(task=result["task"], seed=result["seed"], views=len(pairs), unique_t4_views=unique,
                config=config, obs_ms=times,
                vs_native={m: metrics(images["native"], images[m]) for m in ("t2", "t3", "t4")},
                t4_vs_t3=metrics(images["t3"], images["t4"]), t4_vs_t2=metrics(images["t2"], images["t4"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing native, t2, t3 and t4 reports")
    print(json.dumps(compare(parser.parse_args().root), indent=2, allow_nan=False))
