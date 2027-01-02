"""Per-view acceptance of paired T6 robot renders and coverage of a declared task list."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys


SUITES = ("libero", "libero-plus", "libero-pro", "robocasa", "metaworld", "molmospaces",
          "aloha", "vlabench", "robotwin", "maniskill3", "maniskill2", "simplerenv")
CONDITIONS = ("clean", "randomized")
MIN_SEEDS = 5
THRESHOLD = .95
MIN_STATES = 20


def robocasa_rgbd(model, scene, context, viewport):
    """Read a robosuite RGB-D pair from a current MuJoCo GL context, in top-row-first order."""
    import mujoco as mj
    import numpy as np

    if scene.flags[mj.mjtRndFlag.mjRND_SEGMENT]:
        raise ValueError("RoboCasa RGB-D requires the color pass, not segmentation")
    rgb = np.empty((viewport.height, viewport.width, 3), np.uint8)
    window = np.empty(rgb.shape[:2], np.float32)
    previous = context.readDepthMap
    try:
        context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
        mj.mjr_render(viewport, scene, context)
        mj.mjr_readPixels(rgb, window, viewport, context)
    finally:
        context.readDepthMap = previous
    near = model.vis.map.znear * model.stat.extent
    far = model.vis.map.zfar * model.stat.extent
    depth = near / (1.0 - window * (1.0 - near / far))
    return rgb[::-1].copy(), depth[::-1].copy()


def _score(values):
    return dict(count=len(values), mean=sum(values) / len(values) if values else None,
                minimum=min(values, default=None), below=sum(v < THRESHOLD for v in values))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def evaluate(episode):
    """Keep coverage, render fidelity and execution failures separate, including rejected seeds."""
    suite = episode["suite"]
    if suite not in SUITES or episode["condition"] not in CONDITIONS or type(episode["seed"]) is not int:
        raise ValueError("Invalid suite, condition or seed")
    issues = set()
    if not episode.get("task") or not episode.get("variant_id") or not episode.get("trajectory_id"):
        issues.add("missing_identity")
    if episode.get("motion") not in ("expert", "controller", "demonstration") or episode.get("motion_verified") is not True:
        issues.add("unverified_motion")
    if episode.get("interaction_verified") is not True:
        issues.add("unverified_interaction")
    if (episode.get("pipeline") != "t6" or episode.get("fallback") is not False
            or episode.get("device_verified") is not True or episode.get("captures", 0) < 1):
        issues.add("unverified_device")
    if suite != "maniskill2" and episode.get("fused") is not True:
        issues.add("missing_fusion")
    official = set(episode["official"])
    close = set(episode["close"])
    targets = set(episode["targets"])
    if not official or len(close) < 2 or official & close or not targets:
        issues.add("incomplete_manifest")
    observed = defaultdict(set)
    poses = defaultdict(set)
    states = defaultdict(set)
    visible = set()
    scored = set()
    whole, instance = [], []
    tiny = hidden = 0
    counts = defaultdict(int)
    for row in episode["views"]:
        state, camera = row["state"], row["camera"]
        layer = row.get("layer", "raw")
        states[state].add(row.get("state_id"))
        if not row.get("state_id") or row.get("pair_verified") is not True:
            issues.add("unverified_pair")
        if not row.get("pose_id"):
            issues.add("missing_pose")
        if camera in close:
            poses[state].add(row.get("pose_id"))
        if (camera, layer) in observed[state]:
            issues.add("duplicate_view")
        observed[state].add((camera, layer))
        if camera not in official | close:
            issues.add("undeclared_camera")
        for key in ("native_ms", "t6_ms", "mae", "depth_mm", "depth_iou"):
            if not _finite(row.get(key)) or row[key] < 0:
                issues.add("missing_" + key)
        if row.get("invalid_depth") != 0 or (_finite(row.get("depth_iou")) and row["depth_iou"] > 1):
            issues.add("invalid_depth")
        if any(row.get(k) == 0 for k in ("native_ms", "t6_ms")):
            issues.add("invalid_time")
        if _finite(row.get("ssim")) and -1 <= row["ssim"] <= 1:
            whole.append(row["ssim"])
        else:
            issues.add("invalid_ssim")
        masks = row.get("instances", {})
        if set(masks) != targets:
            issues.add("missing_instance")
        for name, mask in masks.items():
            pixels, windows = mask["pixels"], mask["windows"]
            if not (type(pixels) is int and type(windows) is int and pixels >= windows >= 0):
                issues.add("invalid_mask")
                continue
            if pixels == 0:
                hidden += 1
                continue
            visible.add(name)
            if not _finite(mask.get("mae")) or mask["mae"] < 0:
                issues.add("missing_target_mae")
            if suite not in ("maniskill3", "robotwin") and (
                    not _finite(mask.get("mask_iou")) or not 0 <= mask["mask_iou"] <= 1):
                issues.add("missing_mask_iou")
            if windows < 50:
                tiny += 1
                continue
            if not _finite(mask.get("ssim")) or not -1 <= mask["ssim"] <= 1:
                issues.add("missing_target_score")
                continue
            scored.add(name)
            counts[name] += 1
            instance.append(mask["ssim"])
    required = {(v, "raw") for v in official | close}
    if suite == "simplerenv":
        overlay = episode.get("overlay")
        if overlay not in official:
            issues.add("missing_overlay")
        required.add((overlay, "rgb"))
    if any(len(v) != 1 for v in states.values()):
        issues.add("inconsistent_state")
    if len({k for v in states.values() for k in v if k}) < 2:
        issues.add("static_trajectory")
    if len(observed) < MIN_STATES:
        issues.add("short_trajectory")
    if any(required != items for items in observed.values()):
        issues.add("missing_view")
    if any(len(poses[s]) != len(close) for s in observed):
        issues.add("duplicate_close_pose")
    if visible != targets or scored != targets:
        issues.add("target_coverage")
    image, objects = _score(whole), _score(instance)
    return dict(suite=suite, task=episode["task"], seed=episode["seed"], condition=episode["condition"],
                states=len(observed), whole=image, target=objects, hidden=hidden, tiny=tiny,
                scored_by_target=dict(counts), issues=sorted(issues),
                passed=not issues and not image["below"] and not objects["below"])


def coverage(manifest, episodes):
    """Check every required task, even those with no rows. Failing views cannot be replaced by new seeds."""
    required = {(name, task) for name, tasks in manifest.items() for task in tasks}
    if set(manifest) != set(SUITES) or not all(manifest.values()):
        raise ValueError("Declare a nonempty task list for all twelve suites")
    groups = defaultdict(dict)
    failures = []
    for episode in episodes:
        record = evaluate(episode)
        key = record["suite"], record["task"]
        if key not in required:
            raise ValueError(f"Undeclared task {key}")
        group = groups[key + (record["condition"],)]
        seed = record["seed"]
        if seed in group:
            raise ValueError(f"Repeated seed {key} {seed}")
        group[seed] = episode["trajectory_id"], episode["variant_id"], not record["issues"]
        if not record["passed"]:
            failures.append(record)
    gaps = []
    for key in sorted(required):
        clean_ids = {item[1] for item in groups[key + ("clean",)].values()}
        for condition in CONDITIONS:
            seeds = groups[key + (condition,)]
            valid = {trace for trace, variant, good in seeds.values()
                     if good and (condition == "clean" or variant not in clean_ids)}
            if len(valid) < MIN_SEEDS:
                gaps.append(dict(suite=key[0], task=key[1], condition=condition, distinct=len(valid)))
    return dict(passed=not failures and not gaps, tasks=len(required), gaps=gaps, failures=failures)


if __name__ == "__main__":
    with Path(sys.argv[2]).open(encoding="utf8") as stream:
        report = coverage(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")), map(json.loads, stream))
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)
