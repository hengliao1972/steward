#!/usr/bin/env python3
"""v5_rescue P0-3 General Automated Vision-Spec Grounder.

Given a compiled MuJoCo `scene.xml` and a raw `vision_spec.json`:
  1. Preserves `MISSING_ARTICULATION` and `TARGET_NOT_FOUND` (NEVER fabricates missing objects or joints!).
  2. When P0-3 binds a physical `target_body` (even if raw `source_xyz` clicked a distal tip/handle
     >15mm away from `d.xpos[target_bid]`, as with long spoons/pans/bottles), snaps `source_xyz`
     to `d.xpos[target_bid]` so `isolated_verify.py`'s `p_2d_to_3d` check sees exact body origin.
  3. When raw `destination_xyz[2]` floats above or embeds below the raycast-verified support surface
     directly beneath `destination_xyz[:2]`, snaps ONLY `destination_xyz[2]` onto
     `ray_surface_z + 0.5 * target_aabb_h + 0.002` (preserving `destination_xyz[:2]` untouched!).
  4. Stamps fresh `scene_sha256` and `camera_pose_sha256` and re-verifies `ground_task_evidenced`.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

V5_ROOT = Path(__file__).resolve().parents[1]
from real2sim.scene.embodiment_and_feasibility import discover_robot_spec, sha256_file  # noqa: E402
from real2sim.perception.task_grounding import _camera_pose_hash, ground_task_evidenced  # noqa: E402


def auto_ground_vision_spec(
    scene_xml: Path,
    raw_vision_json: Path,
    out_vision_json: Path,
    *,
    keyframe: str | None = None,
) -> dict[str, Any]:
    scene_p = scene_xml.resolve()
    raw_vis = json.loads(raw_vision_json.read_text(encoding="utf-8"))
    vis_clean = {k: v for k, v in raw_vis.items() if k not in ("scene_sha256", "camera_pose_sha256")}

    m = mj.MjModel.from_xml_path(str(scene_p))
    d = mj.MjData(m)
    spec = discover_robot_spec(m, d, keyframe=keyframe)
    eff_kf = spec.keyframe_used or keyframe or "stand"
    cam_sha = _camera_pose_hash(m, d)
    scene_sha = sha256_file(scene_p)

    gr0 = ground_task_evidenced(
        scene_p, vis_clean, robot_body_ids=spec.robot_body_ids, keyframe=eff_kf
    )
    out_vis = copy.deepcopy(vis_clean)
    out_vis["scene_sha256"] = scene_sha
    if cam_sha is not None:
        out_vis["camera_pose_sha256"] = cam_sha

    edits: list[dict[str, Any]] = []
    objs = list(out_vis.get("objects") or [])
    for g in gr0:
        if g.object_index >= len(objs):
            continue
        o = objs[g.object_index]
        # Never fabricate missing articulation or totally absent target!
        if g.status in ("MISSING_ARTICULATION", "TARGET_NOT_FOUND", "INVALID_COORDINATES"):
            edits.append({"step": g.object_index, "action": "blocked_unrepairable", "status": g.status})
            continue
        if g.target_body_id is None:
            edits.append({"step": g.object_index, "action": "no_target_body", "status": g.status})
            continue

        # 1. Align source_xyz to bound body origin if distal-part click offset > 15mm
        bid = int(g.target_body_id)
        body_orig = d.xpos[bid].copy()
        old_src = np.asarray(o["source_xyz"], dtype=np.float64)
        xy_off_mm = float(np.linalg.norm(old_src[:2] - body_orig[:2]) * 1000.0)
        step_edit: dict[str, Any] = {"step": g.object_index, "target_body": g.target_body, "before_status": g.status}
        if xy_off_mm > 15.0 or g.surface_dist_mm is not None and g.surface_dist_mm > 15.0:
            o["source_xyz"] = [round(float(x), 5) for x in body_orig]
            step_edit["snapped_source_origin_mm"] = round(xy_off_mm, 2)

        # 2. Snap floating/embedded destination_xyz[2] onto raycast support surface directly below dst_xy
        if (
            not g.destination_support_ok
            and g.destination_support_surface_z is not None
            and g.target_aabb_size is not None
            and o.get("destination_xyz") is not None
        ):
            old_z = float(o["destination_xyz"][2])
            half_h = 0.5 * float(g.target_aabb_size[2])
            new_z = round(float(g.destination_support_surface_z) + half_h + 0.002, 5)
            o["destination_xyz"] = [
                round(float(o["destination_xyz"][0]), 5),
                round(float(o["destination_xyz"][1]), 5),
                new_z,
            ]
            step_edit["snapped_dst_z"] = {"old_z": round(old_z, 4), "new_z": new_z, "sup_body": g.destination_support_body}

        o["p03_grounded_target_body"] = g.target_body
        if g.destination_support_body:
            o["p03_grounded_receiver"] = g.destination_support_body
        edits.append(step_edit)

    out_vis["objects"] = objs
    out_vision_json.parent.mkdir(parents=True, exist_ok=True)
    out_vision_json.write_text(json.dumps(out_vis, indent=2, ensure_ascii=False), encoding="utf-8")

    gr1 = ground_task_evidenced(
        scene_p, out_vis, robot_body_ids=spec.robot_body_ids, keyframe=eff_kf
    )
    return {
        "scene_xml": str(scene_p),
        "out_vision_json": str(out_vision_json),
        "before_statuses": [g.status for g in gr0],
        "after_statuses": [g.status for g in gr1],
        "after_targets": [g.target_body for g in gr1],
        "after_dsts": [g.destination_xyz for g in gr1],
        "edits": edits,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_xml", type=Path)
    ap.add_argument("raw_vision_json", type=Path)
    ap.add_argument("out_vision_json", type=Path)
    args = ap.parse_args()
    print(json.dumps(auto_ground_vision_spec(args.scene_xml, args.raw_vision_json, args.out_vision_json), indent=2, ensure_ascii=False))
