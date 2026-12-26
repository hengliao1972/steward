"""Compare CPU and Ascend images against frozen RoboDojo X5 episode 0000001 (7289160).

Run compare_demo_views.py --assets Assets --demo episode_0000001.hdf5
--poses episode_0000001-poses.npz --out NEW_DIR. Add --frames 0 35 for a subset.
Requires the CPU raster extension and Ascend T2. Neither dynamics solver runs.

The archive fixes X5 forward kinematics from measured joints and block transforms
from the matched Ascend replay. Block poses and depth have no official labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from replay_demo import rgb_errors


DEMO_SHA256 = "7169c78365248b83d091b0e38127e454362cd1059f562f9b5f904e05ff3f8775"
POSE_SHA256 = "b7f1976eea25a120304bf028add59bb0a1dd93195434b3a21a4a68f9d5ee648b"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
LINKS = ("base_link", *(f"link{i}" for i in range(1, 9)), "camera_base", "camera")
NAMES = ("table", "block_0", "block_1", "block_2", "camera_stand",
         *(f"{side}_{name}" for side in "LR" for name in LINKS))
STEPS = 268


def read_poses(path):
    """Accept either the original trace or just its names and frozen transforms."""
    with np.load(path, allow_pickle=False) as data:
        names, poses = data["names"], data["frames"]
    if (names.tolist() != list(NAMES) or poses.shape != (STEPS, len(NAMES), 4, 4)
            or poses.dtype != np.dtype("<f8") or not np.isfinite(poses).all()
            or hashlib.sha256(poses.tobytes()).hexdigest() != POSE_SHA256):
        raise ValueError("Expected the frozen episode 0000001 X5 transforms in their original order")
    return poses


class GeometryOnly:
    """Skip collision and articulation registration while loading the shared USD meshes."""
    def box(self, *args):
        pass

    def arm(self, *args):
        pass


def compare(out, recording, poses, frames, cpu, npu):
    """Render identical world transforms using each recorded camera's own calibration."""
    from PIL import Image

    if not frames or len(set(frames)) != len(frames) or any(t < 0 or t >= STEPS for t in frames):
        raise ValueError("Choose distinct frame indices from 0 to 267")
    views = {"cpu": cpu, "npu": npu}
    out.mkdir(parents=True, exist_ok=False)
    for name in views:
        for folder in ("reference", "candidate", "depth_mm"):
            (out/name/folder).mkdir(parents=True)
    depth_sum = over = count = 0
    for t in frames:
        scene = dict(zip(NAMES, poses[t], strict=True))
        for camera in CAMERAS:
            source = recording["vision/"+camera]
            optical = source["extrinsic_matrix"][t] @ np.diag([1., -1., -1., 1.])
            spec = dict(width=640, height=480, K=source["intrinsic_matrix"][()])
            reference = bytes(source["colors"][t])
            stem = f"{camera}_{t}"
            depths = []
            for name, view in views.items():
                rgb, mm = view.render(scene, optical, spec)
                if (rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8
                        or mm.shape != (480, 640) or mm.dtype != np.uint16):
                    raise ValueError(f"Expected 640x480 RGB-D from {name} for {stem}")
                (out/name/"reference"/f"{stem}.jpg").write_bytes(reference)
                Image.fromarray(rgb).save(out/name/"candidate"/f"{stem}.png")
                Image.fromarray(mm).save(out/name/"depth_mm"/f"{stem}.png")
                depths.append(mm.astype(np.int32))
            delta = np.abs(depths[0]-depths[1])
            depth_sum += int(delta.sum())
            over += int((delta > 1).sum())
            count += delta.size
    report = {name: rgb_errors(out/name, frames, CAMERAS) for name in views}
    report.update(demo_sha256=DEMO_SHA256, transforms_sha256=POSE_SHA256, npu_view=npu.evidence(),
                  depth_cpu_npu=dict(mae_mm=depth_sum/count, over_1mm_fraction=over/count))
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "demo", "poses", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=range(STEPS))
    args = parser.parse_args()
    with args.demo.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DEMO_SHA256:
            parser.error("Expected the 7289160 stack_blocks X5 episode_0000001.hdf5")
    poses = read_poses(args.poses)

    import h5py
    import torch
    import torch_npu  # Register the Ascend backend.
    from port import Rig, layout_file
    from physx_stack import load_scene
    from physx_surface import StudioView
    from npu_view import NpuView

    layout = json.loads(layout_file(args.assets, "stack_blocks", 0, 0).read_bytes())
    blocks = sorted(layout["Rigid"]["block"], key=lambda b: b["label"])
    # White, dark wood and striped wood. Wrist silhouettes match the 35 mm USD meshes.
    for block, index in zip(blocks, (18, 12, 6), strict=True):
        block.update(category_idx=index, group="size1")
    meshes, _ = load_scene(GeometryOnly(), Rig("robodojo-arx-x5").profile, args.assets, layout)
    npu = NpuView(meshes, args.assets, layout, torch.device("npu:0"))
    try:
        cpu = StudioView(meshes, args.assets, layout)
        with h5py.File(args.demo, "r") as f:
            report = compare(args.out, f, poses, args.frames, cpu, npu)
        print(json.dumps({name: report[name]["overall"] for name in ("cpu", "npu")}))
    finally:
        npu.close()


if __name__ == "__main__":
    main()
