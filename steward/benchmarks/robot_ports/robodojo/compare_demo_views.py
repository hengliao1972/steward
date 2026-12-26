"""Compare CPU and Ascend images against frozen RoboDojo X5 episode 0000001 (7289160).

Run compare_demo_views.py --assets Assets --demo episode_0000001.hdf5
--poses episode_0000001-poses.npz --out NEW_DIR. Add --frames 0 35 for a subset.
Requires the CPU raster extension and Ascend T2. Only --verify-replay runs dynamics.

All links, blocks and optical frames come from the same Ascend simulation tick.
The recorded openings are drive commands. They cannot determine contact poses.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from replay_demo import rgb_errors


DEMO_SHA256 = "7169c78365248b83d091b0e38127e454362cd1059f562f9b5f904e05ff3f8775"
POSE_SHA256 = "8057c7d7b2f89a0d392954aa1899a533db88136f3af6a68dc0bdef0f3057c031"
CAMERA_SHA256 = "f068273d9315943fbc52c9dc36c82d88111c35beb4565cb011b7f11f79a27058"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
LINKS = ("base_link", *(f"link{i}" for i in range(1, 9)), "camera_base", "camera")
NAMES = ("table", "block_0", "block_1", "block_2", "camera_stand",
         *(f"{side}_{name}" for side in "LR" for name in LINKS))
STEPS = 268


def read_poses(path):
    """Pin world-from-body and world-from-optical transforms from one trajectory."""
    with np.load(path, allow_pickle=False) as data:
        if "cameras" not in data or data["names"].tolist() != list(NAMES):
            raise ValueError("Use the frozen episode 0000001 archive with synchronized cameras")
        poses, cameras = data["frames"], data["cameras"]
    for array, keys, digest in ((poses, NAMES, POSE_SHA256), (cameras, CAMERAS, CAMERA_SHA256)):
        if (array.shape != (STEPS, len(keys), 4, 4) or array.dtype != np.dtype("<f8")
                or not np.isfinite(array).all() or hashlib.sha256(array.tobytes()).hexdigest() != digest):
            raise ValueError("Expected the frozen episode 0000001 X5 transforms in their original order")
    return poses, cameras


def verify_replay(recording, layout, profile, assets, poses, cameras):
    """Check every frozen transform against the device after reset and 267 actions."""
    from check_dynamics import FIELDS, action_dict
    from npu_dynamics import NpuWorld
    from physx_stack import StackScene

    class Replay(StackScene):
        def body_frames(self):
            return self.world.frames()

    actions = np.column_stack([recording["action/" + key + "s"][:-1] for key in FIELDS])
    with TemporaryDirectory() as directory:
        path = Path(directory) / "layout.json"
        path.write_text(json.dumps(layout))
        scene = Replay(profile, assets, "stack_blocks", path, NpuWorld, lambda *args: None)
        try:
            for t in range(STEPS):
                if t:
                    scene.step(action_dict(actions[t-1]))
                if int(scene.world.host[0]) != 10 * t:
                    raise RuntimeError(f"Unexpected physics step at frame {t}")
                actual = np.stack([scene.frames[name] for name in NAMES])
                optical = np.stack([scene.camera(camera) for camera in CAMERAS])
                np.testing.assert_allclose(actual, poses[t], atol=1.e-6, rtol=0, err_msg=f"body frame {t}")
                np.testing.assert_allclose(optical, cameras[t], atol=1.e-6, rtol=0, err_msg=f"camera frame {t}")
        finally:
            scene.close()


class GeometryOnly:
    """Skip collision and articulation registration while loading the shared USD meshes."""
    def box(self, *args):
        pass

    def arm(self, *args):
        pass


def compare(out, recording, poses, cameras, frames, cpu, npu):
    """Use the recorded intrinsics with synchronized simulated camera mounts."""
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
        for index, camera in enumerate(CAMERAS):
            source = recording["vision/"+camera]
            optical = cameras[t, index]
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
    report.update(demo_sha256=DEMO_SHA256, transforms_sha256=POSE_SHA256, cameras_sha256=CAMERA_SHA256,
                  npu_view=npu.evidence(),
                  depth_cpu_npu=dict(mae_mm=depth_sum/count, over_1mm_fraction=over/count))
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "demo", "poses", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=range(STEPS))
    parser.add_argument("--verify-replay", action="store_true")
    args = parser.parse_args()
    with args.demo.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DEMO_SHA256:
            parser.error("Expected the 7289160 stack_blocks X5 episode_0000001.hdf5")
    poses, cameras = read_poses(args.poses)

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
    for block, index, pose in zip(blocks, (18, 12, 6), poses[0, 1:4], strict=True):
        block.update(category_idx=index, group="size1", default_pos=pose[:3, 3].tolist(), default_ori=[1, 0, 0, 0])
    profile = Rig("robodojo-arx-x5").profile
    if args.verify_replay:
        with h5py.File(args.demo, "r") as f:
            verify_replay(f, layout, profile, args.assets, poses, cameras)
    meshes, _ = load_scene(GeometryOnly(), profile, args.assets, layout)
    npu = NpuView(meshes, args.assets, layout, torch.device("npu:0"))
    try:
        cpu = StudioView(meshes, args.assets, layout)
        with h5py.File(args.demo, "r") as f:
            report = compare(args.out, f, poses, cameras, args.frames, cpu, npu)
        print(json.dumps({name: report[name]["overall"] for name in ("cpu", "npu")}))
    finally:
        npu.close()


if __name__ == "__main__":
    main()
