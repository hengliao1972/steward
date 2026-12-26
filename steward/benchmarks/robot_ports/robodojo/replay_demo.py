"""Replay the official RoboDojo stack_blocks/arx_x5 demonstration 0000000 (7289160).

The HDF5 records 25 Hz state targets, not native 250 Hz drive commands. Its
266 paired transitions support arm and flange tracking measurements. Initial
block locations are estimates from the first RGB image. Block trajectories,
individual finger encoders, depth and solver telemetry have no reference in
this file. This is a development comparison, never an evaluation episode.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from check_dynamics import FIELDS, action_dict, sample, tracking_errors


DEMO_SHA256 = "b5a7bca9b023ba6c65b3b81b52fbb2c0e87764cd8711be7f9a661fffd33a8cfc"
# Top face centres in the first head image. Projecting the 35 mm USD meshes
# into wrist views 35, 120 and 197 gives the observed 240 x 246 px silhouettes.
BLOCKS = ((9, 435., 230.), (15, 150.5, 223.5), (6, 119.5, 273.5))
EDGE_M = .035
FRAMES = (0, 35, 52, 64, 120, 145, 197, 210, 240, 266)


def demonstration(h5):
    """Join control t to measured state t+1. The last target has no measured successor."""
    from scipy.spatial.transform import Rotation

    def rows(group):
        return np.concatenate([h5[group+"/"+key+"s"][:] for key in FIELDS], axis=1)

    actions, states = rows("action"), rows("state")
    if (h5["additional_info/frequency"][()] != 25 or actions.shape != (267, 14)
            or not np.array_equal(actions[:-1], states[1:])):
        raise ValueError("Expected the aligned 25 Hz demonstration with 266 observed transitions")
    poses = np.stack([h5["state/"+tag+"_ee_poses"][:] for tag in ("left", "right")], axis=1)
    tools = np.tile(np.eye(4), (len(states), 2, 1, 1))
    tools[..., :3, 3] = poses[..., :3]
    rot = Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4))
    tools[..., :3, :3] = rot.as_matrix().reshape(len(states), 2, 3, 3)
    return actions[:-1], states[:, [*range(6), *range(7, 13)]], tools


def estimate_layout(template, head):
    """Intersect calibrated rays through annotated top faces with the plane above the table."""
    layout = json.loads(template.read_bytes())
    k = head["intrinsic_matrix"][()]
    pose = head["extrinsic_matrix"][0] @ np.diag([1., -1., -1., 1.])
    table = layout["Table"]
    surface = table["default_pos"][2] + table["scale"][2]/2
    blocks = sorted(layout["Rigid"]["block"], key=lambda item: item["label"])
    for block, (index, u, v) in zip(blocks, BLOCKS, strict=True):
        ray = pose[:3, :3] @ np.linalg.solve(k, [u, v, 1.])
        p = pose[:3, 3] + ray * ((surface + EDGE_M - pose[2, 3])/ray[2])
        p[2] -= EDGE_M/2
        block.update(category_idx=index, group="size1", default_pos=p.tolist(), default_ori=[1, 0, 0, 0])
    return layout


def rgb_errors(out, frames, cameras):
    """Compare raw RGB at matching indices. Pooled PSNR uses pooled MSE, with null for perfect matches."""
    from PIL import Image

    def metrics(errors):
        mae, mse = np.mean(errors, axis=0)
        return dict(pairs=len(errors), mae_255=float(mae), psnr_db=float(10*np.log10(255**2/mse)) if mse else None)

    by_camera, by_step, pooled = {}, {t: {} for t in frames}, []
    for name in cameras:
        errors = []
        for t in frames:
            with (Image.open(out/"reference"/f"{name}_{t}.jpg") as ref,
                  Image.open(out/"candidate"/f"{name}_{t}.png") as actual):
                if ref.size != (640, 480) or actual.size != ref.size or ref.mode != "RGB" or actual.mode != "RGB":
                    raise ValueError(f"Expected two 640x480 RGB frames for {name} at step {t}")
                delta = np.asarray(actual, dtype=np.float64) - np.asarray(ref)
            pair = np.abs(delta).mean(), np.square(delta).mean()
            by_step[t][name] = metrics([pair])
            errors.append(pair)
        by_camera[name] = metrics(errors)
        pooled.extend(errors)
    return dict(overall=metrics(pooled), cameras=by_camera, frames=by_step)


def run(backend, profile, h5, out, *, all_frames=False):
    from PIL import Image
    from port import Port

    actions, arms, tools = demonstration(h5)
    port = Port(backend, profile, out, "stack_blocks", None, "estimated-demo-0000000")
    for folder in ("reference", "candidate"):
        (out/folder).mkdir()
    states, frames = [], []
    for t in range(len(actions)+1):
        if t:
            if backend.done:
                break
            backend.step(action_dict(actions[t-1]))
        if backend.steps != t:
            raise RuntimeError("Expected one simulator step per 25 Hz action")
        states.append(sample(backend))
        if all_frames or t in FRAMES or backend.done:
            frames.append(t)
            for name in port.camera_ids:
                encoded = h5["vision/"+name+"/colors"][t]
                (out/"reference"/f"{name}_{t}.jpg").write_bytes(bytes(encoded))
                rgb, _ = backend.capture(name, port.specs[name])
                Image.fromarray(rgb).save(out/"candidate"/f"{name}_{t}.png")
    port.dump()
    n = len(states)
    measured = {key: np.stack([s[key] for s in states]) for key in states[0]}
    q = measured["joints"][:, [*range(6), *range(8, 14)]]
    errors = tracking_errors(arms[:n], q, tools[:n], measured["tools"])
    np.savez_compressed(out/"trace.npz", actions=actions[:n-1], reference_arm=arms[:n],
                        reference_tools=tools[:n], **measured)
    return dict(demo_sha256=DEMO_SHA256, available_steps=len(actions), steps=n-1,
                paired_states=n, complete=n == len(arms), frames=frames, tracking_errors=errors,
                estimated_layout=True, block_edge_m=EDGE_M, development_success=bool(backend.success),
                final_block_xyz_m=measured["blocks"][-1, :, :3, 3].tolist(),
                rgb=rgb_errors(out, frames, port.camera_ids),
                leaderboard_eligible=False)


def main():
    import h5py
    from port import Rig, layout_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("isaac-cpu", "isaac-npu"))
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--all-frames", action="store_true", help="Compare every state until termination")
    args = parser.parse_args()
    with args.demo.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DEMO_SHA256:
            raise ValueError("Image annotations require the 7289160 stack_blocks demonstration 0000000")
    profile = Rig("robodojo-arx-x5").profile
    template = layout_file(args.assets, "stack_blocks", 0, 0)
    args.out.mkdir(parents=True, exist_ok=False)
    with h5py.File(args.demo, "r") as h5:
        layout = estimate_layout(template, h5["vision/cam_head"])
        path = args.out/"estimated_layout.json"
        path.write_text(json.dumps(layout, indent=2, allow_nan=False)+"\n")
        if args.backend == "isaac-cpu":
            from isaac_cpu import IsaacCpu
            backend = IsaacCpu(profile, args.assets, "stack_blocks", path)
        else:
            from isaac_npu import IsaacNpu
            backend = IsaacNpu(profile, args.assets, "stack_blocks", path, device=0)
        try:
            report = run(backend, profile, h5, args.out, all_frames=args.all_frames)
            report["backend"] = args.backend
            if args.backend == "isaac-npu":
                from compare_isaac import validate_evidence
                report["evidence"] = backend.evidence()
                validate_evidence(args.backend, report["evidence"], report["steps"], len(report["frames"]))
        finally:
            backend.close()
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out/"report.json").write_text(result+"\n")
    print(result)


if __name__ == "__main__":
    main()
