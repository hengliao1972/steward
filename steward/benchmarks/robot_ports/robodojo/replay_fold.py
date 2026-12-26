"""Run the X5 garment pilot against the public fold_clothes episode 0000002."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from check_dynamics import FIELDS, action_dict
from port import Port, Rig, layout_file
from replay_demo import rgb_errors


DEMO_SHA256 = "56604d1ae7142b2945baf4aa33e061d9f7f464383156d1d074c5f590bbc31cab"
SAMPLES = (0, 41, 47, 70, 90, 153, 176, 196, 239, 255, 264, 285)


def fitted_layout(assets):
    """Estimate the initial shirt pose and material for this recording only."""
    layout = json.loads(layout_file(assets, "fold_clothes", 0, 1).read_bytes())
    item, = layout["Garment"]["Top_Long"]
    if item["category_idx"] != 4:
        raise ValueError("Expected the Top_Long/00004 template at seed 0, layout 1")
    item["default_pos"][:2] = [.0093459, -.12748435]
    item["default_ori"] = [.9935537135334741, .018865264532844945, .0031167809751683397, -.11173811254134319]
    item["visual"]["visual_usd_path"] = "$Robodojo_ASSETS/Material/Garment/train/ChristmasTreeOrnament003_1K_JPG.usd"
    return layout


def targets(h5):
    """The recording contains next-state targets, not independent actuator inputs."""
    def rows(group):
        return np.concatenate([h5[group+"/"+key+"s"][:] for key in FIELDS], axis=1)

    actions, states = rows("action"), rows("state")
    if (h5["additional_info/frequency"][()] != 25 or actions.shape != (306, 14)
            or states.shape != actions.shape or not np.array_equal(actions[:-1], states[1:])):
        raise ValueError("Expected 305 aligned X5 transitions at 25 Hz")
    return actions[:-1]


def run(backend, profile, h5, out, all_frames):
    from PIL import Image

    layout_hash = hashlib.sha256((out/"layout.json").read_bytes()).hexdigest()
    port = Port(backend, profile, out, "fold_clothes", None, "fitted-demo-0000002", layout_hash)
    targets_25hz = targets(h5)
    views = backend.engine.view
    records, captures, times = [], [], []
    for t in range(len(targets_25hz)+1):
        if t:
            action = action_dict(targets_25hz[t-1])
            joints, gripper = {}, {}
            for side, tag in zip("LR", ("left", "right"), strict=True):
                joints.update(zip(port.arm["chains"][side], action[tag+"_arm_joint_state"], strict=True))
                gripper[side] = action[tag+"_ee_joint_state"][0]
            port.command(dict(joints=joints, gripper=gripper))
        records.append((backend.engine.vertices.copy(), list(backend.state().values()),
                        backend.engine.cloth.counts, backend.success))
        if all_frames or t in SAMPLES or t == len(targets_25hz) or backend.done:
            start = time.perf_counter()
            # Use the recorded intrinsics. Both wrist poses come from this run's X5 solver.
            images = {name: views.render(name, K=h5[f"vision/{name}/intrinsic_matrix"][()],
                                        world_from_optical=backend.camera(name)) for name in port.camera_ids}
            times.append(time.perf_counter()-start)
            for name, (rgb, mm) in images.items():
                (out/"reference"/f"{name}_{t}.jpg").write_bytes(bytes(h5[f"vision/{name}/colors"][t]))
                Image.fromarray(rgb).save(out/"candidate"/f"{name}_{t}.png")
                Image.fromarray(mm).save(out/"candidate"/f"{name}_{t}_mm.png")
            captures.append(t)
        if backend.done:
            break
    port.dump()
    vertices, joints, counts, success = zip(*records, strict=True)
    np.savez(out/"trajectory.npz", vertices=vertices, faces=views.mesh.faces, joints=joints,
             counts=counts, success=success, fps=25)
    evidence = backend.evidence()
    if (evidence["physics_steps"] != 10*(len(records)-1)
            or evidence["cloth"]["microsteps"] != 20*(len(records)-1+20)
            or evidence["render_frames"] != len(captures)*3):
        raise RuntimeError("Unexpected X5, garment or camera sample count")
    return dict(demo_sha256=DEMO_SHA256, layout_sha256=layout_hash, transitions=backend.steps,
                available_transitions=len(targets_25hz), paired_states=len(captures),
                violation=bool(backend.engine.goal.violation), terminal=bool(backend.done),
                development_success=bool(backend.success), official=False, device=evidence,
                samples=captures, readback_seconds=times, rgb=rgb_errors(out, captures, port.camera_ids))


def main():
    import h5py
    from isaac_npu import IsaacNpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all-frames", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.demo.read_bytes()).hexdigest() != DEMO_SHA256:
        parser.error("Expected fold_clothes/arx_x5/data/episode_0000002.hdf5 from revision 7289160")
    args.out.mkdir(parents=True)
    for folder in ("reference", "candidate"):
        (args.out/folder).mkdir()
    path = args.out/"layout.json"
    path.write_text(json.dumps(fitted_layout(args.assets), indent=2)+"\n", encoding="utf8")
    profile = Rig("robodojo-arx-x5").profile
    with h5py.File(args.demo, "r") as h5:
        backend = IsaacNpu(profile, args.assets, "fold_clothes", path)
        try:
            report = run(backend, profile, h5, args.out, args.all_frames)
        finally:
            backend.close()
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(report["rgb"]["overall"]))


if __name__ == "__main__":
    main()
