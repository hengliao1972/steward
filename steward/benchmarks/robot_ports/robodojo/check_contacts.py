"""Record standalone PhysX contact probes or replay their exact 16 drive targets on Ascend."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from check_dynamics import pose_errors, tracking_errors


ORIENTATION = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
JOINTS = [f"{s}_joint{i}" for s in "LR" for i in range(1, 9)]
CASES = dict(fold_neg=0, fold_pos=0, wrists=0, table=0, pick30=2, pick40=8)


def plan(rig, name, layout, start):
    """Generate the CPU commands once, without recovering from contacts."""
    if name.startswith("fold_"):
        seq = np.tile(start, (65, 1))
        end = -2.2 if name == "fold_neg" else 2.2
        seq[:, 2] = np.r_[np.linspace(0, end, 56)[1:], np.full(10, end)]
        return seq
    if name == "wrists":
        target = start.copy()
        for i, side in enumerate("LR"):
            joints, _ = rig.ik(side, rig.arm["home"], np.array([0., -.16, .95]), ORIENTATION)
            target[8*i:8*i+6] = [joints[f"{side}_joint{j}"] for j in range(1, 7)]
        return np.array([start+min(t/55, 1)*(target-start) for t in range(1, 66)])

    q = rig.arm["home"].copy()
    seq = []

    def append():
        seq.append([q[j] for j in JOINTS])

    def move(side, xy, z, steps):
        before = q.copy()
        joints, _ = rig.ik(side, q, np.array([*xy, z]), ORIENTATION)
        for t in np.linspace(0, 1, steps+1)[1:]:
            q.update({j: (1-t)*before[j]+t*target for j, target in joints.items()})
            append()

    if name == "table":
        for height in (.93, .83, .75):
            move("R", [.25, -.12], height, 40)
        return np.asarray(seq)

    block = next(b for b in layout["Rigid"]["block"] if b["label"] == "block_0")
    xy = block["default_pos"][:2]
    side = "L" if xy[0] < 0 else "R"
    for z, ticks in ((.93, 40), (.83, 18), (.785, 12)):
        move(side, xy, z, ticks)
    for i in (7, 8):
        q[f"{side}_joint{i}"] = np.interp(.39, [0, 1], rig.profile["gripper"]["scale"])
    for _ in range(8):
        append()
    move(side, xy, .83, 16)
    move(side, xy, .91, 19)
    for i in (7, 8):
        q[f"{side}_joint{i}"] = .044
    for _ in range(33):
        append()
    return np.asarray(seq)


def sample(world):
    from physx_stack import matrix

    frames = world.frames() if hasattr(world, "frames") else {k: matrix(v) for k, v in world.poses().items()}
    return dict(joints=np.array(world.positions()), blocks=np.stack([frames[f"block_{i}"] for i in range(3)]),
                tools=np.stack([frames[s+"_link6"] for s in "LR"]))


def validate(trace, name, digest):
    """Check identity, all native controls and all states, including reset."""
    if trace["layout_sha256"].item() != digest or trace["case"].item() != name:
        raise ValueError("Wrong layout or contact case")
    n = 146 if name.startswith("pick") else 120 if name == "table" else 65
    shapes = dict(targets=(n, 16), joints=(n+1, 16), blocks=(n+1, 3, 4, 4), tools=(n+1, 2, 4, 4))
    for key, shape in shapes.items():
        a = trace[key]
        if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} for {name}")
    if not np.array_equal(trace["targets"][:, [6, 14]], trace["targets"][:, [7, 15]]):
        raise ValueError("X5 finger drive targets must match")


def run(rig, assets, name, out, reference):
    from physx_stack import load_scene
    from port import layout_file

    path = layout_file(assets, "stack_blocks", 0, CASES[name])
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    layout = json.loads(raw)
    filename = name+".npz"
    if reference:
        from npu_dynamics import NpuWorld
        with np.load(reference/filename, allow_pickle=False) as data:
            recorded = dict(data)
        validate(recorded, name, digest)
        targets = recorded["targets"]
        world = NpuWorld()
    else:
        import _dojo_physx
        world = _dojo_physx.World(match_x5=True)
    try:
        load_scene(world, rig.profile, assets, layout)
        if not reference:
            targets = plan(rig, name, layout, np.asarray(world.positions()))
        states = [sample(world)]
        for row in targets:
            world.step(row.tolist())
            states.append(sample(world))
        trace = dict(case=np.array(name), layout_sha256=np.array(digest), targets=targets)
        trace.update({key: np.stack([s[key] for s in states]) for key in states[0]})
        validate(trace, name, digest)
        np.savez_compressed(out/filename, **trace)
        result = dict(steps=len(targets), layout=CASES[name], layout_sha256=digest)
        if reference:
            arms = [*range(6), *range(8, 14)]
            errors = tracking_errors(recorded["joints"][:, arms], trace["joints"][:, arms],
                                     recorded["tools"], trace["tools"])
            errors.update(pose_errors("blocks", recorded["blocks"], trace["blocks"]))
            result.update(errors=errors, kernel_sha256=world.digest)
        return result
    finally:
        world.close()


def main():
    from port import Rig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Replay this CPU recording on Ascend")
    args = parser.parse_args()
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {name: run(rig, assets, name, args.out, args.reference) for name in CASES}
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
