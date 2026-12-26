"""Development-only paired dynamics check for the known-pose stack_blocks trajectory.

Capture requires the isaac-cpu test environment. Replay the same 25 Hz targets
with replay(backend, reference) in the candidate's environment. Each numeric
archive contains actions [434,14] and 435 states including reset. For each side
(left then right), actions store six radians and one normalized opening, joints
store six radians and two finger positions in metres. Blocks 0..2 and tools
L_link6, R_link6 are 4x4 local-to-world matrices with translation in metres.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


EVENTS = {"start": 0, "lift0": 113, "placed0": 200, "lift1": 306, "placed1": 383, "stack": 434}
STEPS = EVENTS["stack"]
FIELDS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def action_dict(row):
    """Decode a row into the four raw RoboDojo targets without scaling the gripper."""
    row = np.asarray(row, dtype=float)
    if row.shape != (14,) or not np.isfinite(row).all() or np.any((row[6::7] < 0) | (row[6::7] > 1)):
        raise ValueError("Expected 14 finite targets with normalized gripper openings")
    return dict(zip(FIELDS, (row[:6].tolist(), [float(row[6])], row[7:13].tolist(), [float(row[13])]), strict=True))


def sample(backend):
    """Copy encoder measurements and world transforms before the next update."""
    q = backend.state()
    frames = getattr(backend, "engine", backend).frames
    return dict(
        joints=np.array([q[f"{s}_joint{i}"] for s in "LR" for i in range(1, 9)]),
        blocks=np.stack([frames[f"block_{i}"] for i in range(3)]),
        tools=np.stack([frames[s+"_link6"] for s in "LR"]),
    )


def _checked(data):
    shapes = dict(actions=(STEPS, 14), joints=(STEPS+1, 16), blocks=(STEPS+1, 3, 4, 4), tools=(STEPS+1, 2, 4, 4))
    arrays = {}
    for key, shape in shapes.items():
        value = np.asarray(data[key], dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Expected finite {key} of shape {shape}")
        if key in ("blocks", "tools"):
            r = value[..., :3, :3]
            if not (np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-5)
                    and np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4)
                    and np.allclose(np.linalg.det(r), 1, atol=1e-4)):
                raise ValueError(f"Expected rigid local-to-world transforms for {key}")
        arrays[key] = value
    grip = arrays["actions"][:, 6::7]
    if np.any((grip < 0) | (grip > 1)):
        raise ValueError("Expected normalized gripper openings")
    return arrays


class _Recorder:
    def __init__(self, backend):
        if backend.steps != 0:
            raise ValueError("Expected a fresh stack_blocks backend")
        self.backend = backend
        self.actions = []
        self.states = [sample(backend)]

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def step(self, action):
        if self.backend.done:
            raise RuntimeError(f"Episode terminated after {len(self.actions)} of {STEPS} controls")
        row = np.concatenate([action[key] for key in FIELDS])
        self.backend.step(action)
        self.actions.append(row)
        if self.backend.steps != len(self.actions):
            raise RuntimeError("Expected exactly one backend control step per action")
        self.states.append(sample(self.backend))

    def arrays(self):
        states = {k: np.stack([s[k] for s in self.states]) for k in self.states[0]}
        return _checked(dict(actions=np.stack(self.actions), **states))


def replay(backend, reference):
    """Run all reference controls on a fresh backend. The caller owns backend.close()."""
    actions = _checked(reference)["actions"]
    recorder = _Recorder(backend)
    for row in actions:
        recorder.step(action_dict(row))
    return recorder.arrays()


def events(data):
    """Measure the two pickups and final placement at the reference script's control indices."""
    xyz = data["blocks"][..., :3, 3]
    records = {}
    for label, t in EVENTS.items():
        records[label] = dict(step=t, xyz_m=xyz[t].tolist(), right_gap_m=float(data["joints"][t, 14:].sum()))
        if label.startswith("lift"):
            i = int(label[-1])
            records[label]["lift_m"] = float(xyz[t, i, 2] - xyz[0, i, 2])
    records["stack"]["xy_spread_m"] = float(np.ptp(xyz[-1, :, :2], axis=0).max())
    return records


def _error(values):
    return dict(rms=float(np.sqrt(np.mean(values**2))), max=float(values.max()),
                worst_step=int(values.max(axis=1).argmax()))


def tracking_errors(reference_arm, candidate_arm, reference_tools, candidate_tools):
    """Compare physical arm joints and flange poses, independent of the gripper commands."""
    errors = dict(arm_rad=_error(np.abs(reference_arm - candidate_arm)))
    errors.update(pose_errors("tools", reference_tools, candidate_tools))
    return errors


def pose_errors(key, a, b):
    """Measure position and orientation error by time step and body index."""
    x, y = a[..., :3, :], b[..., :3, :]
    distance = np.linalg.norm(x[..., 3] - y[..., 3], axis=-1)
    r = x[..., :3].swapaxes(-1, -2) @ y[..., :3]
    # atan2 is stable near zero for transforms stored with single precision.
    s = np.linalg.norm((r-r.swapaxes(-1, -2))[..., [2, 0, 1], [1, 2, 0]], axis=-1)
    c = np.trace(r, axis1=-2, axis2=-1) - 1
    return {key+"_mm": _error(1000 * distance), key+"_deg": _error(np.rad2deg(np.arctan2(s, c)))}


def compare(reference, candidate):
    """Summarize errors at all 435 states, pairing objects by ID and rejecting changed inputs."""
    a, b = _checked(reference), _checked(candidate)
    if not np.array_equal(a["actions"], b["actions"]):
        raise ValueError("Cannot compare different control actions")
    arms = [*range(6), *range(8, 14)]
    errors = tracking_errors(a["joints"][:, arms], b["joints"][:, arms], a["tools"], b["tools"])
    errors["finger_mm"] = _error(1000 * np.abs(a["joints"] - b["joints"])[:, [6, 7, 14, 15]])
    errors.update(pose_errors("blocks", a["blocks"], b["blocks"]))
    return dict(steps=STEPS, errors=errors, reference=events(a), candidate=events(b))


def capture(out, *, match_x5=False):
    """Run the existing CPU regression once, preserving its RGB-D and checkpoint evidence."""
    if not __debug__:
        raise RuntimeError("CPU capture requires enabled test assertions")
    from isaac_cpu import IsaacCpu
    from port import Rig, layout_file
    from test_physx import exercise

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    path = layout_file(assets, "stack_blocks", 0, 0)
    saved = json.loads(path.read_bytes())
    positions = {o["label"]: np.array(o["default_pos"]) for o in saved["Rigid"]["block"]}
    out.mkdir(parents=True, exist_ok=False)
    backend = IsaacCpu(rig.profile, assets, "stack_blocks", path, match_x5=match_x5)
    try:
        recorder = _Recorder(backend)
        exercise(recorder, rig, positions, out)
        trace = json.loads((out/"trace.json").read_bytes())
        if {item["label"]: item["step"] for item in trace} != EVENTS:
            raise RuntimeError("The known-pose control schedule changed")
        reference = recorder.arrays()
        np.savez_compressed(out/"reference.npz", **reference)
        return dict(backend="isaac-cpu", match_x5=match_x5, steps=STEPS, events=events(reference))
    finally:
        backend.close()


def replay_npu(path, out):
    """Replay the unmodified targets and retain all states and device counters."""
    import time
    from isaac_npu import IsaacNpu
    from port import Rig, layout_file
    from compare_isaac import validate_evidence

    with np.load(path, allow_pickle=False) as data:
        reference = _checked(data)
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    layout = layout_file(assets, "stack_blocks", 0, 0)
    out.mkdir(parents=True, exist_ok=False)
    backend = IsaacNpu(rig.profile, assets, "stack_blocks", layout)
    try:
        start = time.monotonic()
        candidate = replay(backend, reference)
        elapsed = time.monotonic()-start
        evidence = backend.evidence()
        validate_evidence("isaac-npu", evidence, STEPS, 0)
        report = dict(compare(reference, candidate), evidence=evidence, seconds=elapsed,
                      development_success=backend.success, leaderboard_eligible=False)
        np.savez_compressed(out/"candidate.npz", **candidate)
        (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        return report
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture")
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--match-x5", action="store_true",
                        help="Use RoboDojo X5 interpolation, finger limits, drive and contact settings for diagnostics")
    run = commands.add_parser("replay-npu")
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    paired = commands.add_parser("compare")
    paired.add_argument("--reference", type=Path, required=True)
    paired.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        report = capture(args.out, match_x5=args.match_x5)
    elif args.command == "replay-npu":
        report = replay_npu(args.reference, args.out)
    else:
        with np.load(args.reference) as a, np.load(args.candidate) as b:
            report = compare(a, b)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
