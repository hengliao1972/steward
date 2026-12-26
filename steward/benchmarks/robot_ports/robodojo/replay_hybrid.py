"""Replay executed X5 controls against the corresponding observation at the next tick.

Use hybrid_reference.py on a machine with PyArrow first. Neither the control
traces nor their result flags establish GPU physics or provide block poses.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from check_dynamics import action_dict, sample
from hybrid_reference import LAYOUTS, REVISION


# Pin the numeric payload independently of NumPy's ZIP container.
DIGESTS = (
    "a15fb87732db53d46660c05419461a835010d035df564e7cff1df9662d81532e",
    "1ec0693db7b5e6e0171bcdf5b0ba6a5d7654663e125946e0418482d5d3ac2cf5",
    "adfeb8a8c8446d43cbdcef3940880d6b3ae01b790635513ef4b44737e238672a",
    "3e8db64679a8fc6357dc0192fb0231c1a2831672daacddc420f8538cedd7e9f6",
)


def read_record(path, layout):
    """Check the layout, controls, measured states and native success flags."""
    n = LAYOUTS[layout][1]
    with np.load(path, allow_pickle=False) as data:
        actions = np.asarray(data["actions"], dtype="<f8")
        states = np.asarray(data["states"], dtype="<f8")
        success = np.asarray(data["success"], dtype="u1")
    if (actions.shape != (n, 14) or states.shape != (n+1, 14) or success.shape != (n+1,)
            or hashlib.sha256(actions.tobytes()+states.tobytes()+success.tobytes()).hexdigest() != DIGESTS[layout]):
        raise ValueError(f"Unexpected control record for layout {layout}")
    return actions, states, bool(success[-1])


def errors(states, joints, openings, scale):
    """Compare arms in radians and optional gripper drive readbacks in mm."""
    n = len(joints)
    arms = states[1:n+1].reshape(n, 2, 7)[..., :6]
    delta = joints.reshape(n, 2, 8)[..., :6] - arms
    report = dict(arm_rms_rad=float(np.sqrt(np.mean(delta**2))),
                  arm_peak_rad=float(np.max(abs(delta))),
                  peak_step=int(np.argmax(abs(delta)) // 12 + 1))
    if openings is not None:
        targets = scale[0] + (scale[1]-scale[0]) * states[1:n+1, 6::7]
        report["drive_rms_mm"] = float(1000 * np.sqrt(np.mean((openings-targets)**2)))
    return report


def run(backend, actions, states, npu, scale):
    """Stop at the first terminal state and score only the executed prefix."""
    if backend.steps or backend.done:
        raise ValueError("Expected a fresh X5 episode")
    samples, openings = [], []
    start = time.monotonic()
    for i, row in enumerate(actions, 1):
        backend.step(action_dict(row))
        if backend.steps != i:
            raise RuntimeError("Expected one control tick per action")
        samples.append(sample(backend))
        if npu:
            openings.append(backend.engine.world.drive_openings())
        if backend.done:
            break
    elapsed = time.monotonic() - start
    trace = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    if npu:
        trace["openings"] = np.stack(openings)
    report = errors(states, trace["joints"], trace.get("openings"), scale)
    report.update(controls=len(samples), available=len(actions), seconds=elapsed, stacked=bool(backend.success))
    if npu:
        from compare_isaac import validate_evidence
        report["device"] = backend.evidence()
        validate_evidence("isaac-npu", report["device"], len(samples), 0)
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--layout", type=int, choices=LAYOUTS, required=True)
    parser.add_argument("--backend", choices=("isaac-cpu", "isaac-npu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actions, states, recorded = read_record(args.record, args.layout)
    from port import Rig, layout_file
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(assets, "stack_blocks", 0, args.layout)
    args.out.mkdir(parents=True, exist_ok=False)
    npu = args.backend == "isaac-npu"
    if npu:
        from isaac_npu import IsaacNpu
        backend = IsaacNpu(profile, assets, "stack_blocks", path)
    else:
        from isaac_cpu import IsaacCpu
        backend = IsaacCpu(profile, assets, "stack_blocks", path, match_x5=True)
    try:
        report, trace = run(backend, actions, states, npu, profile["gripper"]["scale"])
    finally:
        backend.close()
    report.update(backend=args.backend, match_x5=not npu, revision=REVISION, layout=args.layout,
                  episode=LAYOUTS[args.layout][0], recorded_success=recorded)
    np.savez_compressed(args.out / "trace.npz", **trace)
    summary = json.dumps(report, allow_nan=False, indent=2)
    (args.out / "report.json").write_text(summary+"\n")
    print(summary)


if __name__ == "__main__":
    main()
