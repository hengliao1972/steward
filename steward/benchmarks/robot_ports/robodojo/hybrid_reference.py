"""Extract local stack_blocks records from the RoboDojo Hybrid dataset.

Source: https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes
Use data/chunk-000/file-{episode}.parquet at REVISION. The recordings used a
750-control horizon. Only layout 0 exceeded the local limit of 550. These
third-party records lack GPU solver evidence.
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


REVISION = "5db2dcf5d8edd917cb9b1ed722e5a58da97751eb"
# Standard layouts under arx_x5/0. Episode number, controls and release SHA-256.
LAYOUTS = {
    0: (116, 750, "66f1d1dc1fe2f1d70ce9d3566d40bc21b8fcb22562fcae92e8af439aed9703fa"),
    1: (117, 247, "2de2f94bd1b3b175db6608ef526f1b4d25144dddc25f450185e7dc8f373b937e"),
    2: (118, 428, "5511c1487035ff7e53e72235a338284ad6c2953dc12777e20929c82174d8e175"),
    3: (211, 271, "67546486e73499d135d03039f2528fad01f2a1299a81cc87fa20dc242fd0397e"),
}


def _extract(data, episode, n):
    steps = np.arange(n+1)
    if (not np.all(data["episode_index"] == episode) or not np.all(data["task_index"] == 38)
            or not np.array_equal(data["frame_index"], steps)
            or not np.array_equal(data["observation.control_step"], steps)
            or not np.array_equal(data["observation.physics_step"], steps*10)
            or not np.allclose(data["observation.sim_time"], steps/25, rtol=0, atol=1e-9)
            or not np.array_equal(data["action.control_step"], np.r_[steps[1:], -1])
            or not np.array_equal(data["action.valid"], steps < n)
            or not np.array_equal(data["observation.native_complete"], steps == n)):
        raise ValueError("Unexpected episode, time sequence or terminal marker")
    actions = data["action"][:-1]
    states = data["observation.state"]
    rounded = data["observation.state_npz"].astype(np.float32)
    if (actions.shape != (n, 14) or states.shape != (n+1, 14)
            or not np.isfinite(actions).all() or not np.isfinite(states).all()
            or not np.isnan(data["action"][-1]).all()
            or np.any((actions[:, 6::7] < 0) | (actions[:, 6::7] > 1))
            or not np.allclose(states[0], ([0]*6+[1])*2, rtol=0, atol=1e-9)
            or not np.array_equal(rounded, states.astype(np.float32))):
        raise ValueError("Invalid X5 controls or observations")
    return dict(actions=actions, states=states, states_npz=rounded,
                action_steps=data["action.control_step"][:-1], control_steps=data["observation.control_step"],
                physics_steps=data["observation.physics_step"], sim_time=data["observation.sim_time"],
                success=data["observation.native_success"], complete=data["observation.native_complete"],
                action_source=data["action.source"][:-1], decision_index=data["action.decision_index"][:-1])


def load_hybrid(path, layout):
    """Return 14-D controls and observations. Action k takes states[k] to states[k+1].

    Pi_05 uses six joint angles and one normalized opening per arm, left first.
    The two reported openings are commands, not measured finger positions.
    """
    if type(layout) is not int or layout not in LAYOUTS:
        raise ValueError("Expected a standard layout index from 0 to 3")
    episode, n, digest = LAYOUTS[layout]
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for layout {layout}, episode {episode} at {REVISION}")
    import pyarrow.parquet as pq

    table = pq.read_table(BytesIO(raw), use_threads=False)
    return _extract({name: np.asarray(col.to_pylist()) for name, col in zip(table.column_names, table.columns)},
                    episode, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--layout", type=int, choices=LAYOUTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = load_hybrid(args.parquet, args.layout)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **record)


if __name__ == "__main__":
    main()
