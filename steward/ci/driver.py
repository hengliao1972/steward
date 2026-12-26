"""Run the reviewed validation selector with Steward's external benchmark driver."""

from argparse import Namespace
import json
import os
from pathlib import Path
import shlex
import sys

# This entry point runs only inside the disposable container.
sys.path.insert(0, str(Path(__file__).parent))
import cases


def configuration(group, index, checkout, root):
    from steward import benchmark
    from steward_rsi.bench_driver import DriverConfig

    args = Namespace(bench_root=root, split="validation", split_version="v2")
    root, scenes, _ = benchmark._catalog(args)
    row = benchmark._select(root, scenes, args.split, group, args.split_version)[index]
    spec = scenes[group]
    overrides = [f"seed={cases.KITCHENS[index]}"] if group == "robocasa" else []
    if overrides and "seed" in row["fixed"]:
        raise ValueError("Cannot override a fixed seed")
    params = benchmark._parameters(row, overrides)
    row.update(params=params, mode="agent", renderer="native")
    cases.check_selection(group, index, row)
    body = spec.get("suite_bodies", {}).get(params.get("suite"), spec["body"])
    values = dict(params, root=str(root), python=str(root / spec["python"]), body=body)
    env = {k: v.format_map(values) for k, v in spec.get("env", {}).items()}
    env.update(STEWARD_BODY=body, STEWARD_BENCH_RENDERER="native")
    # The v2 catalog owns the adapter, working directory, body and split flags.
    argv = ["env", "-C", str(root), *(a.format_map(values) for a in spec["port"]),
            "--port", "{port}", "--out", "{out}"]
    return DriverConfig(
        bench=group, task=cases.CASES[group][index],
        seed=int(params.get("seed", params.get("key", params.get("init", 0)))),
        repo_root=checkout.parent, out_dir=Path("/tmp/results/episode"), port=18660,
        body_override=body, port_env=env, port_cmd_template=shlex.join(argv),
        seg_config=checkout / "config/segmentation.toml", dsh_template=Path(os.environ["DSH_HOME"]),
    )


def run(group, index):
    checkout = Path("/tmp/steward")
    sys.path.extend([str(checkout / "src"), str(checkout / "rsi/src")])
    from steward_rsi.bench_driver import run_episode

    cfg = configuration(group, index, checkout, Path("/home/steward-benchmarks"))
    code = run_episode(cfg)
    result = json.loads((cfg.out_dir / "eval.json").read_bytes())
    reason = result["endReason"]
    if code or result.get("infra_error"):
        print("Driver failure:", reason, flush=True)
        for name in ("port.log", "ego.log", "dsh.stderr.log"):
            path = cfg.out_dir / "logs" / name
            if path.is_file():
                print(path.read_bytes()[-1200:].decode(errors="replace"))
        return 1
    verdict = cases.verdict(result)
    print("STEWARD_METRICS " + json.dumps({
        "steps": result.get("steps", result.get("take_action_cnt")),
        "limit": result.get("horizon_steps", result.get("step_lim")),
    }), flush=True)
    return verdict


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], int(sys.argv[2])))
