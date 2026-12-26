"""Run one of the ten fixed CPU layouts with the Universal V0 controller."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex

from steward_rsi.bench_driver import DriverConfig, dry_run_plan, run_episode


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(10), required=True)
    parser.add_argument("--port", type=int, required=True, help="First of two unused adjacent ports")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with (HERE / "results.csv").open(encoding="utf8") as f:
        case = next(row for row in csv.DictReader(f) if int(row["index"]) == args.index)
    assets = str(args.assets.resolve(strict=True)).replace("{", "{{").replace("}", "}}")
    command = shlex.join(["{python}", "-u", "{repo_root}/steward/benchmarks/robot_ports/robodojo/port.py",
                          "--assets", assets, "--backend", "cpu", "--settle-gripper",
                          "--task", "{task}", "--layout", case["layout"], "--seed", "{seed}",
                          "--port", "{port}", "--out", "{out}"])
    selector = {key: case[key] for key in ("task", "seed", "layout", "layout_sha256")}
    cfg = DriverConfig(bench="robodojo", task=case["task"], seed=int(case["seed"]),
                       port=args.port, out_dir=args.out.resolve(), repo_root=HERE.parents[3],
                       body_override="robodojo-arx-x5", seg_config=HERE.parents[2] / "config/segmentation.toml",
                       port_env={"STEWARD_BODY": "robodojo-arx-x5", "STEWARD_BENCH_RENDERER": "mujoco-cpu"},
                       port_cmd_template=command, baseline_params=dict(selector, renderer="mujoco-cpu"))
    if args.dry_run:
        print(json.dumps(dry_run_plan(cfg), indent=2))
        return 0
    os.environ.update(STEWARD_WORLD_ICL="1", STEWARD_EPISODE_HORIZON=case["limit"])
    return run_episode(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
