"""Freeze and run one fresh episode on a configured XR-Harness simulator."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def freeze(out, config):
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent / "controller"
    snapshot = out / "controller"
    snapshot.mkdir()
    manifest = {}
    for path in [*sorted(source.glob("*.py")), *sorted(source.glob("*.txt"))]:
        dest = snapshot / path.name
        shutil.copyfile(path, dest)
        manifest[path.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
        dest.chmod(0o400)
    for name, data in [("manifest", manifest), ("run", config)]:
        path = out / f"{name}.json"
        path.write_text(json.dumps(data, indent=2) + "\n")
        path.chmod(0o400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, help="Expected current simulator episode ID")
    parser.add_argument(
        "--step", required=True, type=int, help="Current step, either 0 or terminal"
    )
    parser.add_argument("--group", required=True, type=int, help="Expected RoboDojo eval_seed")
    parser.add_argument("--seed", required=True, type=int, help="New layout seed")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Expose separate observe, align, move, release and retreat instructions after pick",
    )
    parser.add_argument(
        "--assisted",
        action="store_true",
        help="Enable staged execution and explicit DS authorization of recovery views",
    )
    parser.add_argument(
        "--delegate-entry",
        action="store_true",
        help="Also ask DS before the optional entry survey. Implies --assisted.",
    )
    parser.add_argument(
        "--steady-lift",
        action="store_true",
        help="Plan a deeper rim pinch and record jaw contraction during the lift.",
    )
    parser.add_argument(
        "--track-grasp",
        action="store_true",
        help="Track mug motion in the holding wrist and refresh approach targets from RGB-D.",
    )
    parser.add_argument(
        "--rack-clearance",
        action="store_true",
        help="Screen the wrist and camera against additional visible rack surfaces.",
    )
    parser.add_argument(
        "--confirm-opening",
        action="store_true",
        help="Recheck an inconsistent post-transport width outside the rack.",
    )
    parser.add_argument(
        "--fuse-grasp",
        action="store_true",
        help="Register nearby dual-wrist depth frames outside the pin. Implies --track-grasp.",
    )
    args = parser.parse_args()
    args.track_grasp = args.track_grasp or args.fuse_grasp
    args.assisted = args.assisted or args.delegate_entry
    if not 0 <= args.step <= 800 or min(args.group, args.seed) < 0:
        parser.error("Invalid step, group or seed")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is missing")
    service = Path(os.environ["STEWARD_ROOT"])
    for p in [
        "dsh/node_modules/.bin/dsh",
        "var/dsh/robot-1/profiles/ego/package.json",
        "var/dsh/robot-1/profiles/ego/node_modules",
        "dsh/packages/dsh-tool-ego/lib/system1.js",
    ]:
        if not (service / p).exists():
            parser.error(f"Missing Steward dependency {p}")
    os.umask(0o077)
    out = args.output.resolve()
    freeze(
        out,
        dict(
            seed=args.seed,
            step=args.step,
            prev=args.episode,
            group=args.group,
            staged=args.staged or args.assisted,
            assisted=args.assisted,
            delegate_entry=args.delegate_entry,
            steady_lift=args.steady_lift,
            track_grasp=args.track_grasp,
            rack_clearance=args.rack_clearance,
            confirm_opening=args.confirm_opening,
            fuse_grasp=args.fuse_grasp,
        ),
    )
    with (out / "batch.log").open("x") as log:
        subprocess.run(
            [sys.executable, "-u", "-m", "controller.batch"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
