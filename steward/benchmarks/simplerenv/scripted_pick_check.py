"""Positive control for the SimplerEnv port: a scripted pick at the can's true position, scored by the official check.

It shows that the port's own translations (heading turn, planar arm targets, gripper, step counting) are enough to
finish an official episode inside the official step limit, independently of Steward's perception and skills. The
script reads the object's pose from the simulator, which a robot port never serves; this is an evaluator-side
check and no part of the robot interface.

Sequence, through the same ``command`` / ``wait_until`` the HTTP routes call: turn the heading to the can's
bearing, reach to its range above it, lower, close, lift. Then the official ``info["success"]`` of the last step.

The tool comes straight down. A can farther than about 0.63 m from the pivot is out of that posture's reach (the
fingers do not arrive, ``holding_after_close`` is false); Steward's own pick tilts the wrist there, this script does
not.

Usage: python scripted_pick_check.py [--key coke_h] [--idx 12,13] [--out ./pick_check_out]
Exit code 0 = every listed episode ended with official success.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simplerenv_port as P  # noqa: E402

ABOVE_M = 0.10  # height above the can's centre at which the tool arrives before it lowers
LIFT_M = 0.13  # height above the can's centre after the grasp


def run(key: str, idx: int, out: str) -> dict:
    os.makedirs(out, exist_ok=True)
    bot = P.SimplerPort(key, idx, out, 0.0)
    env = bot.env.unwrapped
    obj = getattr(env, "obj", None) or getattr(env, "episode_source_obj", None)
    p = bot.R0.T @ (np.asarray(obj.pose.p, float) - bot.p0)  # the can in the port's planar frame
    bearing, rng, z = math.atan2(p[1], p[0]), float(np.hypot(p[0], p[1])), float(p[2])
    bot.command({"gripper": "open"})
    bot.command({"base": [0.0, 0.0, bearing]})
    bot.wait_until(None, 2.0, 600.0)
    bot.command({"joints": {"reach": rng - bot.tool_offset, "lift": z + ABOVE_M, "wrist_pitch": 0.0, "wrist_roll": 0.0,
                            "wrist_yaw": 0.0}})
    bot.wait_until(None, 5.0, 600.0)
    bot.command({"joints": {"lift": z + 0.005}})
    bot.wait_until(None, 3.0, 600.0)
    bot.command({"gripper": "close"})
    holding = bot.gripper()["holding"]
    bot.command({"joints": {"lift": z + LIFT_M}})
    bot.wait_until(None, 3.0, 600.0)
    rec = {"key": key, "idx": idx, "bearing_deg": round(math.degrees(bearing), 1), "range_m": round(rng, 3),
           "holding_after_close": holding, "steps": bot.steps, "max_steps": bot.max_steps,
           "success": bool(bot.success_now)}
    try:
        bot.env.close()
    except Exception:  # noqa: BLE001 - closing the simulator is best effort; the record is already complete
        pass
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", default="coke_h", choices=("coke_h", "coke_v", "coke_s"))
    ap.add_argument("--idx", default="12", help="comma-separated episode indices in the official script's order "
                    "(default: a can straight ahead; MEASURED.md lists all 19 coke_h episodes)")
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "pick_check_out"))
    a = ap.parse_args()
    rows = [run(a.key, int(i), os.path.join(a.out, f"{a.key}_{int(i):03d}")) for i in a.idx.split(",")]
    for r in rows:
        print(json.dumps(r), flush=True)
    with open(os.path.join(a.out, "pick_check.json"), "w") as f:
        json.dump(rows, f, indent=1)
    ok = sum(r["success"] for r in rows)
    print(f"official success {ok}/{len(rows)}")
    raise SystemExit(0 if ok == len(rows) else 1)


if __name__ == "__main__":
    main()
