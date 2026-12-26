"""Serve a single RoboDojo scene on Steward's robot HTTP interface."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3] / "src")]
from robotwin_port import CalibratedCameras, Unsupported, serve
from steward.ego.lite_port_motion import Rig


def layout_file(assets, task, seed, layout):
    if not re.fullmatch("[a-z][a-zA-Z0-9_]*", task) or min(seed, layout) < 0:
        raise ValueError("Expected a RoboDojo task and nonnegative seed and layout")
    path = assets / "Eval_Layout/RoboDojo/arx_x5" / str(seed) / f"{task}_{layout}.json"
    return path.resolve(strict=True)


def bounded(x, lo, hi):
    if type(x) not in (int, float) or not lo <= x <= hi:
        raise Unsupported(f"Expected a number in [{lo}, {hi}]")
    return float(x)


def camera_specs(profile):
    """Use the same optical intrinsics for the HTTP port and offline captures."""
    specs = {}
    for c in profile["cameras"]:
        w, h = c["width"], c["height"]
        f = h / (2 * math.tan(math.radians(c["fovy"]) / 2))
        k = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])
        specs[c["id"]] = dict(width=w, height=h, fovy=c["fovy"], K=k)
    return specs


class Port(CalibratedCameras):
    def __init__(self, backend, profile, out, task, seed, layout, layout_sha256=None, *, settle_gripper=False):
        self.backend = backend
        self.settle_gripper = settle_gripper
        self.profile = profile
        self.arm = profile["arms"][0]
        self.targets = backend.state()
        self.grip = {side: self.opening(self.targets, side) for side in "LR"}
        self.episode = uuid.uuid4().hex
        self.out = out
        self.metadata = dict(task=task, seed=seed, layout=layout, renderer=backend.renderer,
                             episode=self.episode, official=backend.official, layout_sha256=layout_sha256,
                             leaderboard_eligible=False)
        self.failed = False
        self.offset = 0.
        self.cams = self
        self.specs = camera_specs(profile)
        self.camera_ids = list(self.specs)
        self.frames = {}
        self.dump()

    @property
    def stamp(self):
        return self.offset + self.backend.steps / 25

    def dump(self):
        b = self.backend
        record = dict(self.metadata, steps=b.steps, limit=b.limit, done=b.done, instruction=b.instruction,
                      success=bool(b.official and b.success))
        if not b.official:
            record["development_success"] = None if self.failed else b.success
        if self.failed:
            record.update(success=None, done=True, invalid=True, infra_error=True)
        elif hasattr(b, "evidence"):
            record["evidence"] = b.evidence()
        tmp = self.out / "eval.tmp"
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(self.out / "eval.json")

    def identity(self):
        return dict(robotId="robot-1", embodiment=self.profile["id"], benchmarkRobot="arx_x5",
                    base=self.profile["base"], joints=self.arm["chains"]["L"] + self.arm["chains"]["R"],
                    grippers=dict(left="L_link6", right="R_link6"), cameras=self.camera_ids,
                    action="Dual X5 joint positions and normalized gripper openings at 25 Hz")

    def opening(self, joints, side):
        width = (joints[side+"_joint7"] + joints[side+"_joint8"]) / 2
        return float(np.interp(width, self.profile["gripper"]["scale"], [0, 1]))

    def _require_observation(self):
        if self.failed:
            raise Unsupported("Cannot observe an invalid episode")

    def proprioception(self):
        self._require_observation()
        joints = self.backend.state()
        grippers = {}
        cloth = self.backend.cloth_grasps() if hasattr(self.backend, "cloth_grasps") else None
        for side, target in self.grip.items():
            gap = joints[side+"_joint7"] + joints[side+"_joint8"]
            holding = cloth[side] > 0 if cloth is not None else target < .5 and gap > .004
            grippers[side+"_link6"] = dict(value=target, driveValue=self.opening(joints, side),
                                          openingM=max(0., gap), state="open" if target >= .5 else "closed",
                                          holding=bool(holding), holdingHandle=False)
        return dict(stamp=self.stamp, episode=self.episode, joints=joints, grippers=grippers,
                    odometry=dict(x=0., y=0., yaw=0., sigma=dict(pos=0., yaw=0.)))

    def sensors(self):
        cameras = [dict(id=name, intrinsics={k: spec[k] for k in ("width", "height", "fovy")},
                        intrinsic_cv=spec["K"].tolist(), extrinsic_cv=np.linalg.inv(self.pose_cv(name)).tolist(),
                        mount="static" if name == "cam_head" else "wrist") for name, spec in self.specs.items()]
        return dict(self.proprioception(), cameras=cameras, imaging="rgbd", masks=False,
                    imagingInfo=dict(renderer=self.backend.renderer, depth="mm"))

    def pose_cv(self, cid):
        self._require_observation()
        return self.backend.camera(cid)

    def frame(self, cid):
        self._require_observation()
        if cid not in self.frames:
            self.frames[cid] = self.backend.capture(cid, self.specs[cid])
            if hasattr(self.backend, "evidence"):
                self.dump()
        return self.frames[cid]

    def capture(self):
        return {cid: self.frame(cid) for cid in self.camera_ids}

    def command(self, cmd):
        if self.failed or self.backend.done:
            raise Unsupported("Episode finished")
        if not isinstance(cmd, dict) or set(cmd) - {"joints", "gripper"}:
            raise Unsupported("Use joints and/or gripper")
        joints, grips = cmd.get("joints", {}), cmd.get("gripper", {})
        if not isinstance(joints, dict) or not isinstance(grips, dict) or not (joints or grips):
            raise Unsupported("Provide at least one joint or gripper target")
        targets, grip = self.targets.copy(), self.grip.copy()
        for key, value in joints.items():
            if key not in self.identity()["joints"]:
                raise Unsupported(f"Unknown arm joint {key}")
            targets[key] = bounded(value, *self.arm["limits"][key])
        aliases = {"L_link6": "L", "R_link6": "R", "left": "L", "right": "R"}
        mapped = {aliases.get(key, key): value for key, value in grips.items()}
        if len(mapped) != len(grips):
            raise Unsupported("Specify each gripper only once")
        for side, value in mapped.items():
            if side not in grip:
                raise Unsupported("Gripper must be L or R")
            grip[side] = 1. if value == "open" else 0. if value == "close" else bounded(value, 0., 1.)
        start = self.backend.steps
        changed = [s for s in mapped if abs(grip[s] - self.grip[s]) > .1]
        self._advance(targets, grip)
        if self.settle_gripper and changed:
            def gaps():
                joints = self.backend.state()
                return np.array([joints[s+"_joint7"] + joints[s+"_joint8"] for s in changed]).clip(min=0.)

            previous = gaps()
            for _ in range(3):
                if self.backend.done:
                    break
                self._advance(targets, grip)
                current = gaps()
                if np.max(abs(current - previous)) < .001:
                    break
                previous = current
        if self.settle_gripper:
            record = dict(cmd=cmd, steps=self.backend.steps, grippers=self.proprioception()["grippers"])
            with (self.out / "commands.jsonl").open("a", encoding="utf8") as stream:
                print(json.dumps(record), file=stream)
        return dict(ok=True, t=self.stamp, steps=self.backend.steps, simSteps=self.backend.steps-start)

    def _advance(self, targets, grip):
        action = {}
        for side, tag in zip("LR", ("left", "right")):
            action[tag+"_arm_joint_state"] = [targets[k] for k in self.arm["chains"][side]]
            action[tag+"_ee_joint_state"] = [grip[side]]
        try:
            self.backend.step(action)
            self.targets, self.grip, self.frames = targets, grip, {}
            self.dump()
        except Exception:
            # The simulator may already have advanced. Never retry an uncertain action.
            self.failed = True
            self.frames.clear()
            self.dump()
            raise

    def wait_until(self, until, seconds, wall_timeout):
        target = (self.stamp if until is None else until) + seconds
        if not math.isfinite(target):
            raise Unsupported("Expected a finite clock time")
        self.offset += max(0., target - self.stamp)
        return self.stamp

    def telemetry(self, body):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cpu-usd", "isaac", "physx", "isaac-cpu", "isaac-npu"),
                        required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--task", default="stack_blocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settle-gripper", action="store_true",
                        help="CPU V0 evaluation: count up to three settling actions and log commands")
    args = parser.parse_args()
    if args.settle_gripper and args.backend != "cpu":
        parser.error("--settle-gripper requires --backend cpu")
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(args.assets, args.task, args.seed, args.layout)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.backend == "cpu":
        from cpu import Cpu
        backend = Cpu(profile, args.assets, args.task, path)
    elif args.backend == "cpu-usd":
        from usd_scene import UsdCpu
        backend = UsdCpu(profile, args.assets, args.task, path)
    elif args.backend == "physx":
        from physx_stack import PhysxStack
        backend = PhysxStack(profile, args.assets, args.task, path)
    elif args.backend == "isaac-cpu":
        from isaac_cpu import IsaacCpu
        backend = IsaacCpu(profile, args.assets, args.task, path)
    elif args.backend == "isaac-npu":
        from isaac_npu import IsaacNpu
        backend = IsaacNpu(profile, args.assets, args.task, path, device=0)
    else:
        from isaac import Isaac
        backend = Isaac(args.source, args.task, args.seed, path, out)
    try:
        serve(Port(backend, profile, out, args.task, args.seed, args.layout, digest,
                   settle_gripper=args.settle_gripper), port=args.port,
              banner=f"RoboDojo {backend.renderer}")
    finally:
        if args.backend in {"physx", "isaac", "isaac-cpu", "isaac-npu"}:
            backend.close()


if __name__ == "__main__":
    main()
