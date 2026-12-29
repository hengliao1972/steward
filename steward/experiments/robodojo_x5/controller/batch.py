"""Independent fresh resets and output isolation for a locked, ordered X5 run."""

import hashlib
import json
import shutil
import time
import traceback
from pathlib import Path

from . import ego, horizon, stages
from .device import check, dump
from .launch import archive, decision, runner
from .sense import X5

here = Path(__file__).resolve().parent
base = here.parent
TASK = "hang_mugs_random"


def integrity():
    for name, expected in json.loads((base / "manifest.json").read_text()).items():
        check(
            hashlib.sha256((here / name).read_bytes()).hexdigest() == expected,
            "changed source " + name,
        )


class Evaluation(X5):
    def verify_group(self):
        desc = self.env("description")
        check(
            desc["current_task"] == TASK
            and desc["eval_seed"] == self.group
            and not desc.get("debug_mode"),
            "unexpected evaluation group or debug enabled",
        )
        dump(
            self.out / "group.json",
            {key: desc[key] for key in ("current_task", "eval_seed", "step_budget")},
        )

    def record(self, on):
        before = self.state()
        for attempt in range(5):
            r = self.send(
                [dict(instance_id="environment", capability="recording", action={"enabled": on})],
                True,
            )
            if r.get("ok"):
                return
            check(
                r.get("status") == 503
                and r.get("code") == "source_unavailable"
                and r.get("dispatched") is False
                and r.get("executed") is False
                and r.get("outcome") == "not_dispatched",
                str(r)[:400],
            )
            time.sleep(3)
            current = self.state()
            check(
                current["steps"] == before["steps"]
                and current["recording"]["status"] == before["recording"]["status"],
                "changed during recording initialization",
            )
        raise RuntimeError("recording service unavailable")

    def state(self):
        s = self.env()
        check(
            s["episode_id"] == self.episode
            and s["task"] == TASK
            and s["seed"] == self.seed
            and s["step_limit_enabled"]
            and s["step_limit"] == 800,
            "unexpected episode or step limit",
        )
        return s

    def begin(self, seed, prev, step):
        self.seed = seed
        old = self.env()
        check(
            old["episode_id"] == prev
            and old["steps"] == step
            and old["step_limit_enabled"]
            and old["step_limit"] == 800
            and old["task"] == TASK
            and (old["done"] or step == 0)
            and old["recording"]["status"] != "recording",
            "changed or active environment",
        )
        dump(self.out / "prior.json", old)
        r = self.send(
            [
                dict(
                    instance_id="environment",
                    capability="reset",
                    action=dict(task=TASK, seed=seed, expected_episode_id=prev),
                )
            ],
            True,
        )
        check(r.get("ok"), str(r.get("error", r))[:400])
        self.episode = self.env()["episode_id"]
        s = self.state()
        dump(self.out / "initial.json", s)
        check(self.episode != prev and s["steps"] == 0 and not s["done"], "not a fresh episode")
        self.verify_group()
        return s


def status(out, phase, **details):
    record = dict(phase=phase, at=time.time(), **details)
    print(out.name, phase, details, flush=True)
    with (out / "status.jsonl").open("a") as f:
        print(json.dumps(record), file=f)


def trial(
    seed,
    prev,
    step,
    group,
    *,
    staged=False,
    assisted=False,
    delegate_entry=False,
    steady_lift=False,
    track_grasp=False,
    rack_clearance=False,
    confirm_opening=False,
    fuse_grasp=False,
):
    integrity()
    out = base / ("layout-%02d" % seed)
    out.mkdir()
    check(not delegate_entry or assisted, "entry delegation requires assistance")
    check(not assisted or staged, "assistance requires staged execution")
    task = "staged.txt" if staged else "task.txt"
    shutil.copyfile(here / task, out / "task.txt")
    if assisted:
        with (out / "task.txt").open("a") as f:
            f.write("\n" + (here / "assisted.txt").read_text())
            if fuse_grasp:
                f.write(
                    "\n若求助中的 view.maxFrames 为 4，授权本次 s1_assist 允许观察腕在检查路径和步数后最多采四帧。"
                    "已经测到一次孔心（单帧或双帧融合）且仍需独立确认时，才允许追加补拍。持杯臂保持原目标。\n"
                )
    status(out, "reset", layout=seed)
    b = Evaluation(out)
    b.group = group
    b.steady_lift = steady_lift
    b.track_grasp = track_grasp or fuse_grasp
    b.fuse_grasp = fuse_grasp
    b.rack_clearance = rack_clearance
    b.confirm_opening = confirm_opening
    b.verify_group()
    init = b.begin(seed, prev, step)
    server = None
    phase = "perception"
    time.sleep(3)
    b.record(True)
    try:
        try:
            status(out, phase, episode=b.episode)
            b.observe()
            if init["official_layout_unstable"]:
                status(out, "unstable")
            else:
                runtime = (
                    stages.Runtime(b, assisted=assisted, delegate_entry=delegate_entry)
                    if staged
                    else ego.Runtime(b)
                )
                phase = "setup"
                server = ego.start(runtime)
                home, env = runner(out, "http://127.0.0.1:" + str(server.server_port))
                phase = "decision"
                status(out, phase, mugs=len(runtime.items), hooks=len(runtime.pegs))
                decision(out, home, env)
                check(
                    json.loads((out / "exit.json").read_text())["exit_code"] == 0,
                    "DS process failed",
                )
        except Exception as exc:
            status(out, "error", where=phase, message=str(exc)[:300])
            traceback.print_exc()
            if phase != "perception" or not isinstance(exc, (ValueError, RuntimeError)):
                raise
        finally:
            if server:
                server.shutdown()
                server.server_close()
        status(out, "horizon", policySteps=b.step)
        horizon.finish(b)
    finally:
        b.record(False)
    end = b.state()
    check(end["done"] and end["steps"] == b.step, "cannot score an incomplete episode")
    archive(b)
    final = json.loads((out / "evaluation.json").read_text())
    check(final["done"] and final["steps"] == b.step, "score is not terminal")
    check(
        final["episode_id"] == b.episode and final["task"] == TASK and final["seed"] == seed,
        "result binding",
    )
    integrity()
    status(out, "finished", steps=final["steps"], score=final["score"], success=final["success"])
    return b.episode, final["steps"]


if __name__ == "__main__":
    integrity()
    config = json.loads((base / "run.json").read_text())
    trial(**config)
