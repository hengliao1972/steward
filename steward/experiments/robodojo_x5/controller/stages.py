"""Single-use, grasp-bound instructions for the RoboDojo X5 experiment."""

import copy
import traceback

from . import ego, hang
from .assistance import Assistance
from .device import check, dump
from .parameters import PROPOSED, validate

NEXT = dict(
    idle="pick",
    held="observe",
    observed="align",
    aligned="move",
    through="release",
    released="retreat",
)
RESULT = dict(
    observe="observed",
    assist="observed",
    align="aligned",
    move="through",
    release="released",
    retreat="idle",
)


class Runtime(ego.Runtime):
    """Keep one suspended execution per grasp. Every transition invalidates sibling receipts."""

    def __init__(self, b, *, assisted=False, delegate_entry=False):
        super().__init__(b)
        self.next = NEXT.copy()
        self.assisted = assisted or delegate_entry
        self.delegate_entry = delegate_entry
        self.help = None
        if self.assisted:
            self.next.update(awaiting_backoff="move", needs_assistance="assist")
        self.body["skills"] = list(dict.fromkeys(self.next.values()))
        self.epoch = 0
        self.backed = False
        self.phase = "idle"
        self.bound = self.stream = self.last = None
        self.authorized = None
        self.start_episode = b.episode
        b.check_stage = self.check_stage

    def check_stage(self, targets):
        """Enforce the active command's authority at the simulator dispatcher."""
        if not self.bound:
            return
        check(
            not self.stopped
            and self.authorized in ("align", "move", "release", "retreat", "assist"),
            "unauthorized motion",
        )
        for target in targets:
            if self.authorized == "assist":
                check(
                    target["instance_id"] == "arm." + self.help.request["observerArm"]
                    and target["capability"] == "move_eef"
                    and "gripper" not in target["action"],
                    "only observer wrist motion allowed",
                )
            grip = (
                target["instance_id"].startswith("hand.gripper.") or "gripper" in target["action"]
            )
            if grip:
                check(
                    self.authorized in ("release", "retreat")
                    and target["instance_id"] == "hand.gripper." + self.bound["arm"],
                    "preserve grasp",
                )

    def catalog(self):
        return super().catalog() if self.phase == "idle" else {}

    def summary(self):
        state = super().summary()
        op = self.next[self.phase]
        if self.stopped or self.b.done or (op == "pick" and not state["pickOptions"]):
            op = None
        args = dict(self.bound, epoch=self.epoch) if self.bound and op else None
        if op == "align":
            args.update(relation="coaxial", standoffMM=29, maxTurnDeg=5)
            state["alignmentLimits"] = dict(
                relations=["coaxial", "center_on_axis"], standoffMM=[25, 35], maxTurnDeg=[0, 8]
            )
        if op and self.phase in ("needs_assistance", "awaiting_backoff"):
            req = self.help.request
            state["assistance"] = copy.deepcopy(req)
            if op == "assist":
                args.update(requestId=req["id"], observerArm=req["observerArm"])
            else:
                args.update(direction="outward", depthMM=20, preserveGrasp=True)
        elif op == "move":
            args.update(
                direction="inward", depthMM=23, preserveGrasp=True, constraints=PROPOSED.copy()
            )
            state["movementLimits"] = dict(
                inwardDepthMM=[18, 25],
                outwardStrokeMM=None if self.backed else [12, 24],
                constraintGuide="Omitting constraints forbids retries. Positive maxRetries requires allowBackoff. Omit constraints for outward.",
            )
        state.update(
            phase=self.phase,
            nextOp=op,
            stageArgs=args,
            lastStage=self.last,
            releasePermitted=op == "release",
            guide="Choose a pickTarget and its arm. Read fresh stageArgs for each nextOp. Only release requires adding allowRelease=true. Stop on null nextOp. Through and released do not certify suspension.",
        )
        return state

    def plan(self, skill, p):
        b = self.b
        check(self.start_episode == b.episode and not (b.done or self.stopped), "inactive episode")
        check(skill == self.next[self.phase], "expected " + self.next[self.phase])
        if skill == "pick":
            check(
                isinstance(p.get("target"), str) and p["target"] in self.catalog(),
                "use an available rim option",
            )
            return super().plan(skill, p)
        args = dict(self.bound, epoch=self.epoch)
        args.update(validate(skill, p))
        if self.phase == "awaiting_backoff":
            check(
                p["direction"] == "outward" and p["depthMM"] == 20,
                "only requested axial backoff allowed",
            )
        if skill == "assist":
            req = self.help.request
            check(
                req
                and req["poseStep"] == b.step
                and not self.help.used
                and req["observerArm"] != args["arm"]
                and b.gap[req["observerArm"]] > 70,
                "no matching independent wrist",
            )
            args.update(requestId=req["id"], observerArm=req["observerArm"])
        if skill == "move" and p["direction"] == "outward":
            check(not self.backed and b.step + 155 < 800, "outward recovery exhausted")
        if skill == "release":
            check(p.get("allowRelease") is True, "explicit release authorization required")
            args["allowRelease"] = True
        check(p == args and type(p["epoch"]) is int, "wrong binding or stale epoch")
        a, k = args["arm"], args["hook"]
        check(self.grasp_id == args["graspId"], "stale grasp")
        if skill == "retreat":
            check(self.holding is None and b.gap[a] > 30, "release not confirmed")
        else:
            check(
                self.holding and self.holding[:2] == (args["target"], a) and 1.5 < b.gap[a] < 32,
                "grasp uncertain",
            )
        if skill == "observe":
            return super().plan("hang", {key: args[key] for key in ("target", "hook", "arm")})
        check(
            b.binding == (args["target"], self.grasp_id, k) and self.stream is not None,
            "lost context",
        )
        check(
            b.step + {"align": 90, "move": 75, "release": 60, "retreat": 0, "assist": 155}[skill]
            < 800,
            "reserve return steps",
        )
        return a, k, {"phase": self.phase, "binding": args}, 0

    def predict(self, skill, p):
        receipt = super().predict(skill, copy.deepcopy(p))
        receipt["epoch"] = self.epoch
        return copy.deepcopy(receipt)

    def receipt(self, key):
        r = super().receipt(key)
        r["expired"] |= (
            r["epoch"] != self.epoch or self.b.episode != self.start_episode or self.b.done
        )
        return r

    def execute(self, key):
        b = self.b
        r = self.receipt(key)
        op = r["skill"]
        check(
            r["feasible"]
            and r["withinRiskLimit"]
            and 0 <= r["risk"] <= r["maxRisk"]
            and not r["used"]
            and not r["expired"],
            "invalid receipt",
        )
        begin = b.step
        now = b.state()
        check(
            not now["done"] and now["steps"] == begin and now["episode_id"] == self.start_episode,
            "scene changed",
        )
        if op == "pick":
            job = super().execute(key)
            self.epoch += 1
            if self.holding:
                mug, a, g = self.holding
                self.phase = "held"
                self.backed = False
                self.bound = dict(
                    target=mug, arm=a, hook=g["selection"]["hook"], graspId=self.grasp_id
                )
            self.last = dict(
                phase=self.phase, step=b.step, fromStep=begin, op=op, state=job["state"]
            )
            return job
        a, k, path, _ = self.receipts[key][1]
        mug = self.bound["target"]
        r["used"] = True
        job = dict(id=ego.uid(), receipt=key, skill=op, state="running", log=[])
        self.jobs[job["id"]] = job
        dump(b.out / (job["id"] + ".json"), dict(receipt=r, path=path))
        before = b.gap[a]
        self.authorized = op
        try:
            if op == "release":
                b.observe()
                check(
                    not b.done and b.step == begin and abs(before - b.gap[a]) < 0.5,
                    "release snapshot changed",
                )
            if op == "observe":
                b.binding = (mug, self.grasp_id, k)
                self.reserved.add(k)
                self.help = (
                    Assistance(delegate_entry=self.delegate_entry) if self.assisted else None
                )
                self.stream = hang.stages(
                    b,
                    a,
                    self.items[mug],
                    self.holding[2],
                    self.pegs[k],
                    path,
                    list(self.pegs.values()),
                    assistance=self.help,
                )
            else:
                self.plan(op, r["params"])
            result = self.advance(op, r["params"])
            self.phase = result["phase"]
            if op == "release":
                self.status[mug] = "released"
                self.holding = None
            if op == "retreat":
                self.help = self.stream = self.bound = self.grasp_id = None
            if self.phase in ("needs_assistance", "awaiting_backoff"):
                job.update(
                    state="stopped",
                    message="Instruction paused. Read ego_state.assistance and decide separately. Holding grasp.",
                )
            else:
                job.update(
                    state="succeeded",
                    message="Stage complete. Read ego_state before the next command.",
                )
        except Exception as exc:
            traceback.print_exc()
            self.stopped = True
            if self.phase != "released":
                self.status[mug] = "unknown"
                self.holding = None
            self.fault = dict(
                target=mug,
                arm=a,
                lastObservedStep=b.step,
                lastObservedGapMM=b.gap[a],
                released=True if self.phase == "released" else "unknown",
                support="unknown",
            )
            result = dict(phase=self.phase, fault=self.fault)
            job.update(state="failed", message=str(exc)[:320])
        finally:
            self.authorized = None
        self.epoch += 1
        result.update(
            op=op,
            target=mug,
            arm=a,
            hook=k,
            step=b.step,
            fromStep=begin,
            gapBeforeMM=before,
            gapMM=b.gap[a],
            state=job["state"],
        )
        self.last = result
        job.update(postcondition=result, log=[f"control step {b.step}"])
        return job

    def advance(self, op, params):
        try:
            result = (
                self.stream.send(params) if op in ("align", "move", "assist") else next(self.stream)
            )
        except StopIteration as done:
            check(op == "retreat", "premature end")
            result = dict(done.value, phase="idle")
        if self.assisted and result["phase"] in ("needs_assistance", "awaiting_backoff"):
            check(self.help.request and op in ("align", "move"), "unexpected request")
            if result["phase"] == "awaiting_backoff":
                check(not self.backed, "outward recovery exhausted")
            if op == "move":
                self.backed = True
            return result
        if op == "move" and params["direction"] == "outward":
            check(result["phase"] == "observed", "unexpected retreat stage")
            self.backed = True
        else:
            check(result["phase"] == RESULT[op], "unexpected stage")
        return result
