"""Local Steward Ego API for a single isolated RoboDojo simulation."""

import json
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from rap.adapters.robodojo import pyrua_planner as planner

from . import hang, joint_plan, motion, recovery, vision
from .device import check, dump


def uid():
    return uuid.uuid4().hex


ARMS = ["left", "right"]


def stamp():
    return time.time()


class Runtime:
    def __init__(self, b):
        self.b = b
        self.receipts = {}
        self.jobs = {}
        self.holding = None
        self.stopped = False
        self.body = dict(
            robotId="X5",
            instance=b.episode,
            embodiment="RoboDojo-ARX-X5",
            arms=ARMS,
            skills=["pick", "hang"],
            fixedBase=True,
            prediction=True,
        )
        self.items = {f"mug-{i + 1}": m for i, m in enumerate(vision.mugs(b))}
        self.pegs = {f"hook-{i + 1}": k for i, k in enumerate(vision.branches(b))}
        check(len(self.items) > 0, "no mugs detected")
        self.status = {key: "table" for key in self.items}
        self.reserved = set()
        self.fault = None
        self.lastFailure = None
        self.grasp_id = None
        dump(b.out / "perception.json", dict(mugs=self.items, hooks=self.pegs))
        if getattr(b, "rack_clearance", False):
            dump(
                b.out / "rack.json",
                dict(
                    step=b.step,
                    episode=b.episode,
                    pointsMM=b.rack_env.points,
                    radiiMM=b.rack_env.radii,
                ),
            )

    def catalog(self):
        b = self.b
        if b.done or self.stopped or self.holding or self.fault:
            return {}
        items = {k: m for k, m in self.items.items() if self.status[k] == "table"}
        version = (b.episode, b.step, tuple(items), frozenset(self.reserved))
        if version != getattr(self, "catalog_version", None):
            self.choices, stats = joint_plan.options(b, items, self.pegs, self.reserved, uid()[:8])
            self.catalog_version = version
            dump(
                b.out / f"options-{b.step:04}.json",
                dict(
                    step=b.step,
                    search=stats,
                    options=[v[2]["selection"] for v in self.choices.values()],
                ),
            )
        return self.choices

    def summary(self):
        b = self.b
        grips = {a: None for a in ARMS}
        if self.holding:
            key, a, _ = self.holding
            grips[a] = key
        if self.fault:
            # Null is reserved for a known empty gripper. An uncertain gripper
            # makes Steward's s1_check return unknown, even for a second target.
            grips[self.fault["arm"]] = {"status": "unknown", "lastTarget": self.fault["target"]}
        objects = []
        for key, m in self.items.items():
            state = self.status[key]
            objects.append(
                dict(
                    id=key,
                    name="mug",
                    initialRimMM=m["center"].round().tolist(),
                    colorRGB=m["rgb"].tolist(),
                    state=state,
                    unsupported=state == "unknown",
                    on="table" if state == "table" else None,
                )
            )
        for key, k in self.pegs.items():
            objects.append(
                dict(
                    id=key,
                    name="rack branch",
                    tipMM=k["tip"].round().tolist(),
                    attempted=key in self.reserved,
                )
            )
        return dict(
            version=b.step,
            t=b.step / 25,
            objects=objects,
            remainingSteps=800 - b.step,
            spatial=self.spatial_summary(),
            pickOptions=[v[2]["selection"] for v in self.catalog().values()],
            selected=self.holding[2].get("selection") if self.holding else None,
            reach=self.holding[2].get("reach") if self.holding else None,
            fault=self.fault,
            lastFailure=self.lastFailure,
            self=dict(
                holdingByGripper=grips,
                holding=next((x for x in grips.values() if isinstance(x, str)), None),
                gapMM=b.gap,
            ),
            terminal=b.done,
            stopped=self.stopped,
            guide="Choose a pickOptions entry. Use s1_pick(target=pickTarget,arm=arm), then check self.holding and use s1_hang(target=selected.mug,hook=selected.hook,arm=selected.arm). remainingCoverage counts other mugs with distinct available hooks. Higher is better. Lower rankCost and axisDeg are better. views predicts which cameras may see the hole, edgePX is the active wrist border margin. Estimates only. One held mug at a time. Refresh after each action. Released does not certify suspension. Only RoboDojo scores.",
        )

    def spatial_summary(self):
        s = getattr(self.b, "spatial", None)
        if not s:
            return None
        return dict(
            lastObservationStep=s["step"],
            identity=s["identity"],
            sources=s["sourceViews"],
            mode=s["mode"] if self.holding and s["step"] == self.b.step else "historical",
            lastLateralMM=round(s["lateral_mm"], 2),
            lastAngleDeg=round(s["axisAngleDeg"], 2),
        )

    def plan(self, skill, p):
        b = self.b
        check(not self.stopped and not b.done, "episode stopped or done")
        a = p.get("arm")
        if skill == "pick":
            key = p.get("target")
            check(set(p) <= {"arm", "target"} and isinstance(key, str), "need a pick target")
            check(self.holding is None, "arm already carrying an object")
            if key not in self.items:
                choice = self.catalog().get(key)
                check(choice is not None, "unknown or stale rim target, refresh ego_state")
                arm, mug, g, cost = choice
                check(a == arm, "use the arm bound to the rim target")
                check(
                    self.status[mug] == "table" and g["selection"]["hook"] not in self.reserved,
                    "option unavailable",
                )
                check(g["selection"]["estimatedSteps"] + 5 < 800 - b.step, "insufficient steps")
                return choice
            # Keep object-only pick for standalone lifting clients.
            check(self.status[key] == "table", "need a visible table mug")
            m = self.items[key]
            check(a in ARMS, "specify left or right arm")
            free = {n: k for n, k in self.pegs.items() if n not in self.reserved}
            plan, cost, _ = motion.pick(b, a, m, hooks=list(self.pegs.values()), available=free)
            if "supports" in plan:
                pending = {n: x for n, x in self.items.items() if self.status[n] == "table"}
                plan["reach"] = motion.reach_options(b, pending, self.pegs, free, a, key, plan)
        elif skill == "hang":
            key = p.get("hook")
            check(
                set(p) <= {"arm", "target", "hook"}
                and key in self.pegs
                and key not in self.reserved,
                "need an untried branch",
            )
            check(self.holding is not None, "no mug held")
            item, active, g = self.holding
            check(p.get("target") == item, "requested target is not the held mug")
            if a is None:
                a = active
            check(active == a, "use the arm holding the mug")
            chosen = g.get("selection", {}).get("hook") == key
            plan, cost = motion.place(
                b,
                a,
                self.items[item],
                g,
                self.pegs[key],
                hooks=list(self.pegs.values()),
                preferred=g["entry"] if chosen else None,
            )
            cost += 68
        else:
            raise RuntimeError("unsupported verb")
        check(cost + 5 < 800 - b.step, "insufficient steps")
        return a, key, plan, cost

    def predict(self, skill, p):
        now = stamp()
        try:
            payload = self.plan(skill, p)
            a, key, plan, cost = payload
            issues = []
            brief = dict(
                arm=a,
                target=key,
                method="rim lift" if skill == "pick" else "handle over branch",
                stages=cost,
            )
            if skill == "pick":
                if "selection" in plan:
                    brief["selection"] = plan["selection"]
                if "liftMM" in plan:
                    brief["lift"] = dict(mm=plan["liftMM"])
                if "reach" in plan:
                    brief["reach"] = plan["reach"]
        except (RuntimeError, planner.PlanningError, ValueError) as e:
            issues = [str(e)]
            payload = None
            brief = {}
        r = dict(
            id=uid(),
            skill=skill,
            params=p,
            now=now,
            expiresAt=now + 180,
            expired=False,
            used=False,
            feasible=not issues,
            withinRiskLimit=not issues,
            issues=issues,
            plan=brief,
            version=self.b.step,
            risk=1 if issues else 0,
            maxRisk=0.35,
        )
        self.receipts[r["id"]] = (r, payload)
        return r

    def receipt(self, key):
        r, _ = self.receipts[key]
        r.update(now=stamp())
        r["expired"] = r["now"] > r["expiresAt"] or self.b.step != r["version"] or self.stopped
        return r

    def execute(self, key):
        r = self.receipt(key)
        check(
            r["feasible"]
            and r["withinRiskLimit"]
            and r["risk"] <= r["maxRisk"]
            and not r["used"]
            and not r["expired"],
            "bad receipt",
        )
        b = self.b
        check(not b.done and b.step == b.state()["steps"], "scene changed")
        r["used"] = True
        a, target, plan, _ = self.receipts[key][1]
        job = dict(id=uid(), receipt=key, skill=r["skill"], state="running", log=[])
        self.jobs[job["id"]] = job
        dump(b.out / (job["id"] + ".json"), dict(receipt=r, path=plan))
        try:
            if r["skill"] == "pick":
                self.status[target] = "unknown"
                evidence = motion.grasp(b, a, self.items[target], plan)
                self.holding = (target, a, plan)
                self.grasp_id = key
                self.status[target] = "held"
                msg = "Lift detected by grip and depth. Verify holding."
            else:
                item, _, g = self.holding
                self.reserved.add(target)
                b.binding = (item, self.grasp_id, target)
                evidence = hang.execute(
                    b, a, self.items[item], g, self.pegs[target], plan, list(self.pegs.values())
                )
                evidence.update(target=item, hook=target)
                self.holding = None
                self.status[item] = "released"
                msg = "Release and return completed. Suspension not evaluated. Continue with remaining table mugs."
            job.update(state="succeeded", message=msg, postcondition=evidence)
        except Exception as exc:
            traceback.print_exc()
            item = self.holding[0] if self.holding else target
            self.status[item] = "unknown"
            if isinstance(exc, recovery.AttemptFailed) and not self.stopped:
                try:
                    grasp = self.holding[2] if self.holding else plan
                    log = recovery.recover(
                        b, a, exc, grasp, list(self.pegs.values()), self.pegs.get(target)
                    )
                    self.holding = None
                    self.status[item] = "attempted"
                    remaining = recovery.refresh(self)
                    self.lastFailure = dict(
                        target=item,
                        arm=a,
                        reason=str(exc),
                        cleanup=log,
                        recoverable=True,
                        remaining=remaining,
                    )
                    job.update(
                        state="failed",
                        postcondition=self.lastFailure,
                        message="Attempt failed. Gripper reopened, arm returned home. Read ego_state and continue with another table mug.",
                        log=[f"control step {b.step}"],
                    )
                    return job
                except Exception as cleanup_error:
                    traceback.print_exc()
                    exc = RuntimeError(str(exc) + " / cleanup failed: " + str(cleanup_error))
            self.holding = None
            self.stopped = True
            self.fault = dict(
                arm=a,
                target=item,
                holding="unknown",
                released="unknown",
                lastObservedStep=b.step,
                lastObservedGapMM=b.gap.get(a),
                warning="Execution fault. Neither an empty gripper nor successful release is verified.",
            )
            job.update(
                state="failed",
                postcondition=self.fault,
                message=str(exc)[:430] + " Motion stopped. " + self.fault["warning"],
            )
        job["log"] = [f"control step {b.step}"]
        return job

    def handle(self, method, path, p):
        if path == "/ego/control":
            return dict(assemblyProfile="off")
        if path == "/ego/body":
            return self.body
        base = "/instance/" + self.b.episode
        if path.startswith(base + "/"):
            path = path[len(base) :]
        elif path not in ("/ego/summary", "/ego/identity"):
            raise ValueError("unbound request")
        if path in ("/ego/body", "/ego/identity"):
            return self.body
        if path in ("/ego/summary", "/ego/query", "/ego/observe"):
            return self.summary()
        if path == "/ego/receipt":
            return self.receipt(p["id"])
        if path in ("/skill/status", "/skill/wait"):
            return self.jobs[p["job"]]
        check(method == "POST", "expected POST")
        if path == "/ego/predict":
            return self.predict(p["skill"], p["params"])
        if path == "/skill/run":
            return self.execute(p["receipt"])
        if path == "/skill/stop":
            self.stopped = True
            return dict(stopped=True)
        raise ValueError("unsupported endpoint")


def start(runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            p = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if self.command == "POST":
                    p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = runtime.handle(self.command, url.path, p)
                code = 200
            except Exception as e:
                result = dict(error=str(e))
                code = 400
            rec = dict(
                at=stamp(), path=url.path, request=p, result=result, step=runtime.b.step, code=code
            )
            with (runtime.b.out / "events.jsonl").open("a") as f:
                print(json.dumps(rec, ensure_ascii=False), file=f)
            data = json.dumps(result).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_POST = do_GET

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
