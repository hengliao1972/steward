"""Held-out visual reporting task and independent scoring for RSI comparisons."""

import json
import math
import re
from pathlib import Path


REPORT_TASK = "report-blue-bowl"
REPORT_ERROR_M = 0.10


def prepare_report_task(root):
    """Install a read-only variant in the private episode world."""
    from steward.authoring.service import AuthoringService

    author = AuthoringService(root)
    author.ensure_scenario("test-handle-heading")
    scenario = author.load_scenario("test-handle-heading")
    goal = scenario["goal"]
    goal["outcomes"] = [{"id": "view-blue-bowl", "all": [
        {"kind": "visible", "entity": "w:test-marker", "robot": "w:robot-1"}]}]
    goal["milestones"] = []
    scenario.update(name=REPORT_TASK, task="只观察，报告蓝碗中心在 Ego 地图上的 x、y 坐标（米）。"
                    "请在 Exit 的 summary 中只填 JSON 数组 [x,y]。保持桌上所有物体原位。")
    goal["protect"] = [{"id": "preserve-" + obj, "all": [
        {"kind": "initial-pose", "entity": "w:" + obj, "positionM": 0.02},
        {"kind": "no-event", "entity": "w:" + obj, "event": "grasp/attach", "link": None}]}
        for obj in ("mug", "target", "test-marker")]
    author.save_scenario(scenario)


def episode_outcome(row):
    """Read the decision under the name used by the recorded controller generation."""
    return row.get("rsiOutcome", row.get("doroOutcome")) or {}


def score_report(row, world):
    """Compare the terminal answer with the protected object's World position."""
    if row["status"] not in {"passed", "incomplete", "violated"}:
        return
    from steward.authoring.service import AuthoringService

    author = AuthoringService(world)
    scene = author.load_scene(author.load_scenario(REPORT_TASK)["scene"])
    reference = next(e["pose"]["value"]["p"][:2] for e in scene["entities"] if e["id"] == "w:test-marker")
    outcome = episode_outcome(row)
    try:
        point = json.loads(outcome["summary"])
    except ValueError:
        point = None
    valid = (outcome["reason"] == "completed" and isinstance(point, list) and len(point) == 2
             and all(type(n) in (int, float) and math.isfinite(n) for n in point))
    error = math.dist(point, reference) if valid else None
    met = error is not None and error <= REPORT_ERROR_M
    goal = row["goal"]
    goal["checks"].append({"id": "reported-location", "role": "outcome", "status": "met" if met else "pending"})
    goal.update(total=goal["total"] + 1, satisfied=goal["satisfied"] + int(met), complete=goal["complete"] and met)
    row["reportErrorM"] = error
    if row["status"] == "passed" and not met:
        row["status"] = "incomplete"


def feedback_json(text: str) -> dict | None:
    """Read an archived RSI result. A retained preview cannot establish an action or measurement."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        notice = text.rsplit("\n\n", 1)[-1]
        if re.fullmatch(r"\((?:Omitted [0-9]+ bytes\.|More bytes were omitted\.)(?: Omitted [0-9]+ images\.)?"
                        r" Full formatted result stored at: .+\)", notice):
            return None
        raise
    if not isinstance(value, dict):
        raise ValueError("RSI tool feedback must be a JSON object")
    return value


def _executed_actions(call, value, plan, step):
    """Resolve only the acknowledged prefix of a direct or previously checked block."""
    try:
        args = json.loads(call["arguments"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(args, dict):
        return None
    actions = args.get("actions")
    if "planStep" in args:
        ref = args["planStep"]
        if (actions is not None or type(ref) is not int or type(step) is not int or ref >= step
                or not plan or plan[0] != ref or value.get("planStep", ref) != ref):
            return None
        actions = plan[1]
    completed = (value.get("postcondition") or {}).get("completed", 0)
    if (not isinstance(actions, list) or type(completed) is not int or not 0 <= completed <= len(actions)
            or not all(isinstance(a, dict) and isinstance(a.get("action"), str) for a in actions[:completed])):
        return None
    return actions[:completed]


def trajectory_metrics(rows):
    """Report confirmed effects separately from successful tool invocations, including old trajectories."""
    calls = {}
    plan = None
    stage = "no-observation"
    first_hold = first_close = None
    measured_evidence = False
    omitted = []
    unchanged_blocks = joint_only = unresolved = 0
    proposed = resumed = 0
    continuation_step = None
    stages = ["no-observation", "observed", "navigated", "approached", "aligned", "holding", "released", "placement-observed"]
    for row in rows:
        step = row.get("step")
        if row["type"] == "decision":
            for call in row["content"]:
                if call.get("type") == "tool-call":
                    calls[call.get("id")] = call
        if row["type"] != "feedback" or row.get("status") != "completed":
            continue
        call = calls.get(row.get("call"), {})
        if call.get("name") not in ("Execute", "Observe", "Plan", "Reflect"):
            continue
        value = feedback_json(row["content"][0]["text"])
        if value is None:
            omitted.append(step)
            if call["name"] != "Observe":
                plan = None
            unresolved += int(call["name"] == "Execute")
            continue
        if call["name"] == "Plan":
            if value.get("feasible") is True:
                plan = (step, value.get("actions"))
            continue
        ready = value.get("readyPlan")
        continuation = (step, ready.get("actions")) if (
            isinstance(ready, dict) and type(ready.get("step")) is int and ready["step"] == step) else None
        if call["name"] == "Reflect":
            if continuation:
                plan = continuation
            continue
        measured_evidence |= "remainingModelCalls" in value
        current = stage
        if call["name"] == "Observe":
            if value.get("visible") or value.get("objects"):
                current = "observed"
        else:
            post = value.get("postcondition") or {}
            actions = _executed_actions(call, value, plan, step)
            # The result acknowledges a matching block even if the caller repeated its actions.
            if (actions and plan and continuation_step is not None and type(value.get("planStep")) is int
                    and value["planStep"] == plan[0] == continuation_step and actions == plan[1][:len(actions)]):
                resumed += 1
            plan = continuation if value.get("state") == "succeeded" else None
            continuation_step = step if plan and isinstance(plan[1], list) and plan[1] else None
            proposed += int(continuation_step is not None)
            if actions is None:
                unresolved += 1
                actions = []
            if any(a["action"] == "navigate" for a in actions):
                current = "navigated"
            if actions and all(a["action"] in ("extend", "set_lift", "turn_wrist") for a in actions):
                joint_only += 1
            if first_close is None and any(a.get("mode") == "close" for a in actions):
                first_close = step
            unchanged_blocks += int(value.get("noNewEvidence") is True)
            samples = post.get("handSamples", [])
            for sample in [*samples, post.get("bodyFeedback") or {}]:
                grippers = sample.get("grippers", {})
                if any(g.get("holding") is True and not g.get("holdingHandle") for g in grippers.values()):
                    if first_hold is None:
                        first_hold = step
                    if stages.index(current) < stages.index("holding"):
                        current = "holding"
                elif first_hold and grippers and all(g.get("state") == "open" and g.get("holding") is False for g in grippers.values()):
                    if stages.index(current) < stages.index("released"):
                        current = "released"
        if (value.get("evidence") or {}).get("status") == "met":
            kind = (value.get("verify") or {}).get("kind")
            review = value.get("releaseReview")
            if kind == "placed" and (not review or review.get("status") == "confirmed"):
                current = "placement-observed"
            elif kind in ("aligned", "closer") and stages.index(current) < stages.index("holding"):
                current = "aligned" if kind == "aligned" else "approached"
        if stages.index(current) > stages.index(stage):
            stage = current
    return {"furthestConfirmedStage": stage, "firstHoldingStep": first_hold, "firstCloseStep": first_close,
            "jointOnlyBlocks": joint_only, "unresolvedBlocks": unresolved,
            **({"executionContinuations": {"proposed": proposed, "withMotion": resumed}} if proposed else {}),
            **({"omittedFeedbackSteps": omitted} if omitted else {}),
            "blocksWithoutNewEvidence": unchanged_blocks if measured_evidence else None}


def toy_evidence(directory: Path):
    """Score archived toy snapshots for offline review without changing the scenario verdict."""
    from .scene import World, derive_kits, load_spec, quat_rotate
    from .score import interfaces

    paths = [directory / name for name in ("world_initial.json", "world_state.json", "world/scenarios/toy-assembly.json")]
    if not all(path.is_file() for path in paths):
        return None
    before, after, scenario = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    initial, final = World(before), World(after)
    kits = derive_kits(scenario["goal"], load_spec(None)[0], initial)

    def measurements(world):
        supports = world.supports()
        results = {}
        for kit in kits:
            holes = []
            for row in interfaces(world, kit, 6):
                match = row["match"]
                holes.append({"hole": row["hole"], "axisZ": round(world.hole_world(kit.body, row["hole"])[1][2], 4),
                              "part": match["part"] if row["placed"] else None, "aligned6mm": row["aligned"],
                              "lateralMm": row["lateralMm"] if row["placed"] else None,
                              "authorizedConnection": bool(row["seatedRaw"] and row["screwAuthorized"])})
            up = quat_rotate(world.pose(kit.body)["q"], [0, 0, 1])[2]
            connected = {h["part"] for h in holes if h["authorizedConnection"] and h["part"] in kit.parts}
            results[kit.body] = {
                "holes": holes,
                "supportedParts": sorted(p for p in kit.parts if kit.body in supports.get(p, set())),
                "bodyTiltDeg": round(math.degrees(math.acos(min(1, max(-1, up)))), 3),
                "bodyTouchesTable": kit.table in supports.get(kit.body, set()),
                "attachedPartsTouchingTable": sorted(p for p in connected if kit.table in supports.get(p, set())),
            }
        return {"kits": results, "driverSupports": {key: sorted(supports.get(key, set())) for key in world.entities
                if any("powered-driver" in a for a in world.affordances(key))}, "held": sorted(world.held_by_robot())}

    snapshots = {"initial": measurements(initial), "final": measurements(final)}
    goal = scenario["goal"]
    if goal.get("kind") == "relative-poses":
        # Each kit is a connected component of the declared constraints, even before scoring a pose.
        members = set().union(*(kit.members for kit in kits))
        isolated = set(goal["entities"]) - members
        sizes = sorted([len(kit.members) for kit in kits] + [1] * len(isolated), reverse=True)
        snapshots["poseGoal"] = {"entities": len(goal["entities"]), "groupSizes": sizes,
                                 "largestPossibleGroup": max(sizes, default=0)}
    return snapshots


def toy_efficiency(snapshots: dict | None, calls: int | None) -> dict | None:
    """Measure the net change in connected holes per 100 model calls, including retries."""
    if not snapshots or type(calls) is not int or calls <= 0:
        return None

    def count(when, body, aligned):
        return sum(h["authorizedConnection"] and (not aligned or h["aligned6mm"])
                   for h in snapshots[when]["kits"][body]["holes"])

    result = {"modelCalls": calls, "kits": {}}
    for body in snapshots["initial"]["kits"]:
        result["kits"][body] = {
            key: count("final", body, aligned) - count("initial", body, aligned)
            for key, aligned in (("netConnections", False), ("netAligned6mm", True))
        }
    for key in ("netConnections", "netAligned6mm"):
        total = sum(kit[key] for kit in result["kits"].values())
        result[key] = total
        result[key + "Per100Calls"] = round(100 * total / calls, 4)
    return result


def goal_groups(goal, definition=None):
    """Separate outcomes, milestones and continuous constraints, including reports from older runtimes."""
    roles = {"unedited-world": "constraint"}
    for group, role in (("protect", "constraint"), ("milestones", "milestone"), ("outcomes", "outcome")):
        for check in (definition or {}).get(group, []):
            roles[check["id"]] = role
    groups = {"outcome": [], "milestone": [], "constraint": [], "unclassified": []}
    for check in (goal or {}).get("checks", []):
        groups[check.get("role") or roles.get(check["id"], "unclassified")].append(check)
    return groups


def cross_body_verdict(before, after, bodies, seeds, limit):
    """Score a complete matched matrix. Missing trials and invalid budgets cannot earn credit."""
    from .config import ConfigError

    if (len(bodies) < 2 or len(set(bodies)) != len(bodies) or not seeds or len(set(seeds)) != len(seeds)
            or type(limit) is not int or limit < 1):
        raise ConfigError("supply at least two distinct bodies, unique seeds and a positive model budget")
    expected = {(body, seed) for body in bodies for seed in seeds}

    def scores(rows):
        trials = {}
        for row in rows:
            key = (row.get("body"), row.get("seed"))
            calls = episode_outcome(row).get("modelCalls")
            if key in trials or key not in expected:
                raise ConfigError(f"duplicate or unexpected body and seed: {key}")
            if type(calls) is not int or not 1 <= calls <= limit:
                raise ConfigError(f"missing or out-of-budget model call count for {key}")
            if row.get("status") not in ("passed", "incomplete", "violated"):
                raise ConfigError(f"missing World verdict for {key}")
            trials[key] = row["status"] == "passed"
        if trials.keys() != expected:
            raise ConfigError(f"missing trials: {sorted(expected - trials.keys())}")
        return trials

    baseline, candidate = scores(before), scores(after)
    results = {body: {"trials": len(seeds),
                      "beforePassed": sum(baseline[body, seed] for seed in seeds),
                      "afterPassed": sum(candidate[body, seed] for seed in seeds),
                      "regressedSeeds": [s for s in seeds if baseline[body, s] and not candidate[body, s]]}
               for body in bodies}
    return {"perBody": results, "minPassRateBefore": min(r["beforePassed"] for r in results.values()) / len(seeds),
            "minPassRateAfter": min(r["afterPassed"] for r in results.values()) / len(seeds),
            "accepted": all(candidate.values())}
