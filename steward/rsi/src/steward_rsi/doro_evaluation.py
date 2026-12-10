"""Held-out visual reporting task and independent scoring for Doro comparisons."""

import json
import math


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


def score_report(row, world):
    """Compare the terminal answer with the protected object's World position."""
    if row["status"] not in {"passed", "incomplete", "violated"}:
        return
    from steward.authoring.service import AuthoringService

    author = AuthoringService(world)
    scene = author.load_scene(author.load_scenario(REPORT_TASK)["scene"])
    reference = next(e["pose"]["value"]["p"][:2] for e in scene["entities"] if e["id"] == "w:test-marker")
    outcome = row["doroOutcome"]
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


def trajectory_metrics(rows):
    """Report confirmed effects separately from successful tool invocations, including old trajectories."""
    calls = {}
    stage = "no-observation"
    first_hold = first_close = None
    measured_evidence = False
    unchanged_blocks = joint_only = 0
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
        if call.get("name") not in ("Execute", "Observe"):
            continue
        value = json.loads(row["content"][0]["text"])
        measured_evidence |= "remainingModelCalls" in value
        current = stage
        if call["name"] == "Observe":
            if value.get("visible") or value.get("objects"):
                current = "observed"
        else:
            post = value.get("postcondition") or {}
            actions = json.loads(call["arguments"])["actions"][:post.get("completed", 0)]
            if any(a["action"] == "navigate" for a in actions):
                current = "navigated"
            if actions and all(a["action"] in ("extend", "set_lift", "turn_wrist") for a in actions):
                joint_only += 1
            if first_close is None and any(a.get("mode") == "close" for a in actions):
                first_close = step
            unchanged_blocks += int(value.get("noNewEvidence") is True)
            if value.get("evidence", {}).get("status") == "met":
                current = {"placed": "placement-observed", "aligned": "aligned", "closer": "approached"}.get(value["verify"]["kind"], current)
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
        if stages.index(current) > stages.index(stage):
            stage = current
    return {"furthestConfirmedStage": stage, "firstHoldingStep": first_hold, "firstCloseStep": first_close,
            "jointOnlyBlocks": joint_only, "blocksWithoutNewEvidence": unchanged_blocks if measured_evidence else None}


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
