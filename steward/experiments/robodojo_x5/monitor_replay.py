"""Shadow replay of recorded X5 actions. No XR calls or model credentials."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import numpy as np

from controller.device import mm
from controller.monitor import ExecutionMonitor, Limits, Sample, Status
from controller.parameters import move_limits
from monitor_budget import observer_costs
from tests.archive import read

STAGED = (
    "isa-01",
    "isa-02",
    "isa-02-fix",
    "isa-02-repeat",
    "isa-03",
    "isa-03-repeat",
    "isa-03-bridge",
)
COMBINED = ("isa-fixed", *(f"spatial-{n:02}" for n in range(6, 11)))
ALERTS = (Status.NEEDS_ASSISTANCE, Status.SAFETY_STOP)


def records(file):
    return map(json.loads, file.read_text().splitlines()) if file.exists() else ()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def telemetry(directory, episode):
    """Join actual motion targets to sensor ticks by simulation clock, excluding idle holds."""
    by_clock = {}
    for path in sorted(directory.glob("step-????/sensors.json")):
        data = read(path)
        step = int(path.parent.name[-4:])
        left, right = (data["arms"][f"arm.{a}"] for a in ("left", "right"))
        require(
            left["episode_id"] == episode == right["episode_id"]
            and left["simulation_step"] == right["simulation_step"]
            and data["state"]["control_step"] == step,
            f"sensor mismatch {path}",
        )
        by_clock[left["simulation_step"]] = (step, data)
    out = {}
    end = read(directory / "policy-end.json")
    require(end["episode"] == episode, "changed policy episode")
    for n in range(3, end["firstDispatch"]):
        data = read(directory / f"dispatch-{n:03}.json")
        reply = json.loads(data["response"]["result"]["content"][0]["text"])
        result = reply.get("details", reply).get("result", {}).get("result", {})
        if not result.get("executed_steps"):
            continue
        require(result["episode_id"] == episode, "changed dispatch episode")
        step, frame = by_clock[result["simulation_step"]]
        require(step not in out and step <= end["policySteps"], "unexpected command step")
        out[step] = (data["request"]["params"]["targets"], frame, reply["ok"], result)
    return out


def axis_error(reference, center):
    """Transverse offset in the shaft frame at the start of the instruction."""
    delta = np.subtract(reference["hookTipMM"], center)
    axis = np.asarray(reference["axis"])
    return float(np.linalg.norm(np.cross(delta, axis / np.linalg.norm(axis))))


def visual(s, previous, reference):
    """Measure disagreement only while tracking the same feature under a fixed grasp."""
    phase = s["phase"]
    width = s["openingMM"]
    props = dict(
        observed=s["mode"] == "observed",
        sources=len(set(s["sourceViews"])),
        sigma_mm=s["sigmaMM"],
        last_view=phase == "observer-return",
    )
    if phase in ("stroke", "retry-backoff"):
        props.update(lateral_mm=axis_error(reference, s["centerMM"]))
        if phase == "stroke":
            if previous:
                props["innovation_mm"] = math.dist(previous["centerTCP"], s["centerTCP"])
            widths = [
                m["openingMM"]
                for m in s["measurements"]
                if m["view"] == s["identity"]["arm"] and m["method"] != "rim-icp"
            ]
            if widths and width > 0:
                props["scale_ratio"] = median(widths) / width
        else:
            age = s["normalAgeSteps"]
            props.update(
                at_retry_pose=s["outside_mm"] >= 20,
                orientation_confirmed=age is not None
                and age <= 12
                and bool(s.get("planeEvidence", {}).get("confirmed")),
            )
    return props


def sample_stream(prediction, steps, frames, spatial, costs):
    """Read one prefix at a time. Outcome and task score are not inputs."""
    args = prediction["params"]
    op = prediction["skill"]
    arm = args["arm"]
    key = "arm." + arm
    reference = spatial.get(prediction["version"])
    prev = reference
    parked = rechecked = False
    for step in steps:
        targets, frame, ok, result = frames[step]
        grip = frame["state"][arm]["gap_mm"]
        t = next((t for t in targets if t["instance_id"] == key), None)
        # A legacy hang includes opening and homing. Its load constraint ends on release.
        if any(
            q["instance_id"] == "hand.gripper." + arm
            or (q["instance_id"] == key and "gripper" in q["action"])
            for q in targets
        ):
            break
        raw = dict(
            step=step,
            remaining=int(frame["state"]["remaining"]),
            grip_ok=1.5 < grip < 32,
            safe=not bool(result.get("guard_failure")),
            required_steps=costs.get(step),
        )
        s = spatial.get(step)
        if s:
            identity = s["identity"]
            require(
                identity["arm"] == arm
                and identity["object_id"] == args["target"]
                and identity["support_id"] == args["hook"]
                and identity["grasp_id"] == args.get("graspId", identity["grasp_id"]),
                "changed observation binding",
            )
            raw.update(visual(s, prev, reference))
            # Mirror Engine.read: a free wrist can still inspect a weak tip once.
            # This is eligibility to try, not a guarantee that IK will succeed.
            phase = s["phase"]
            if phase in ("observer", "observer-return"):
                parked = phase == "observer"
            if phase == "at-tip":
                raw["last_view"] = parked or rechecked or step >= 620
                if not raw["observed"]:
                    rechecked = True
            prev = s
        if t and t["capability"] == "move_eef":
            feedback = result["feedback"][key]
            missed = not ok and not result["done"]
            if op == "move":
                require(reference is not None, "move without an observed axis")
                prior_step = step - int(result["executed_steps"])
                previous = frames[prior_step][1]["arms"][key]
                start = np.array(previous["T_world_tcp"])[:3, 3]
                pose = np.asarray(frame["arms"][key]["T_world_tcp"])
                actual = pose[:3, 3]
                if not s:
                    # Preserve the measured grasp offset on older single-target strokes.
                    center = mm(actual) + pose[:3, :3] @ reference["centerTCP"]
                    raw["lateral_mm"] = axis_error(reference, center)
                goal = np.array(t["action"]["target_pose"][:3])
                direction = np.subtract(goal, start)
                length = float(np.linalg.norm(direction))
                if length > 1e-6:
                    u = direction / length
                    raw.update(
                        requested_mm=1000 * length, advanced_mm=float(1000 * ((actual - start) @ u))
                    )
                if s and s["phase"] == "retry-backoff":
                    raw.pop("requested_mm", None)
                    raw.pop("advanced_mm", None)
                if missed:
                    raw["recoverable"] = bool(
                        s
                        and s["phase"] == "stroke"
                        and s["outside_mm"] > -5
                        and s["mode"] == "observed"
                        and s["directAgeSteps"] == 0
                        and s["sigmaMM"] <= 4
                        and raw["remaining"] > 150
                        and abs(grip - reference["gripMM"]) < 1
                    )
                    if s:
                        raw["goal_error_mm"] = abs(args["depthMM"] + s["outside_mm"])
                raw["missed"] = missed
            elif missed:
                # A short approach can be handled locally if there is direct, fresh depth.
                tolerable = bool(
                    s
                    and s["phase"] == "at-tip"
                    and s["mode"] == "observed"
                    and s["directAgeSteps"] == 0
                    and s["lateral_mm"] <= 2
                    and s["sigmaMM"] <= 2.5
                    and feedback["position_error_m"] <= 0.008
                )
                raw.update(missed=True, recoverable=tolerable)
        yield Sample(**raw)


def evaluate_call(prediction, steps, frames, spatial, costs):
    args = prediction["params"]
    op = prediction["skill"]
    limits = move_limits(args) if op == "move" and args.get("direction") == "inward" else {}
    retries = limits.get("maxRetries", 0) if limits.get("allowBackoff") else 0
    if op == "align":
        retries = 1
    policy = Limits(max_lateral_mm=limits.get("maxLateralErrorMM"), retries=retries)
    monitor = ExecutionMonitor(policy)
    baseline = ExecutionMonitor(policy)
    patient = ExecutionMonitor(policy)
    samples = []
    for x in sample_stream(prediction, steps, frames, spatial, costs):
        decision = monitor.assess(x)
        view = spatial.get(x.step, {})
        phase = view.get("phase")
        original = baseline.assess(replace(x, last_view=True) if phase == "at-tip" else x)
        delayed = patient.assess(replace(x, pending_view=phase == "observer"))
        samples.append(
            dict(
                delayedStatus=delayed.status,
                delayedReason=delayed.reason,
                sample=asdict(x),
                **asdict(decision),
                baselineStatus=original.status,
                baselineReason=original.reason,
                phase=phase,
                sourceViews=view.get("sourceViews", []),
                normalAgeSteps=view.get("normalAgeSteps"),
                outsideMM=view.get("outside_mm"),
                openingMM=view.get("openingMM"),
                gripMM=frames[x.step][1]["state"][args["arm"]]["gap_mm"],
            )
        )
    return samples


def first_alert(samples, field="status"):
    return next((r for r in samples if r[field] in ALERTS), None)


def classify(samples, failed, end, field="status"):
    alert = first_alert(samples, field)
    if not alert:
        return ("missed" if failed else "quiet"), None
    lead = end - alert["sample"]["step"]
    return ("false_alarm" if not failed else "early" if lead > 0 else "same_step"), lead


def replay(directory):
    """Use receipt times only to delimit calls. Attach outcome labels after inference."""
    initial = read(directory / "initial.json")
    ep = initial["episode_id"]
    require(
        read(directory / "group.json")["eval_seed"] == 1
        and initial["steps"] == 0
        and initial["task"] == "hang_mugs_random"
        and initial["step_limit"] == 800,
        "unexpected group, task or horizon",
    )
    frames = telemetry(directory, ep)
    spatial = {}
    for s in records(directory / "spatial.jsonl"):
        require(s["identity"]["episode"] == ep, "changed spatial episode")
        spatial[s["step"]] = s
    costs = dict(observer_costs(directory))
    predictions = {}
    actions = []
    other_failures = []
    used = set()
    for e in records(directory / "events.jsonl"):
        if e["path"].endswith("/ego/predict") and e["result"].get("id"):
            predictions[e["result"]["id"]] = e["result"]
        if not e["path"].endswith("/skill/run"):
            continue
        token = e["request"]["receipt"]
        require(token not in used, "repeated receipt")
        used.add(token)
        pred = predictions[token]
        name = pred["skill"]
        start, end = pred["version"], e["step"]
        if name not in ("align", "move", "hang"):
            if e["result"]["state"] == "failed":
                other_failures.append(dict(op=name, step=end))
            continue
        steps = sorted(t for t in frames if start < t <= end)
        samples = evaluate_call(pred, steps, frames, spatial, costs)
        job = e["result"]
        require(job["skill"] == name and job["receipt"] == token, "changed action")
        failed = job["state"] == "failed"
        label, lead = classify(samples, failed, end)
        baseline_label, baseline_lead = classify(samples, failed, end, "baselineStatus")
        delayed_label, delayed_lead = classify(samples, failed, end, "delayedStatus")
        alert = first_alert(samples)
        if alert:
            alert = dict(episode=ep, receipt=token, op=name, params=pred["params"], **alert)
        actions.append(
            dict(
                op=name,
                start=start,
                end=end,
                receipt=token,
                params=pred["params"],
                samples=samples,
                failed=failed,
                alert=alert,
                baselineLabel=baseline_label,
                baselineLead=baseline_lead,
                delayedLabel=delayed_label,
                delayedLead=delayed_lead,
                label=label,
                lead=lead,
                message=job["message"][:160] if failed else "",
            )
        )
    official = read(directory / "evaluation.json")
    require(
        official["episode_id"] == ep and official["done"] and official["seed"] == initial["seed"],
        "unbound terminal result",
    )
    return dict(
        run=directory.parent.name,
        layout=int(initial["seed"]),
        episode=ep,
        score=round(official["score"] * 100, 2),
        success=official["success"],
        steps=int(official["steps"]),
        actions=actions,
        otherFailures=other_failures,
        costs=costs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    episodes = []
    seen = set()
    for group, names in (("staged", STAGED), ("combined", COMBINED)):
        for name in names:
            for directory in sorted((args.root / name).glob("layout-??")):
                item = replay(directory)
                require(item["episode"] not in seen, "duplicate episode")
                seen.add(item["episode"])
                episodes.append(dict(group=group, **item))
                print(name, item["layout"], [r["label"] for r in item["actions"]], flush=True)
    require(episodes, "no matching archives")
    with args.output.open("x") as file:
        json.dump(episodes, file, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
