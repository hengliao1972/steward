"""RoboDojo only. After the DS server exits, keep final joint targets without changing either jaw."""

import json

import numpy as np

from .device import check, dump, kin


def idle_targets(q, count, dt):
    check(1 <= count <= 3 and abs(dt - 0.04) < 1e-7, "unexpected simulation control interval")
    lo, hi = np.asarray(kin.JOINT_LIMITS).T
    targets = []
    for arm in ("left", "right"):
        v = np.asarray(q[arm], float)
        check(v.shape == (6,) and np.isfinite(v).all(), "invalid final joint snapshot")
        # A limit-adjacent feedback value can lie outside command bounds. Never clip it.
        # RoboDojo holds any omitted arm at measured joints and retains gripper targets.
        if (v < lo - 1e-6).any() or (v > hi + 1e-6).any():
            continue
        targets.append(
            dict(
                instance_id="arm." + arm,
                capability="move_joints",
                action=dict(
                    positions=v.tolist(), duration_s=count * dt, completion="commands_sent"
                ),
            )
        )
    check(targets, "no stationary native joint target within bounds")
    return targets


def capture_depth(b):
    # Optional offline evidence only. Missing depth does not invalidate a native score.
    for view in ("front", "left", "right"):
        try:
            b.cloud(view)
        except Exception as exc:
            print(view, "depth unavailable", b.step, str(exc)[:120], flush=True)


def finish(b):
    initial = b.state()
    check(
        initial["steps"] == b.step
        and initial["episode_id"] == b.episode
        and initial["task"] == "hang_mugs_random"
        and initial["step_limit_enabled"]
        and initial["step_limit"] == 800,
        "simulation changed after policy",
    )
    start = b.step
    dt = b.spec["control_dt_s"]
    q = {a: np.array(b.q[a], copy=True) for a in ("left", "right")}
    state = initial
    first = b.writes + 1
    record = dict(
        episode=b.episode,
        policySteps=start,
        limit=800,
        controlInterval=dt,
        firstDispatch=first,
        joints=q,
        source="stationary joint targets from last policy snapshot; no gripper command",
    )
    dump(b.out / "policy-end.json", record)
    step = start
    with (b.out / "idle.jsonl").open("x") as log:
        while not state["done"]:
            n = min(3, 800 - step)
            targets = idle_targets(q, n, dt)
            current = b.state()
            check(
                not current["done"]
                and current["episode_id"] == b.episode
                and current["steps"] == step,
                "unexpected session or movement in scoring interval",
            )
            # A frozen evaluation-only operation, unavailable to the policy. No pose, IK,
            # home, release, retry or score-dependent choice is made in this interval.
            reply = b.send(targets, system=True)
            state = b.state()
            end = int(state["steps"])
            print(
                json.dumps(
                    dict(
                        dispatch=b.writes,
                        start=step,
                        end=end,
                        ok=bool(reply.get("ok")),
                        done=state["done"],
                    )
                ),
                file=log,
                flush=True,
            )
            check(
                state["episode_id"] == b.episode and step < end <= step + n,
                "invalid stationary step receipt " + str(reply.get("error", ""))[:150],
            )
            # XR also reports a normal, unsuccessful timeout as an ActionFailed.
            if not reply.get("ok"):
                result = reply.get("details", {}).get("result", {}).get("result", {})
                check(
                    state["done"]
                    and result.get("done")
                    and result.get("episode_id") == b.episode
                    and result.get("executed_steps") == end - step
                    and not result.get("guard_failure"),
                    "stationary command failed " + str(reply.get("error", ""))[:150],
                )
            if end // 100 > step // 100 or state["done"]:
                print("RoboDojo horizon", end, flush=True)
            if not state["done"] and any(step < k <= end for k in (770, 785)):
                b.observe()
                check(b.step == end, "snapshot step mismatch")
                capture_depth(b)
            step = end
    check(
        step <= 800
        and (step == 800 or state.get("terminated"))
        and state["terminated"] != state["truncated"],
        "unexpected early end",
    )
    if step != start:
        b.observe()
    check(b.step == step and b.done, "terminal observation missing")
    capture_depth(b)
    dump(
        b.out / "terminal.json",
        dict(
            episode=b.episode,
            policySteps=start,
            idleSteps=step - start,
            steps=step,
            terminated=state.get("terminated"),
            truncated=state.get("truncated"),
            done=state["done"],
            lastDispatch=b.writes,
        ),
    )
