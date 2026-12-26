"""Align RSI command blocks with control transitions. Unknown motions require review."""

import json
from itertools import groupby, pairwise

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def feedback(call):
    try:
        result = json.loads(call.get("feedback", ""))
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


def align_tools(calls, steps):
    """Only Execute advances this lockstep simulation. Preserve instant events and errors."""
    clock = np.array([r["time"] for r in steps])
    now, events, blocks = 0, [], []
    for i, call in enumerate(calls):
        fb = feedback(call)
        event = {
            "row": i,
            "step": call["step"],
            "call": call["call"],
            "tool": call["tool"],
            "status": call.get("status"),
            "start_step": now,
            "end_step": now,
            "timing": "between_executions",
        }
        if call["tool"] == "Execute" and "started" in fb and "finished" in fb:
            stamps = [fb["started"], fb["finished"]]
            require(
                all(type(t) in (float, int) and np.isfinite(t) for t in stamps),
                f"Execute step {call['step']} has incomplete stamps",
            )
            a, b = [int(np.argmin(abs(clock - t))) for t in stamps]
            require(
                np.allclose(clock[[a, b]], stamps, atol=0.0001, rtol=0) and a == now and b >= a,
                f"Execute step {call['step']} has inconsistent stamps",
            )
            event.update(
                timing="simulation_clock",
                end_step=b,
                job_state=fb["state"],
                plan_step=fb.get("planStep", call["arguments"].get("planStep")),
            )
            if b > a:
                blocks.append(event)
            now = b
        elif call["tool"] == "Observe" and isinstance(fb.get("t"), (int, float)):
            require(abs(fb["t"] - clock[now]) < 0.001, "observation stamp does not match the simulation")
            event.update(timing="observation_clock", camera=fb.get("camera"))
        events.append(event)
    require(now == len(steps) - 1, "unassigned control transitions")
    return events, blocks


# Each row consumes one or more consecutive groups of commands issued at distinct steps.
# A group can contain a hold, a base stop and the actual motion command at the same stamp.
def recipe(ep, block, plan, previous):
    task = ep["task"]
    if ep["benchmark"] == "libero":
        if not previous:
            obj = next(
                (
                    name
                    for token, name in [
                        ("black_bowl", "黑碗"),
                        ("milk", "牛奶纸盒"),
                        ("chocolate_pudding", "巧克力布丁"),
                        ("butter", "黄油"),
                    ]
                    if token in task
                ),
                None,
            )
            require(obj and task.endswith(("_on_the_plate", "_in_the_basket")), f"Unknown transfer {task}")
            dst = "盘子" if task.endswith("_on_the_plate") else "篮子"
            return (
                "pick_and_place",
                ep["instruction"],
                obj,
                dst,
                [
                    (
                        "pick",
                        "抓取" + obj,
                        [
                            ("open_gripper", "张开夹爪", "open", 3),
                            ("approach", "移动到" + obj + "上方", "tcp", 1),
                            ("descend", "分两段下降到抓取高度", "tcp", 2),
                            ("grasp", "合爪夹取" + obj, "close", 6),
                            ("lift", "抬升" + obj, "tcp", 2),
                        ],
                    ),
                    ("transport", "搬运到" + dst + "上方", [("carry", "经过中间点移到" + dst + "上方", "tcp", 2)]),
                    (
                        "place",
                        "将" + obj + "放到" + dst + ("上" if dst == "盘子" else "中"),
                        [
                            ("lower", "下降到放置高度", "tcp", 1),
                            ("release", "张开夹爪尝试释放", "open", 5),
                            ("retreat", "抬高夹爪避开容器", "tcp", 1),
                        ],
                    ),
                ],
            )
        require(
            task == "pick_up_the_milk_and_place_it_in_the_basket" and len(previous) == 1,
            "New recovery motion requires a reviewed recipe",
        )
        return (
            "recover_placement",
            "首次放置后牛奶仍在篮口上方，重新夹持并下移",
            "牛奶纸盒",
            "篮子",
            [
                ("regrasp", "重新夹持牛奶纸盒", [("reclose", "再次合爪", "close", 1)]),
                (
                    "correct_placement",
                    "调整落点并降低纸盒",
                    [
                        ("realign", "将纸盒移向篮子中央", "tcp", 1),
                        ("lower_into_basket", "向篮内下降，达标后结束", "tcp", 1),
                    ],
                ),
            ],
        )
    require(not previous, "Review additional contact attempts before exporting")
    actions = plan["arguments"].get("actions", [])
    require(len(actions) == 1 and actions[0].get("action") == "contact", "Unrecognized RoboCasa plan")
    mode = actions[0].get("motion")
    close = ("close_gripper", "合爪准备接触", "close", 1)
    back = ("back_up", "底盘后退留出操作空间", "base", 1)
    if mode == "upper_button" and task == "StartCoffeeMachine":
        return (
            "operate_appliance",
            "按下咖啡机上方面板的开关",
            "咖啡机",
            "上方面板按钮",
            [
                ("prepare", "调整按键站位", [close, back]),
                (
                    "press_button",
                    "对准并按压咖啡机按钮",
                    [("align_button", "移动到按钮前方", "tcp", 1), ("press", "沿面板法向向前按压", "tcp", 1)],
                ),
                ("withdraw", "离开面板", [("retract", "向后上方回撤", "tcp", 1)]),
            ],
        )
    if mode == "lever_down" and task == "TurnOnToaster":
        return (
            "operate_appliance",
            "下压烤面包机拨杆",
            "烤面包机",
            "前面板拨杆",
            [
                ("prepare", "准备接触拨杆", [close, ("approach", "接近拨杆上方", "tcp", 1)]),
                (
                    "press_lever",
                    "对准拨杆并下压",
                    [("align_lever", "将夹爪对准拨杆", "tcp", 1), ("press_down", "下压拨杆", "tcp", 1)],
                ),
            ],
        )
    if mode in ("drawer_left", "drawer_right") and task == "CloseDrawer":
        side = "左" if mode == "drawer_left" else "右"
        return (
            "close_drawer",
            "调整站位并推合" + side + "侧抽屉",
            side + "侧抽屉",
            "抽屉前板",
            [
                ("position_base", "移至抽屉正前方", [close, back, ("strafe", "向" + side + "侧横移", "base", 1)]),
                (
                    "align",
                    "根据深度对准抽屉前板",
                    [("reach", "将手臂伸向前板上方", "tcp", 1), ("lower", "下降至前板高度", "tcp", 1)],
                ),
                ("push_shut", "向前推合抽屉", [("push_forward", "保持手臂姿态，底盘向前推进", "base", 1)]),
            ],
        )
    if mode == "swing_shut" and task == "CloseMicrowave":
        return (
            "close_door",
            "绕到门侧并推合微波炉门",
            "微波炉",
            "左铰链门板",
            [
                ("position_base", "调整至门板外侧", [close, back, ("strafe_left", "底盘向左横移", "base", 1)]),
                (
                    "align",
                    "接近敞开的门板",
                    [("raise_arm", "抬臂至门板高度", "tcp", 1), ("approach_door", "向前接近门板", "base", 1)],
                ),
                (
                    "swing_door",
                    "沿门扇转动方向推合",
                    [
                        ("sweep_arm", "手臂向右扫推", "tcp", 1),
                        ("strafe_right", "底盘向右横移带动扫推", "base", 1),
                        ("push_forward", "向前推至关门判定触发", "tcp", 1),
                    ],
                ),
            ],
        )
    raise ValueError(f"No reviewed recipe for {task} / {mode}")


def command_kind(row):
    c = row["command"]
    return c.get("gripper") or next(iter(c))


def _settling_start(steps):
    """The first passive transition starts one step before its measured exposure."""
    return next((i - 1 for i, step in enumerate(steps) if "settling_motion" in step), len(steps) - 1)


def _evidence(steps, start, end):
    return {
        "holding_before": steps[start]["gripper"].get("holding"),
        "holding_after": steps[end]["gripper"].get("holding"),
        "holding_changes": [
            {"step": i, "holding": steps[i]["gripper"].get("holding")}
            for i in range(start + 1, end + 1)
            if steps[i]["gripper"].get("holding") != steps[i - 1]["gripper"].get("holding")
        ],
        "task_success_at_end": steps[end]["success"],
    }


def annotate(uid, ep, steps, commands, calls):
    """Keep reviewed command ranges separate from any passive motion in the final Execute."""
    n, clock = len(steps) - 1, [s["time"] for s in steps]
    cutoff = _settling_start(steps)
    events, blocks = align_tools(calls, steps)
    groups = []
    for k, items in groupby(enumerate(commands), key=lambda x: x[1]["step"]):
        items = list(items)
        groups.append({"start_step": k, "command_rows": [i for i, _ in items], "kind": command_kind(items[-1][1])})
    require(groups and groups[0]["start_step"] == 0 and groups[-1]["start_step"] <= n, "invalid commands")
    terminal = groups.pop()["command_rows"] if groups[-1]["start_step"] == n else []
    for i, g in enumerate(groups):
        g["end_step"] = groups[i + 1]["start_step"] if i + 1 < len(groups) else cutoff
        require(g["end_step"] > g["start_step"], "unordered command stream")
    nodes = []

    def node(level, key, title, start, end, parent=None, **more):
        require(0 <= start < end <= n, "invalid bounds")
        row = dict(
            id=f"s{len(nodes):03d}",
            parent_id=parent["id"] if parent else None,
            level=level,
            label=key,
            instruction=title,
            start_step=start,
            end_step=end,
            start_s=round(clock[start] - clock[0], 6),
            end_s=round(clock[end] - clock[0], 6),
            children=[],
            **more,
        )
        nodes.append(row)
        if parent:
            parent["children"].append(row["id"])
        return row

    task = node("task", ep["task"], ep["instruction"], 0, n, success=ep["success"], evidence="eval.json")
    pos = 0
    for j, b in enumerate(blocks):
        a, z = b["start_step"], b["end_step"]
        execute = calls[b["row"]]
        plan = next(
            (
                q
                for q in calls[: b["row"]]
                if q["tool"] == "Plan" and q["step"] == b["plan_step"] and q["status"] == "completed"
            ),
            None,
        )
        require(plan is not None, "Execute lacks a successful Plan")
        name, title, obj, target, skills = recipe(ep, b, plan, blocks[:j])
        first = pos
        sub = node(
            "subtask",
            name,
            title,
            a,
            z,
            task,
            object=obj,
            target=target,
            attempt=j + 1,
            plan_step=plan["step"],
            execute_step=b["step"],
            plan_call=plan["call"],
            execute_call=execute["call"],
            expected=plan["arguments"].get("expected"),
            verify=execute["arguments"].get("verify"),
            motion=(plan["arguments"].get("actions") or [{}])[0].get("motion"),
            task_success_at_end=steps[z]["success"],
            job_state=b["job_state"],
        )
        require(pos < len(groups) and groups[pos]["start_step"] == a, "missing execution boundary")
        for skill, desc, parts in skills:
            if pos == len(groups) or groups[pos]["start_step"] >= z:
                break
            start = groups[pos]["start_step"]
            limit = min(z, groups[min(len(groups), pos + sum(r[-1] for r in parts)) - 1]["end_step"])
            mid = node("skill", skill, desc, start, limit, sub, object=obj, target=target)
            for key, description, kind, count in parts:
                if pos == len(groups) or groups[pos]["start_step"] >= z:
                    break
                chunk = [g for g in groups[pos : pos + count] if g["start_step"] < z]
                require(
                    chunk and all(g["kind"] == kind and g["end_step"] <= z for g in chunk),
                    f"{ep['task']} unexpected command for {key} at group {pos}",
                )
                start, end = chunk[0]["start_step"], chunk[-1]["end_step"]
                node(
                    "primitive",
                    key,
                    description,
                    start,
                    end,
                    mid,
                    command_kind=kind,
                    command_rows=[i for g in chunk for i in g["command_rows"]],
                    evidence=_evidence(steps, start, end),
                )
                pos += len(chunk)
        require(pos > first and groups[pos - 1]["end_step"] == min(z, cutoff), "unclassified commands in Execute")
        if z > cutoff:
            mid = node("skill", "settling", "等待场景稳定", cutoff, z, sub)
            node("primitive", "hold_position", "保持当前姿态", cutoff, z, mid,
                 command_kind="hold", command_rows=[], evidence=_evidence(steps, cutoff, z))
    require(pos == len(groups), "unclassified actions")
    # The same row in tool_calls.jsonl carries the full arguments and feedback.
    return {
        "episode_id": uid,
        "root": task["id"],
        "segments": nodes,
        "tool_events": [{k: e[k] for k in ("row", "start_step", "end_step", "timing")} for e in events],
        "terminal_command_rows": terminal,
    }


def observed_motion(group, start, end):
    """Classify only what the command or finger feedback establishes."""
    for cmd in reversed(group):
        grip = cmd.get("gripper")
        if isinstance(grip, dict):
            grip = next(iter(grip.values()), None)
        if grip in ("close", "open"):
            return (
                "grasp_attempt" if grip == "close" else "release_attempt",
                "close_gripper" if grip == "close" else "open_gripper",
                "gripper",
            )
        if any(key in cmd for key in ("tcp", "joints", "lift", "reach", "wrist_pitch", "wrist_roll", "wrist_yaw")):
            if not start.get("tcp") or not end.get("tcp"):
                return ("position_arm", "move_arm", "arm")
            dz = end["tcp"]["p"][2] - start["tcp"]["p"][2]
            direction = "raise" if dz > 0 else "lower" if dz < 0 else "move"
            return ("transport" if start["gripper"].get("holding") else "position_arm", direction + "_tcp", "arm")
        if "base" in cmd:
            return ("position_base", "move_base" if any(cmd["base"]) else "stop_base", "base")
    return ("control", "maintain_control" if not group else "apply_command", "other")


def observed(uid, ep, steps, commands, calls, events):
    """Group actual command intervals by active tools, without guessing the manipulation target."""
    n = len(steps) - 1
    nodes = []

    def add(level, label, a, b, parent=None, **fields):
        node = dict(
            id=f"s{len(nodes):03d}",
            level=level,
            label=label,
            instruction=label,
            parent_id=parent["id"] if parent else None,
            children=[],
            start_step=a,
            end_step=b,
            start_s=round(steps[a]["time"] - steps[0]["time"], 6),
            end_s=round(steps[b]["time"] - steps[0]["time"], 6),
            **fields,
        )
        nodes.append(node)
        if parent:
            parent["children"].append(node["id"])
        return node

    root = add("task", ep["task"], 0, n, success=ep["success"], evidence="eval.json")
    root["instruction"] = ep["instruction"]
    grouped = {}
    for i, c in enumerate(commands):
        grouped.setdefault(c["step"], []).append(i)
    terminal = grouped.pop(n, [])
    cutoff = _settling_start(steps)
    boundaries = sorted({0, cutoff, n, *grouped, *(event[k] for event in events for k in ("start_step", "end_step"))})
    intervals = []
    for a, b in pairwise(boundaries):
        active = tuple(e["row"] for e in events if e["start_step"] <= a and b <= e["end_step"])
        rows = grouped.get(a, [])
        if a >= cutoff:
            skill, action, kind = "settling", "hold_position", "hold"
        else:
            skill, action, kind = observed_motion([commands[r]["command"] for r in rows], steps[a], steps[b])
        intervals.append((active, skill, action, kind, a, b, rows))
    for attempt, (active, parts) in enumerate(groupby(intervals, key=lambda part: part[0]), 1):
        parts = list(parts)
        a, b = parts[0][4], parts[-1][5]
        name = "+".join(calls[r]["tool"] for r in active) or "controller_motion"
        sub = add(
            "subtask",
            name,
            a,
            b,
            root,
            tool_rows=list(active),
            attempt=attempt,
            task_success_at_end=steps[b]["success"],
        )
        for skill, items in groupby(parts, key=lambda part: part[1]):
            items = list(items)
            mid = add("skill", skill, items[0][4], items[-1][5], sub)
            for _, _, action, kind, x, y, cmdrows in items:
                add(
                    "primitive",
                    action,
                    x,
                    y,
                    mid,
                    command_kind=kind,
                    command_rows=cmdrows,
                    evidence=_evidence(steps, x, y),
                )
    return {
        "episode_id": uid,
        "root": root["id"],
        "segments": nodes,
        "method": "observed_commands",
        "tool_events": events,
        "terminal_command_rows": terminal,
    }
