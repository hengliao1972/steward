"""Export the visible messages of one RSI benchmark task for tool-calling SFT."""

import json
import re
from pathlib import Path

from . import deepseek
from .annotation import require

_HARNESS_NOTICES = (
    "Check the [exit code: N] marker on every bash result",
    "Track every background job id you start.",
    "create_goal may infer goal intent from a direct human request",
    "Use the workflow tool ONLY when the user explicitly asks for a workflow",
)


def robot_prompt(text):
    """Drop only trailing Harness notices for capabilities outside RSI's tool set."""
    paragraphs = text.rstrip().split("\n\n")
    while paragraphs and paragraphs[-1].startswith(_HARNESS_NOTICES) and "\n" not in paragraphs[-1]:
        paragraphs.pop()
    return "\n\n".join(paragraphs)


def clean(value):
    """Remove local endpoints and refuse credentials, private paths and reasoning fields."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    text = re.sub(r"http://(?:127\.0\.0\.1|localhost):[0-9]+", "local-ego", text)
    require(
        not re.search(
            r"(?i)(?:authorization:|bearer\s+|api[_-]?key|sk-[0-9a-z_-]{12,}|/root/|/mnt/|reasoning_content)", text
        ),
        "sensitive content, skipping trajectory",
    )
    return json.loads(text)


def _text(parts):
    return "\n".join(p["text"] for p in parts if p["type"] == "text")


def tool_text(parts):
    """Omit local preview paths and Harness attachment IDs, including recalled images."""
    return clean_feedback(_text(parts))


def clean_feedback(text):
    """Strip private image references, including JSON nested in a recalled tool result."""
    if '"imagePaths"' not in text and "attachmentId" not in text:
        return text
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return text
    if not isinstance(result, dict):
        return text
    changed = False
    if isinstance(result.get("imagePaths"), dict):
        del result["imagePaths"]
        changed = True
    memory = result.get("fromMemory")
    if isinstance(memory, dict) and isinstance(memory.get("content"), list):
        for block in memory["content"]:
            if not isinstance(block, dict):
                continue
            attachment = block.get("attachment")
            if block.get("type") == "image" and isinstance(attachment, dict) and "attachmentId" in attachment:
                del attachment["attachmentId"]
                changed = True
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                cleaned = clean_feedback(block["text"])
                if cleaned != block["text"]:
                    block["text"] = cleaned
                    changed = True
    if changed:
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    return text


def _session(home, task):
    """Read the initial prompt and the active tool definitions at each DeepSeek reply."""
    import zstandard

    from ..world.thinking import session_files

    paths = [Path(p) for p in session_files(str(home)) if Path(p).parent.name == task["session"]]
    require(len(paths) == 1 and task["turn"] == 1, "expected one dedicated RSI benchmark session")
    require(paths[0].resolve().is_relative_to(home.resolve()), "session outside RSI home")
    system, replies = [], {}
    initial = active = None
    native = False
    try:
        with zstandard.open(paths[0], "rt", encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["type"] == "system/message" and initial is None:
                    system.append(_text(event["data"]["message"]["content"]))
                elif event["type"] == "request/header":
                    header = event["data"]["header"]
                    active = header["tools"]
                    require(system and active, "missing RSI prompt or tool definitions")
                    if initial is None:
                        initial = active
                        native = header.get("config", {}).get("provider") == "deepseek-official"
                        if not native:
                            break
                elif native and event["type"] == "assistant/message":
                    data = event["data"]
                    msg = data["message"]
                    require(msg["source"]["replayState"]["response"]["kind"] == "deepseek-messages",
                            "unexpected DeepSeek response format")
                    require(data["step"] not in replies, "duplicate assistant step")
                    replies[data["step"]] = (active, [b for b in msg["content"] if b["type"] in ("text", "tool-call")])
    except zstandard.ZstdError as exc:
        raise ValueError("cannot decode the RSI session") from exc
    require(initial is not None, "missing RSI request header")
    tools = [{"type": "function", "function": t} for t in initial]
    return robot_prompt("\n".join(system)), tools, replies if native else None


def read_attempts(log):
    """Align model attempts and visible target positions, retaining retries without a response."""
    rows = []
    cursor = 1  # conversation.build writes the system message first.
    for event in log:
        if event["type"] == "model_call":
            require(event["modelCalls"] == len(rows) + 1, "nonsequential model call")
            rows.append({"request": len(rows) + 1, "decision_step": None, "status": "no_reply"})
        elif event["type"] == "decision":
            require(rows and rows[-1]["decision_step"] is None, "decision without model call")
            rows[-1].update(decision_step=event["step"], status="reply")
            if any(b["type"] == "tool-call" or (b["type"] == "text" and b["text"]) for b in event["content"]):
                rows[-1]["target_message"] = cursor
                cursor += 1
        elif event["type"] in ("input", "feedback"):
            cursor += 1
    return rows


def build(home, log, meta):
    """Preserve input, visible assistant text, parallel calls and feedback in memory order."""
    task = log[0]
    require(task["type"] == "task" and task["version"] == meta["version"], "wrong RSI task version")
    require(sum(r["type"] == "model_call" for r in log) == meta["calls"], "wrong RSI request count")
    system, tools, replies = _session(home, task)
    messages = [{"role": "system", "content": system}]
    for row in log:
        if row["type"] == "input":
            messages.append({"role": "user", "content": _text(row["message"])})
        elif row["type"] == "decision":
            text = _text(row["content"])
            group = [
                {
                    "id": part["id"],
                    "type": "function",
                    "function": {"name": part["name"], "arguments": part["arguments"]},
                }
                for part in row["content"]
                if part["type"] == "tool-call"
            ]
            if group:
                messages.append({"role": "assistant", "content": text or None, "tool_calls": group})
            elif text:
                messages.append({"role": "assistant", "content": text})
        elif row["type"] == "feedback":
            messages.append({"role": "tool", "tool_call_id": row["call"], "content": tool_text(row["content"])})
    sample = clean({"messages": messages, "tools": tools})
    if replies is None:
        return sample
    names = {t["id"]: t["function"]["name"] for msg in messages for t in msg.get("tool_calls", [])}
    outcomes = {r["call"]: r["status"] for r in log if r["type"] == "feedback"}
    calls = [{"call": key, "status": outcomes.get(key, "unanswered"), "tool": name} for key, name in names.items()]
    return clean(deepseek.render(sample, meta, replies, read_attempts(log), calls))


def with_camera_images(messages, frames, attempts):
    """Link each camera result to its original JPEG and the first request that referenced it."""
    first_request = {}
    for attempt in attempts:
        for inputs in [*attempt.get("prior_serializations", []), attempt["inputs"]]:
            for item in inputs:
                first_request.setdefault(item["observation_id"], attempt["request"])

    by_call = {}
    for frame in frames:
        by_call.setdefault(frame["tool_call_id"], []).append({
            "type": "image",
            "path": "observations/" + frame["image"]["path"],
            "first_request": first_request.get(frame["observation_id"]),
        })
    result = []
    for message in messages:
        if message["role"] == "tool" and message["tool_call_id"] in by_call:
            message = message | {"images": by_call.pop(message["tool_call_id"])}
        result.append(message)
    require(not by_call, "camera observation without a tool message")
    return result


def text_messages(messages):
    """Remove episode image references before selecting the inputs for a training target."""
    return [{k: v for k, v in msg.items() if k != "images"} if "images" in msg else msg for msg in messages]


def matches_instruction(instruction, text):
    """Match the task as submitted by chat, retaining the evaluator's original text in metadata."""
    submitted = instruction.strip()
    return bool(submitted) and submitted in text


def verify(sample, meta, calls):
    """Match each function call and result to the episode's ordered tool log."""
    messages, tools = sample["messages"], sample["tools"]
    require(
        len(messages) >= 3 and messages[0]["role"] == "system" and messages[0]["content"], "missing conversation prompt"
    )
    require(messages[1]["role"] == "user" and matches_instruction(meta["instruction"], messages[1]["content"]),
            "wrong conversation task")
    require(isinstance(tools, list), "expected a list of tool definitions")
    native = sample.get("format") == deepseek.FORMAT
    if native:
        deepseek.verify(sample, meta, calls)
        messages = deepseek.function_messages(sample)
        names = {t["name"] for t in tools}
    else:
        names = {t["function"]["name"] for t in tools if t["type"] == "function"}
    require(len(names) == len(tools) and names, "invalid tool definitions")
    pending, answered = {}, set()
    cursor = turns = 0
    for msg in messages[1:]:
        role, text = msg["role"], msg["content"]
        if role == "tool":
            key = msg["tool_call_id"]
            require(key in pending and pending.pop(key) == text, "unexpected or changed tool feedback")
            answered.add(key)
            continue
        require(not pending, "missing tool feedback before next message")
        if role == "user":
            require(isinstance(text, str) and text, "empty user message")
            continue
        group = msg.get("tool_calls", [])
        require(
            role == "assistant" and (text or group) and (text is None or isinstance(text, str)),
            "invalid assistant message",
        )
        turns += 1
        for item in group:
            key, fn = item["id"], item["function"]
            require(cursor < len(calls) and key not in pending and key not in answered, "unexpected tool call")
            row = calls[cursor]
            require(
                key == row["call"]
                and item["type"] == "function"
                and fn["name"] == row["tool"]
                and (row["tool"] in names or (native and row["status"] == "error"))
                and isinstance(fn["arguments"], str)
                and json.loads(fn["arguments"]) == row["arguments"],
                "conversation differs from tool log",
            )
            if native and row["status"] == "unanswered":
                require(msg is messages[-1] and not row["feedback"], "unanswered call must end the conversation")
                answered.add(key)
            else:
                pending[key] = row["feedback"]
            cursor += 1
    require(cursor == len(calls) and not pending, "incomplete conversation")
    require(0 < turns <= meta["calls"], "wrong assistant turn count")


def training_sample(sample):
    """Keep all assistant targets and their preceding context for text-only SFT."""
    messages = text_messages(sample["messages"])
    last = max(i for i, msg in enumerate(messages) if msg["role"] == "assistant")
    return {"messages": messages[: last + 1], "tools": sample["tools"]}


def multimodal_samples(sample, frames, attempts, episode_path, episode_id):
    """Yield one supervised assistant target per recorded reply with that request's images only."""
    if sample.get("format") == deepseek.FORMAT:
        yield from deepseek.samples(sample, directory=episode_path + "/")
        return
    messages = text_messages(sample["messages"])
    by_id = {r["observation_id"]: r for r in frames}
    targets = [i for i, msg in enumerate(messages) if msg["role"] == "assistant"]
    require(targets == [r["target_message"] for r in attempts if "target_message" in r],
            "model replies differ from conversation")
    for row in attempts:
        if "target_message" not in row:
            continue
        target = row["target_message"]
        prefix = messages[:target + 1]
        positions = {m["tool_call_id"]: i for i, m in enumerate(prefix) if m["role"] == "tool"}
        observations = []
        for image in row["inputs"]:
            frame = by_id[image["observation_id"]]
            key = frame["tool_call_id"]
            require(key in positions, "request refers to an unavailable camera result")
            i = positions[key]
            msg = prefix[i]
            base = episode_path + "/observations/"
            path = base + image["path"]
            blocks = msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}]
            blocks = [*blocks, {"type": "image", "path": path}]
            prefix[i] = msg | {"content": blocks}
            observations.append({
                "observation_id": frame["observation_id"],
                "tool_message": i,
                "tool_call_id": key,
                "camera": frame["camera"],
                "image": path,
                "jpeg": base + frame["image"]["path"],
                "depth": base + frame["depth"]["path"],
                "mask": base + frame["segmentation"]["path"],
            })
        yield dict(episode_id=episode_id, request=row["request"], step=row["decision_step"],
                   target_message=target, messages=prefix, tools=sample["tools"], observations=observations)
