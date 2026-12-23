"""Export the visible messages of one Doro benchmark task for tool-calling SFT."""

import json
import re
from pathlib import Path

from .annotation import require

_HARNESS_NOTICES = (
    "Check the [exit code: N] marker on every bash result",
    "Track every background job id you start.",
    "create_goal may infer goal intent from a direct human request",
    "Use the workflow tool ONLY when the user explicitly asks for a workflow",
)


def robot_prompt(text):
    """Drop only trailing Harness notices for capabilities outside Doro's tool set."""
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


def _prompt(home, task):
    """Read only the initial prompt and function definitions of the task's dedicated session."""
    import zstandard

    from ..world.thinking import session_files

    paths = [Path(p) for p in session_files(str(home)) if Path(p).parent.name == task["session"]]
    require(len(paths) == 1 and task["turn"] == 1, "expected one dedicated Doro benchmark session")
    require(paths[0].resolve().is_relative_to(home.resolve()), "session outside Doro home")
    system = []
    try:
        with zstandard.open(paths[0], "rt", encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["type"] == "system/message":
                    system.append(_text(event["data"]["message"]["content"]))
                elif event["type"] == "request/header":
                    tools = event["data"]["header"]["tools"]
                    require(system and tools, "missing Doro prompt or tool definitions")
                    return robot_prompt("\n".join(system)), [{"type": "function", "function": t} for t in tools]
    except zstandard.ZstdError as exc:
        raise ValueError("cannot decode the Doro request header") from exc
    raise ValueError("missing Doro request header")


def build(home, log, meta):
    """Preserve input, visible assistant text, parallel calls and feedback in memory order."""
    task = log[0]
    require(task["type"] == "task" and task["version"] == meta["version"], "wrong Doro task version")
    require(sum(r["type"] == "model_call" for r in log) == meta["calls"], "wrong Doro request count")
    system, tools = _prompt(home, task)
    messages = [{"role": "system", "content": system}]
    for row in log:
        if row["type"] == "input":
            messages.append({"role": "user", "content": _text(row["message"])})
        elif row["type"] == "decision":
            text = _text(row["content"])
            calls = [
                {
                    "id": part["id"],
                    "type": "function",
                    "function": {"name": part["name"], "arguments": part["arguments"]},
                }
                for part in row["content"]
                if part["type"] == "tool-call"
            ]
            if calls:
                messages.append({"role": "assistant", "content": text or None, "tool_calls": calls})
            elif text:
                messages.append({"role": "assistant", "content": text})
        elif row["type"] == "feedback":
            messages.append({"role": "tool", "tool_call_id": row["call"], "content": _text(row["content"])})
    return clean({"messages": messages, "tools": tools})


def verify(sample, meta, calls):
    """Match each function call and result to the episode's ordered tool log."""
    messages, tools = sample["messages"], sample["tools"]
    require(
        len(messages) >= 3 and messages[0]["role"] == "system" and messages[0]["content"], "missing conversation prompt"
    )
    require(messages[1]["role"] == "user" and meta["instruction"] in messages[1]["content"], "wrong conversation task")
    require(isinstance(tools, list), "expected a list of tool definitions")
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
                and fn["name"] == row["tool"] in names
                and isinstance(fn["arguments"], str)
                and json.loads(fn["arguments"]) == row["arguments"],
                "conversation differs from tool log",
            )
            pending[key] = row["feedback"]
            cursor += 1
    require(cursor == len(calls) and not pending, "incomplete conversation")
    require(0 < turns <= meta["calls"], "wrong assistant turn count")


def training_sample(sample):
    """Keep all assistant targets and their preceding context for text-only SFT."""
    messages = sample["messages"]
    last = max(i for i, msg in enumerate(messages) if msg["role"] == "assistant")
    return {"messages": messages[: last + 1], "tools": sample["tools"]}
