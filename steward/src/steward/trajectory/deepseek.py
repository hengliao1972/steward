"""DeepSeek Messages content and indexed, per-reply training inputs for RSI trajectories."""

import json
from pathlib import Path

from .annotation import require

FORMAT = "deepseek-messages-v1"


def native_tools(tools):
    """Match the tool definition fields sent by the Messages adapter."""
    return [{"name": t["name"], **({"description": t["description"]} if "description" in t else {}),
             "input_schema": t["parameters"], **({"defer_loading": True} if t.get("deferLoading") else {})}
            for t in tools]


def _uses(message):
    return [b for b in message["content"] if b["type"] == "tool_use"]


def _reason(meta, calls, available):
    if meta["split"] != "train":
        return "evaluation"
    if not meta["success"]:
        return "failed_episode"
    if not meta.get("training_eligible", True):
        return "ineligible"
    if len(calls) > 1:
        return "multiple_calls"
    if any(c["status"] != "completed" for c in calls):
        return "tool_error"
    if any(c["tool"] not in available for c in calls):
        return "unavailable_tool"
    return None


def _reply(parts):
    """Reassemble ordered visible blocks. Preserve JSON spelling separately from the parsed input."""
    blocks, raw = [], {}
    for part in parts:
        if part["type"] == "text":
            blocks.append({"type": "text", "text": part["text"]})
        elif part["type"] == "tool-call":
            key = part["id"]
            raw[key] = part["arguments"]
            value = json.loads(raw[key])
            require(isinstance(value, dict), "DeepSeek tool input must be an object")
            blocks.append({"type": "tool_use", "id": key, "name": part["name"], "input": value})
    return {"role": "assistant", "content": blocks}, raw


def render(sample, meta, replies, attempts, calls):
    """Join visible session replies to the exact request, keeping existing message indices stable."""
    initial = native_tools([t["function"] for t in sample["tools"]])
    definitions = {t["name"]: t for t in initial}
    by_call = {c["call"]: c for c in calls}
    by_target = {a["target_message"]: a for a in attempts if "target_message" in a}
    messages, targets = [], []
    for i, msg in enumerate(sample["messages"]):
        if msg["role"] == "assistant":
            attempt = by_target.pop(i, None)
            require(attempt is not None, "missing DeepSeek request for visible reply")
            step = attempt["decision_step"]
            require(step in replies, "missing DeepSeek session reply")
            active, parts = replies[step]
            reply, raw = _reply(parts)
            uses = _uses(reply)
            require([(b["id"], b["name"], raw[b["id"]]) for b in uses] ==
                    [(t["id"], t["function"]["name"], t["function"]["arguments"])
                     for t in msg.get("tool_calls", [])], "DeepSeek calls differ from memory")
            require("\n".join(b["text"] for b in reply["content"] if b["type"] == "text") ==
                    (msg["content"] or ""), "DeepSeek text differs from memory")
            names = [t["name"] for t in active]
            overrides = [t for t in native_tools(active) if definitions.get(t["name"]) != t]
            reason = _reason(meta, [by_call[b["id"]] for b in uses], names)
            target = dict(request=attempt["request"], step=step, target_message=i, available_tools=names,
                          images=None, arguments_json=raw, loss=int(reason is None))
            if overrides:
                target["tool_overrides"] = overrides
            if reason:
                target["skip_reason"] = reason
            targets.append(target)
            messages.append(reply)
        elif msg["role"] == "tool":
            key = msg["tool_call_id"]
            result = {"type": "tool_result", "tool_use_id": key, "is_error": by_call[key]["status"] == "error",
                      "content": [{"type": "text", "text": msg["content"]}]}
            messages.append({"role": "user", "content": [result]})
        else:
            messages.append(msg)
    require(not by_target and targets, "unmatched DeepSeek targets")
    return {"format": FORMAT, "model": meta["model"], "episode_id": meta["episode_id"],
            "split": meta["split"], "success": meta["success"], "tools": initial,
            "messages": messages, "targets": targets}


def result_block(msg):
    """Identify a tool result without confusing it with the operator's user message."""
    content = msg["content"]
    if msg["role"] == "user" and isinstance(content, list) and content and content[0]["type"] == "tool_result":
        require(len(content) == 1, "expected one tool result per recorded message")
        return content[0]
    return None


def with_observations(doc, frames, attempts):
    """Store episode-relative image paths once per exposure and select exact versions per reply."""
    first = {}
    for a in attempts:
        for inputs in [*a.get("prior_serializations", []), a["inputs"]]:
            for item in inputs:
                first.setdefault(item["observation_id"], a["request"])
    messages = [{k: v for k, v in m.items() if k != "images"} for m in doc["messages"]]
    positions = {b["tool_use_id"]: i for i, msg in enumerate(messages) if (b := result_block(msg))}
    images = {}
    for f in frames:
        key, obs = f["tool_call_id"], f["observation_id"]
        require(key in positions and obs not in images, "unmatched camera result")
        i = positions[key]
        group = messages[i].setdefault("images", [])
        images[obs] = (i, len(group))
        group.append(dict(type="image", observation_id=obs, camera=f["camera"],
                          path="observations/" + f["image"]["path"], first_request=first.get(obs),
                          depth="observations/" + f["depth"]["path"],
                          mask="observations/" + f["segmentation"]["path"]))
    targets = []
    records = [a for a in attempts if "target_message" in a]
    require(len(records) == len(doc["targets"]), "missing DeepSeek image request")
    for a, t in zip(records, doc["targets"]):
        require((a["request"], a["decision_step"], a["target_message"]) ==
                (t["request"], t["step"], t["target_message"]), "wrong DeepSeek image request")
        require(a["stage"] == "serialized", "missing DeepSeek serialization trace")
        selected = []
        for item in a["inputs"]:
            i, slot = images.get(item["observation_id"], (None, None))
            require(i is not None and i < t["target_message"], "request refers to an unavailable camera result")
            selected.append(dict(tool_message=i, path="observations/" + item["path"], **({"slot": slot} if slot else {})))
        targets.append(t | {"images": selected})
    return doc | {"messages": messages, "targets": targets}


def active_tools(doc, target):
    """Restore the function schemas active for a particular decision, including budget-only Exit."""
    definitions = {t["name"]: t for t in [*doc["tools"], *target.get("tool_overrides", [])]}
    names = target["available_tools"]
    require(names and len(set(names)) == len(names) and set(names) <= definitions.keys(), "invalid active tools")
    return [definitions[name] for name in names]


def function_messages(doc):
    """Project native replies for consumers of the original function-call format."""
    targets = {t["target_message"]: t for t in doc["targets"]}
    result = []
    for i, m in enumerate(doc["messages"]):
        if m["role"] == "assistant":
            raw = targets[i]["arguments_json"]
            text = "\n".join(b["text"] for b in m["content"] if b["type"] == "text")
            calls = []
            for b in _uses(m):
                key = b["id"]
                require(key in raw and json.loads(raw[key]) == b["input"], "DeepSeek arguments differ from input")
                calls.append({"id": key, "type": "function", "function": {"name": b["name"], "arguments": raw[key]}})
            m = {"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {})}
        elif b := result_block(m):
            m = {"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"][0]["text"],
                 **({"images": m["images"]} if "images" in m else {})}
        result.append(m)
    return result


def verify(doc, meta, calls):
    """Check target positions, per-step training masks and the link to the execution log."""
    require(doc["format"] == FORMAT and all(doc[k] == meta[k] for k in ("episode_id", "model", "success", "split")),
            "DeepSeek episode metadata mismatch")
    indices = [i for i, m in enumerate(doc["messages"]) if m["role"] == "assistant"]
    require(indices == [t["target_message"] for t in doc["targets"]], "invalid DeepSeek target positions")
    by_call = {c["call"]: c for c in calls}
    last = 0
    for t in doc["targets"]:
        require(last < t["request"] <= meta["calls"], "invalid DeepSeek request number")
        last = t["request"]
        reply = doc["messages"][t["target_message"]]
        require(isinstance(reply["content"], list) and all(b["type"] in ("tool_use", "text") for b in reply["content"]),
                "unexpected DeepSeek assistant block")
        ids = [b["id"] for b in _uses(reply)]
        require(set(ids) == t["arguments_json"].keys() and set(ids) <= by_call.keys(), "unexpected DeepSeek tool call")
        rows = [by_call[k] for k in ids]
        require(all(c["step"] == t["step"] for c in rows), "wrong DeepSeek step")
        active_tools(doc, t)
        reason = _reason(meta, rows, t["available_tools"])
        require(t["loss"] == int(reason is None) and t.get("skip_reason") == reason, "incorrect supervision mask")
    for m in doc["messages"]:
        if b := result_block(m):
            require(b["is_error"] == (by_call[b["tool_use_id"]]["status"] == "error"), "wrong tool error flag")


def samples(doc, *, multimodal=True, directory=""):
    """Yield per-reply rows from a conversation path or a dialogue joined to request records."""
    if isinstance(doc, (str, Path)):
        from . import dataset

        path = Path(doc)
        require(path.name == "conversation.json", "expected the path to an episode's conversation.json")
        folder = path.parent
        doc = dataset.load_conversation(folder, dataset.read(folder / "metadata.json"),
                                        dataset.rows(folder / "tool_calls.jsonl"))
    require(doc.get("format") == FORMAT, "pass the DeepSeek conversation.json path for per-request SFT")
    history = [{k: v for k, v in m.items() if k != "images"} for m in doc["messages"]]
    for t in doc["targets"]:
        if not t["loss"] or (multimodal and t["images"] is None):
            continue
        target = t["target_message"]
        prefix = history[:target + 1]
        observations = []
        for item in t["images"] if multimodal else []:
            i = item["tool_message"]
            image = doc["messages"][i]["images"][item.get("slot", 0)]
            block = result_block(prefix[i])
            path = directory + item["path"]
            content = [*block["content"], {"type": "image", "path": path}]
            prefix[i] = {"role": "user", "content": [block | {"content": content}]}
            observations.append(dict(observation_id=image["observation_id"], tool_message=i,
                                     tool_call_id=block["tool_use_id"], camera=image["camera"], image=path,
                                     jpeg=directory + image["path"], depth=directory + image["depth"],
                                     mask=directory + image["mask"]))
        yield dict(episode_id=doc["episode_id"], request=t["request"], step=t["step"], target_message=target,
                   messages=prefix, tools=active_tools(doc, t), observations=observations)


def record_tool_changes(doc, attempts):
    """Keep only per-request differences from the initial menu in the existing request log."""
    initial = [tool["name"] for tool in doc["tools"]]
    by_message = {t["target_message"]: t for t in doc["targets"]}
    for attempt in attempts:
        target = by_message.get(attempt.get("target_message"))
        if target is None:
            continue
        if target["available_tools"] != initial:
            attempt["available_tools"] = target["available_tools"]
        if target.get("tool_overrides"):
            attempt["tool_overrides"] = target["tool_overrides"]


def training_document(doc):
    """Keep model content only, referencing each transmitted picture at its original tool result."""
    paths = {}
    for target in doc["targets"]:
        for image in target["images"] or []:
            paths.setdefault(image["tool_message"], {}).setdefault(image.get("slot", 0), image["path"])
    messages = []
    for i, message in enumerate(doc["messages"]):
        if "images" in message:
            block = result_block(message)
            content = list(block["content"])
            for _, path in sorted(paths.get(i, {}).items()):
                content.append({"type": "image", "path": path})
            message = {"role": "user", "content": [block | {"content": content}]}
        messages.append(message)
    return {"messages": messages, "tools": doc["tools"]}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _call_prefix(block):
    return _json({k: block[k] for k in ("type", "id", "name")})[:-1] + ', "input": '


def dump_training(doc):
    """Embed each original JSON fragment directly as tool_use.input, without serializing it twice."""
    training = training_document(doc)
    arguments = {k: v for t in doc["targets"] for k, v in t["arguments_json"].items()}
    lines = []
    for msg in training["messages"]:
        if msg["role"] != "assistant":
            lines.append(_json(msg))
            continue
        blocks = []
        for block in msg["content"]:
            if block["type"] == "tool_use":
                raw = arguments[block["id"]]
                require(json.loads(raw) == block["input"], "DeepSeek tool input differs from its source")
                blocks.append(_call_prefix(block) + raw + "}")
            else:
                blocks.append(_json(block))
        lines.append('{"role": "assistant", "content": [' + ", ".join(blocks) + "]}")
    tools = ",\n    ".join(map(_json, training["tools"]))
    return '{\n  "messages": [\n    ' + ",\n    ".join(lines) + '\n  ],\n  "tools": [\n    ' + tools + '\n  ]\n}\n'


def restore(text, training, meta, calls, frames, attempts):
    """Rebuild viewer and loss annotations in memory without publishing them in the dialogue."""
    messages, tools = training["messages"], training["tools"]
    initial = [tool["name"] for tool in tools]
    indices = [i for i, msg in enumerate(messages) if msg["role"] == "assistant"]
    by_call = {c["call"]: c for c in calls}
    by_index = {a["target_message"]: a for a in attempts if "target_message" in a}
    require(not attempts or indices == list(by_index), "invalid DeepSeek target positions")
    decoder = json.JSONDecoder()
    cursor = 0
    targets = []
    for number, i in enumerate(indices, 1):
        row = by_index.get(i, {})
        names = row.get("available_tools", initial)
        raw, executed = {}, []
        for block in _uses(messages[i]):
            key = block["id"]
            require(key in by_call, "unknown DeepSeek call")
            executed.append(by_call[key])
            prefix = _call_prefix(block)
            start = text.find(prefix, cursor)
            if start < 0:
                # A third-party formatter can change JSON whitespace without changing the object.
                raw[key] = _json(block["input"])
            else:
                start += len(prefix)
                pos = start
                while text[pos].isspace():
                    pos += 1
                _, cursor = decoder.raw_decode(text, pos)
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                raw[key] = text[start:cursor]
        reason = _reason(meta, executed, names)
        step = row.get("decision_step", executed[0]["step"] if executed else number)
        target = dict(request=row.get("request", number), step=step, target_message=i,
                      available_tools=names, images=None, arguments_json=raw, loss=int(reason is None))
        if "tool_overrides" in row:
            target["tool_overrides"] = row["tool_overrides"]
        if reason:
            target["skip_reason"] = reason
        targets.append(target)
    history = []
    for msg in messages:
        result = result_block(msg)
        if result:
            msg = {"role": "user", "content": [result | {"content": result["content"][:1]}]}
        history.append(msg)
    doc = dict(format=FORMAT, model=meta["model"], episode_id=meta["episode_id"], split=meta["split"],
               success=meta["success"], tools=tools, messages=history, targets=targets)
    if attempts:
        doc = with_observations(doc, frames, attempts)
    require(training == training_document(doc), "DeepSeek image references differ from observations")
    return doc
