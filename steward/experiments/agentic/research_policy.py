"""Full replacement payloads are data on the controller and worker. Never import a proposal."""

import ast
import difflib
import json
import os
from pathlib import Path
import tomllib

from research_workspace import TOOL_CONFIG, readable_files, validate_patch, patch_sha256


def source():
    return Path(os.getenv("STEWARD_SOURCE") or Path(__file__).resolve().parents[2]).resolve()


def original(name):
    path = source() / name
    return path.read_text(encoding="utf8") if path.exists() else ""


def manifest():
    return patch_sha256({name: original(name) for name in readable_files(source())})


def encode(changes):
    validate_patch(source(), changes)
    if TOOL_CONFIG in changes:
        from research_tool_schema import validate_tools

        validate_tools(changes[TOOL_CONFIG])
    return json.dumps(
        dict(source=manifest(), changes=changes), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def decode(payload):
    data = json.loads(payload)
    if not isinstance(data, dict) or "changes" not in data or encode(data["changes"]) != payload:
        raise ValueError("Research source tree or payload does not match")
    return data["changes"]


def compact(value):
    """No full robot file blobs in actor prompts or nested history."""
    if isinstance(value, list | tuple):
        return [compact(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for k, v in value.items():
        if k == "robot" and "core" in value and isinstance(v, str):
            c = json.loads(v)["changes"]
            out[k] = dict(paths=sorted(c), sha256=patch_sha256(c))
        else:
            out[k] = compact(v)
    return out


def diff(before, after):
    left, right = (json.loads(p["robot"])["changes"] for p in (before, after))
    lines = []
    for name in sorted(left.keys() | right.keys()):
        old = left[name] if name in left else original(name)
        new = right[name] if name in right else original(name)
        lines.extend(
            difflib.unified_diff(
                old.splitlines(), new.splitlines(), "before/" + name, "after/" + name, n=4, lineterm=""
            )
        )
    return "\n".join(lines)


def semantic(changes):
    def parse(name, text):
        if name.endswith(".py"):
            return ast.dump(ast.parse(text))
        if name.endswith(".toml"):
            return tomllib.loads(text)
        return json.loads(text or "{}")

    return {k: parse(k, v) for k, v in changes.items() if parse(k, v) != parse(k, original(k))}


def validate_delta(parent, frozen, candidate):
    from actors96 import _validate_native_change, validate_lite, _CORE_FILES

    validate_lite(candidate)
    changes = decode(candidate["robot"])
    if candidate in (parent, frozen):
        return
    if candidate["robot"] == parent["robot"]:
        plain = lambda p: {k: p[k] for k in _CORE_FILES}
        _validate_native_change(plain(candidate), plain(parent), plain(frozen))
        if all(candidate[k] != parent[k] for k in ("helpers", "guards")) and any(
            candidate[k] for k in ("helpers", "guards")
        ):
            raise ValueError("Change only one library")
    else:
        if any(candidate[k] != parent[k] for k in _CORE_FILES):
            raise ValueError("Isolate a robot source change from a policy or core rewrite")
        if semantic(changes) == semantic(decode(parent["robot"])):
            raise ValueError("Formatting-only change")
    for p in (parent, frozen):
        if len(diff(p, candidate)) > 48000:
            raise ValueError("Narrow the research question. The Verifier must see the complete diff.")
