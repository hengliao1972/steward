"""Data-only, opt-in arguments for Universal Lite's existing ego_run_python tool."""

from __future__ import annotations

import json
import re

# Never let a declaration alias a built-in argument or a control/transport field.
_RESERVED = frozenset("""
source reuse camera previous sam constructor prototype action owner signal route method
headers path revision receipt program_id command token session authorization
""".split())


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate research tool field")
    return result


def validate_tools(text: str) -> dict:
    """Return normalized declarations safe to serialize into STEWARD_RESEARCH_TOOLS_JSON.

    {} disables all extensions. The built-in description, required arguments,
    execution, observations and motion gates are outside this format.
    """
    if type(text) is not str or len(text.encode("utf-8")) > 8192:
        raise ValueError("Research declarations require at most 8192 UTF-8 bytes")
    try:
        root = json.loads(text, object_pairs_hook=_object)
    except RecursionError as exc:
        raise ValueError("Research declaration is nested too deeply") from exc
    if root == {}:
        return {}
    if type(root) is not dict or set(root) != {"ego_run_python"}:
        raise ValueError("Only ego_run_python can be extended")
    tool = root["ego_run_python"]
    if type(tool) is not dict or set(tool) != {"parameters"}:
        raise ValueError("Declare only ego_run_python.parameters")
    params = tool["parameters"]
    if type(params) is not dict or not 1 <= len(params) <= 4:
        raise ValueError("Supply 1–4 optional parameters or {} to disable")
    for name, spec in params.items():
        if name in _RESERVED or not re.fullmatch("[a-z][a-z0-9_]{0,31}", name):
            raise ValueError("Invalid or reserved research argument")
        if type(spec) is not dict:
            raise ValueError("Expected a parameter declaration")
        desc = spec.get("description")
        if (
            type(desc) is not str
            or not desc.strip()
            or len(desc) > 192
            or re.search(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]", desc)
        ):
            raise ValueError("Use a single-line description, 1–192 characters")
        fields = {"description", "type"}
        kind = spec.get("type")
        if kind == "string":
            fields.add("maxLength")
            bound = spec.setdefault("maxLength", 128)
            if type(bound) is not int or not 1 <= bound <= 256:
                raise ValueError("string maxLength must be an integer in 1..256")
        elif kind == "number":
            fields.update({"minimum", "maximum"})
            lo, hi = spec.get("minimum"), spec.get("maximum")
            if type(lo) not in (int, float) or type(hi) not in (int, float) or not -1e6 <= lo <= hi <= 1e6:
                raise ValueError("number requires finite minimum and maximum in ±1e6")
        elif kind != "boolean":
            raise ValueError("Research argument must be string, boolean or number")
        if set(spec) != fields:
            raise ValueError(f"Unsupported fields for {kind}")
    return root
