"""Export verified successful teacher trajectories to OpenAI-compatible SFT JSONL.

Reads scored round directories (``score/score.json`` plus per-episode ``trace.jsonl`` written by
:mod:`steward_rsi.openai_bridge`), keeps only officially successful episodes outside any excluded
holdout seeds, preserves multi-turn ``reasoning_content`` (thinking text) and ``tool_calls``, and
deduplicates by content digest. No model weights or private datasets are bundled.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

from .openai_bridge import replay_trace

# One injected block, anchored at the end of the text. The opening and closing markers are paired
# by backreference, the header must sit on its own line, and the body may not contain another
# World-ICL marker, so a PLAYBOOK opener can never be closed by a LIBRARY closer (or vice versa).
_TRAILING_BLOCK_RE = re.compile(
    r"\[WORLD-ICL (OPERATING PLAYBOOK|WORKFLOW LIBRARY|CAPABILITY)(?: (?:wicl-)?v\d+)?\]\n"
    r"(?:(?!\[/?WORLD-ICL )[\s\S])*?"
    r"\n\[/WORLD-ICL \1\]\Z"
)
_CITE_ID = r"(?:G-\d{2,4}|[ESW]-[A-Z0-9]{1,8}-\d{2,4}|(?:wicl|mem)-[0-9a-f]{12})"
_CITATION_TAG_RE = re.compile(r"[ \t]*\[\s*" + _CITE_ID + r"(?:\s*[,;/]\s*" + _CITE_ID + r")*\s*\]")
_OVERLAY_DECLARED_ID_RE = re.compile(r"(?:^\s*-\s*\[|^\s*###\s*\[)(" + _CITE_ID + r")\]", re.M)


def _strip_overlay_suffix(text: str) -> tuple[str, bool, set[str]]:
    """Remove the exact ``"\\n\\n" + overlay`` suffix :func:`apply_system_overlay` appended.

    The overlay is one or more blocks joined by ``"\\n\\n"``. Blocks are peeled from the end only
    while each is preceded by exactly ``"\\n\\n"`` (or is the whole text); the base prompt before
    the suffix is returned byte-identical (no ``strip()``), so stripped R1+ samples match R0.
    Also returns the entry/card IDs declared inside the stripped overlay blocks.
    """
    rest = text
    removed = False
    declared_ids: set[str] = set()
    while True:
        m = _TRAILING_BLOCK_RE.search(rest)
        if m is None:
            break
        block = m.group(0)
        head = rest[:m.start()]
        if head.endswith("\n\n"):
            declared_ids.update(_OVERLAY_DECLARED_ID_RE.findall(block))
            rest, removed = head[:-2], True
            continue
        if head == "":
            declared_ids.update(_OVERLAY_DECLARED_ID_RE.findall(block))
            rest, removed = "", True
        break
    return rest, removed, declared_ids


def strip_citation_tags(text: str, allowed_ids: Iterable[str] | None = None) -> str:
    """Remove World-ICL citation tags (``[G-01]``, ``[E-BIM-02]``, ``[S-PIC-01]``, ``[mem-<12hex>]``).

    When ``allowed_ids`` is given, only bracketed tags composed exclusively of those injected IDs
    are stripped, leaving ordinary bracketed text (such as ``[E-STOP-01]``) untouched.
    """
    if not isinstance(text, str) or not text:
        return text
    if allowed_ids is None:
        return _CITATION_TAG_RE.sub("", text)
    ids = sorted({str(x) for x in allowed_ids if x}, key=len, reverse=True)
    if not ids:
        return text
    id_pat = "(?:" + "|".join(re.escape(cid) for cid in ids) + ")"
    tag_re = re.compile(r"[ \t]*\[\s*" + id_pat + r"(?:\s*[,;/]\s*" + id_pat + r")*\s*\]")
    return tag_re.sub("", text)


def strip_world_icl_messages(
    messages: list[dict],
    *,
    allowed_ids: Iterable[str] | None = None,
) -> tuple[list[dict], bool]:
    """Return ``(messages, stripped)`` with the injected World-ICL overlay removed.

    - ``messages[0]`` (system): the exact appended overlay suffix is removed; a system message that
      held only the overlay (the proxy inserted it) is dropped; list content loses only the
      appended overlay text block. Text that does not end in an injected overlay is untouched.
    - assistant turns: citation tags of the known injected playbook entries / library cards are
      removed from ``content`` and ``reasoning_content`` so the standalone student never learns to
      cite them, without touching unrelated bracketed labels.
    ``stripped`` is true only when an overlay block was actually removed.
    """
    if not messages:
        return [], False
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    stripped = False
    declared_ids: set[str] = set()
    first = out[0]
    if isinstance(first, dict) and first.get("role") == "system":
        content = first.get("content")
        if isinstance(content, str):
            cleaned, removed, found_ids = _strip_overlay_suffix(content)
            if removed:
                stripped = True
                declared_ids.update(found_ids)
                if cleaned == "":
                    out = out[1:]
                else:
                    out[0] = {**first, "content": cleaned}
        elif isinstance(content, list) and content:
            last = content[-1]
            if isinstance(last, dict) and isinstance(last.get("text"), str):
                cleaned, removed, found_ids = _strip_overlay_suffix(last["text"])
                if removed and cleaned == "":
                    stripped = True
                    declared_ids.update(found_ids)
                    blocks = list(content[:-1])
                    if blocks:
                        out[0] = {**first, "content": blocks}
                    else:
                        out = out[1:]
    explicit_ids = {str(x) for x in allowed_ids if x} if allowed_ids is not None else set()
    effective_ids = explicit_ids if explicit_ids else declared_ids
    if effective_ids:
        for idx, msg in enumerate(out):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            new_msg = msg
            for field in ("content", "reasoning_content"):
                val = msg.get(field)
                if isinstance(val, str):
                    cleaned = strip_citation_tags(val, allowed_ids=effective_ids)
                    if cleaned != val:
                        new_msg = {**new_msg, field: cleaned}
            out[idx] = new_msg
    return out, stripped


def strip_world_icl_from_messages(
    messages: list[dict],
    *,
    allowed_ids: Iterable[str] | None = None,
) -> list[dict]:
    """Strip the injected World-ICL overlay (and citation tags) for standalone SFT distillation."""
    return strip_world_icl_messages(messages, allowed_ids=allowed_ids)[0]


def _read_trace(trace_path: Path) -> list[dict]:
    """Replay an incremental ``trace.jsonl`` and return its successful calls, in order.

    Each returned row carries the full ``request_messages`` and ``tools`` of that call. A trace
    that cannot be replayed (reordered rows) yields no rows; a cut-off final row is dropped.
    """
    if not trace_path.is_file():
        return []
    raw = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            break  # a row cut off when the episode was stopped; keep the rows before it
        if isinstance(obj, dict):
            raw.append(obj)
    try:
        rows = replay_trace(raw)
    except ValueError:
        return []
    return [r for r in rows if int(r.get("status", 200)) < 400 and r.get("assistant_message")]


def _episode_conversation(trace_rows: list[dict]) -> tuple[list[dict], list[dict] | None]:
    """Reconstruct the full multi-turn OpenAI conversation from the final successful turn."""
    if not trace_rows:
        return [], None
    last = trace_rows[-1]
    messages = list(last.get("request_messages") or [])
    assistant = dict(last.get("assistant_message") or {})
    if assistant:
        messages.append(assistant)
    tools = last.get("tools")
    return messages, tools if isinstance(tools, list) else None


def export_sft(round_dirs: list[Path], out_jsonl: Path, *,
               exclude_seeds: set[int] | None = None,
               require_official_comparable: bool = False,
               strip_world_icl: bool = False) -> dict:
    """Export verified passing episodes from ``round_dirs`` to ``out_jsonl`` and a companion manifest."""
    excluded = set(exclude_seeds or ())
    seen_hashes: set[str] = set()
    samples: list[dict] = []
    skipped = {"failed": 0, "holdout": 0, "no_trace": 0, "non_official": 0, "duplicate": 0}

    for rdir in round_dirs:
        score_path = rdir / "score" / "score.json" if (rdir / "score" / "score.json").is_file() else rdir / "score.json"
        if not score_path.is_file():
            raise FileNotFoundError(f"score.json not found under {rdir} (run `steward_rsi score` first)")
        base_dir = score_path.parent.parent if score_path.parent.name == "score" else score_path.parent
        data = json.loads(score_path.read_text(encoding="utf-8"))
        for ep in data.get("episodes", []):
            ok = bool(ep.get("success")) if "success" in ep else bool(ep.get("complete"))
            if not ep.get("valid") or not ok:
                skipped["failed"] += 1
                continue
            seed = int(ep.get("seed", 0))
            if seed in excluded:
                skipped["holdout"] += 1
                continue
            comparable = ep.get("officialComparable", str(ep.get("renderer") or "native") == "native")
            if require_official_comparable and not comparable:
                skipped["non_official"] += 1
                continue
            run_name = str(ep.get("run", ""))
            ep_dir = base_dir / run_name
            trace_rows = _read_trace(ep_dir / "trace.jsonl")
            messages, tools = _episode_conversation(trace_rows)
            if not messages:
                skipped["no_trace"] += 1
                continue
            world_icl_ver = next((r.get("world_icl_version") for r in trace_rows if r.get("world_icl_version") is not None), None)
            trace_icl_ids: set[str] = set()
            for r in trace_rows:
                raw_ids = r.get("world_icl_ids")
                if isinstance(raw_ids, list):
                    trace_icl_ids.update(str(x) for x in raw_ids if isinstance(x, str) and x)
            if not trace_icl_ids and (ep_dir / "episode.json").is_file():
                try:
                    ep_meta = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
                    if isinstance(ep_meta, dict) and isinstance(ep_meta.get("worldIclIds"), list):
                        trace_icl_ids.update(str(x) for x in ep_meta["worldIclIds"] if isinstance(x, str) and x)
                except (OSError, ValueError):
                    pass
            stripped = False
            if strip_world_icl:
                messages, stripped = strip_world_icl_messages(messages, allowed_ids=trace_icl_ids or None)
                if not messages:
                    skipped["no_trace"] += 1
                    continue
            digest = hashlib.sha256(
                json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            if digest in seen_hashes:
                skipped["duplicate"] += 1
                continue
            seen_hashes.add(digest)
            meta: dict = {
                "round": base_dir.name,
                "run": run_name,
                "benchmark": ep.get("benchmark", "toy_assembly"),
                "task": ep.get("task", ep.get("kit", "default")),
                "seed": seed,
                "renderer": ep.get("renderer", "native"),
                "steps": ep.get("steps"),
                "model": trace_rows[-1].get("model"),
                "turns": len(trace_rows),
                "sha256": digest,
            }
            if world_icl_ver is not None:
                meta["worldIclVersion"] = int(world_icl_ver)
            if strip_world_icl:
                meta["worldIclStripped"] = stripped
            sample: dict = {
                "messages": messages,
                "meta": meta,
            }
            if tools:
                sample["tools"] = tools
            samples.append(sample)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "output": str(out_jsonl),
        "exported": len(samples),
        "skipped": skipped,
        "rounds": [str(r) for r in round_dirs],
    }
    manifest_path = out_jsonl.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest
