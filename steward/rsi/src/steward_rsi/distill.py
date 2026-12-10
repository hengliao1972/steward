"""Export verified successful teacher trajectories to OpenAI-compatible SFT JSONL.

Reads scored round directories (``score/score.json`` plus per-episode ``trace.jsonl`` written by
:mod:`steward_rsi.openai_bridge`), keeps only officially successful episodes outside any excluded
holdout seeds, preserves multi-turn ``reasoning_content`` (thinking text) and ``tool_calls``, and
deduplicates by content digest. No model weights or private datasets are bundled.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .openai_bridge import replay_trace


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
               require_official_comparable: bool = False) -> dict:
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
            digest = hashlib.sha256(
                json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            if digest in seen_hashes:
                skipped["duplicate"] += 1
                continue
            seen_hashes.add(digest)
            sample: dict = {
                "messages": messages,
                "meta": {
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
                },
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
