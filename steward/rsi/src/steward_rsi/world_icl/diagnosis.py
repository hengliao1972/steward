"""Contrastive Tier-D trace and receipt diagnosis for World-ICL rehearsal and reflection.

Reads only deployable artifacts (``score.json``, ``eval.json``, ``receipts/*.jsonl``, and
``trace.jsonl`` via :func:`steward_rsi.openai_bridge.replay_trace`), strictly skips holdout
seeds, classifies recurring physical/sandbox failure modes, extracts cited playbook IDs, and
computes three-way triage (``vote_only`` / ``full`` / ``trap_only``).
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..config import ConfigError
from ..review import receipt_digest
from .schema import episode_scopes, extract_citations

_WORLD_ICL_OVERLAY_RE = re.compile(
    r"\[WORLD-ICL [^\]]+\][\s\S]*?\[/WORLD-ICL [^\]]+\]|"
    r"<<<WORLD_ICL_[^\n>]*>>>[\s\S]*?<<<(?:END_)?WORLD_ICL[^\n>]*>>>|"
    r"<<<WORLD_ICL_[\s\S]*?>>>",
    re.I,
)
_PTC_CODE_TOOLS = frozenset({"run_code"})
_PTC_ERR_RE = re.compile(
    r"\b(?:Uncaught\s+)?(?:SyntaxError|ReferenceError|TypeError|RangeError|EvalError|URIError|BindingCallError)\s*:|"
    r"\bhas already been declared\b|"
    r"\bReturn statement is not allowed\b|\bIllegal return statement\b|"
    r"\bCannot find module\b|\bERR_MODULE_NOT_FOUND\b|\bModuleNotFoundError\b|\bNo module named\b|"
    r"\bCommand failed\b|"
    r"\b(?:python3?|pip3?|ffmpeg|ImageMagick|convert)\s*:\s*(?:not found|command not found|Permission denied)\b|"
    r"\b(?:spawn(?:Sync)?|exec(?:Sync|FileSync)?)\s+(?:python3?|ffmpeg|sh|/bin/sh)\b[^\n]{0,80}\b(?:ENOENT|EACCES|EPERM|failed)\b|"
    r"\bENOENT\b[^\n]{0,80}\b(?:python3?|ffmpeg|ImageMagick)\b",
    re.I,
)
_TIMEOUT_RE = re.compile(
    r"\btimed\s+out\b|\btimeout\b(?![\"']?\s*[:=]\s*(?:\d|[\"']\d))|"
    r"\bTimeoutError\b|\bAbortError\b|\bETIMEDOUT\b|"
    r"\b(?:after|exceeded|aborted|timed\s+out)\b[^\n]{0,40}\b(?:15000|15,000|60000)\s*ms\b|"
    r"\b(?:15000|15,000|60000)\s*ms\s+(?:timeout|deadline|limit)\b|"
    r"\bHTTP\s*50[234]\b|"
    r"\bSegmenterError\b|\bno reachable URL\b|"
    r"/ego/(?:observe|candidates|query)\b[^\n]{0,80}"
    r"(?:\bfail(?:ed|ure)?\b(?![\"']?\s*[:=]\s*false\b)|"
    r"\babort(?:ed)?\b(?![\"']?\s*[:=]\s*false\b)|"
    r"\berror\b(?![\"']?\s*[:=]\s*(?:null|none|false|\"\"|''|0\b))|"
    r"\btimed\s+out\b|\btimeout\b(?![\"']?\s*[:=]\s*(?:\d|[\"']\d)))",
    re.I,
)
_GRASP_MISS_RE = re.compile(
    r"not holding|gripper empty|empty.?grasp|grasp.?miss|lost.?hold|lost\s+payload|dropped_arm|"
    r"slipped|failed to grasp|lifted_dz_m\s*=\s*0(?:\.0+)?|donor_retained\s*=\s*False",
    re.I,
)
_TRANSPORT_TIMEOUT_RE = re.compile(
    r"\btransport_timeout\b|TimeoutError:\s*timed out|socket\.timeout|"
    r"Connection(?:Reset|Refused|Aborted)?Error|RemoteDisconnected|URLError",
    re.I,
)
_ARTIC_RE = re.compile(
    r"\b(open|close|press|turn_on|turn_off|drawer|cabinet|door|faucet|button|lever)\b|handle did not slide",
    re.I,
)
_CONTROL_ACTUATION_RE = re.compile(
    r"\b(?:button|switch|toggle|keypad|bell|led|stove|burner|microwave|knob)\b",
    re.I,
)
_STALL_RE = re.compile(
    r"stalled|stillRunning|still_running|budget_exceeded|per-skill budget|aborted by[^\n]{0,40}budget|"
    r"wall_limit|horizon_reached|\btimeout\b|did not reach",
    re.I,
)
_ROLLOUT_RE = re.compile(r"\brolled_out(?:_after_place|_to)?\b", re.I)
_WRONG_REFERENT_RE = re.compile(
    r"\b(?:wrong_referent|referent_mismatch|ambiguous_referent|referent_tie|peer_tie|"
    r"wrong_target|wrong\s+referent|incorrect\s+referent)\b",
    re.I,
)
_EDGE_MASK_RE = re.compile(
    r"\b(?:edge_mask_only|edge_sliver|sliver_mask|rim_sliver|edge\s+mask|narrow_grasp_track)\b",
    re.I,
)
_RELEASE_OUTSIDE_RE = re.compile(
    r"\b(?:release_outside_support|outside_support|not_supported_by|support_miss|"
    r"rim_overhang|missed_support|not\s+supported\s+by\s+destination)\b",
    re.I,
)
_ENCLOSURE_CLOSED_RE = re.compile(
    r"\b(?:enclosure_closed|door_closed|drawer_closed|panel_closed|closed_enclosure|"
    r"open\s+enclosure\s+first|front\s+never\s+moved)\b",
    re.I,
)


@dataclasses.dataclass
class EpisodeDiagnosis:
    run: str
    benchmark: str
    task: str
    seed: int
    renderer: str
    valid: bool
    success: bool
    steps: int
    horizon_steps: int | None
    stage: str
    failure_mode: str
    turns: int
    cited_ids: list[str]
    repeated_failures: int
    ptc_errors: int
    timeout_errors: int
    skill_outcomes: dict[str, int]
    recent_failures: list[dict[str, Any]]
    scopes: list[str]
    official_comparable: bool = True
    lang: str = ""

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.benchmark, self.task, self.seed, self.renderer)

    @property
    def instruction_text(self) -> str:
        if self.lang and self.lang not in self.task:
            return f"{self.lang} {self.task}".strip()
        return self.lang or self.task

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class GroupTriage:
    group: str
    triage: str  # "vote_only" | "full" | "trap_only"
    passed: int
    failed: int
    scopes: list[str]
    dominant_failure_modes: list[tuple[str, int]]
    contrast_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "triage": self.triage,
            "passed": self.passed,
            "failed": self.failed,
            "scopes": list(self.scopes),
            "dominantFailureModes": [[m, c] for m, c in self.dominant_failure_modes],
            "contrastNotes": list(self.contrast_notes),
        }


@dataclasses.dataclass
class RoundDiagnosis:
    round_dir: str
    total_episodes: int
    excluded_holdout: int
    valid_dev: int
    passed_dev: int
    failed_dev: int
    episodes: list[EpisodeDiagnosis]
    groups: list[GroupTriage]
    failure_counts: dict[str, int]

    @property
    def failing_episodes(self) -> list[EpisodeDiagnosis]:
        return [e for e in self.episodes if e.valid and not e.success]

    @property
    def passing_episodes(self) -> list[EpisodeDiagnosis]:
        return [e for e in self.episodes if e.valid and e.success]

    def to_dict(self) -> dict[str, Any]:
        return {
            "roundDir": self.round_dir,
            "totalEpisodes": self.total_episodes,
            "excludedHoldout": self.excluded_holdout,
            "validDev": self.valid_dev,
            "passedDev": self.passed_dev,
            "failedDev": self.failed_dev,
            "failureCounts": dict(self.failure_counts),
            "groups": [g.to_dict() for g in self.groups],
            "episodes": [e.to_dict() for e in self.episodes],
        }


def _read_trace_rows(trace_path: Path) -> list[dict[str, Any]]:
    from ..openai_bridge import replay_trace

    if not trace_path.is_file():
        return []
    raw: list[dict[str, Any]] = []
    for line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            break
        if isinstance(obj, dict):
            raw.append(obj)
    try:
        return replay_trace(raw)
    except ValueError:
        return raw


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "content" in item:
                    nested = _flatten_content(item.get("content"))
                    if nested:
                        parts.append(nested)
        return "\n".join(parts)
    return ""


def _record_tool_calls(msg: Any, tool_name_by_id: dict[str, str]) -> None:
    if not isinstance(msg, dict):
        return
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or tc.get("callId") or "").strip()
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        fn_name = str(fn.get("name") or tc.get("tool") or "").strip()
        if tc_id and fn_name:
            tool_name_by_id[tc_id] = fn_name
    content = msg.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("tool_use", "tool_call"):
                tc_id = str(item.get("id") or item.get("callId") or "").strip()
                fn_name = str(item.get("name") or item.get("tool") or "").strip()
                if tc_id and fn_name:
                    tool_name_by_id[tc_id] = fn_name


def _iter_tool_results(msg: dict[str, Any], tool_name_by_id: dict[str, str]) -> list[tuple[str, str, str]]:
    """Extract ``(call_id, tool_name, text)`` strictly from tool-execution outputs.

    Plain ``system``, ``developer``, ``user``, and ``assistant`` messages are never returned, so
    injected World-ICL prompts, operator briefs, and Harness reflection prompts cannot contaminate
    sandbox/timeout error counts.
    """
    role = str(msg.get("role") or "").strip().lower()
    if role in ("tool", "function"):
        call_id = str(msg.get("tool_call_id") or msg.get("call_id") or msg.get("id") or "").strip()
        tool_name = str(msg.get("name") or tool_name_by_id.get(call_id, "")).strip()
        return [(call_id, tool_name, _flatten_content(msg.get("content")))]

    content = msg.get("content")
    if isinstance(content, list):
        out: list[tuple[str, str, str]] = []
        for idx, item in enumerate(content):
            if not isinstance(item, dict) or item.get("type") != "tool_result":
                continue
            raw_id = str(item.get("tool_use_id") or item.get("tool_call_id") or item.get("callId") or "").strip()
            call_id = raw_id or (f"block:{idx}" if len(content) > 1 else "")
            tool_name = str(item.get("name") or item.get("tool") or tool_name_by_id.get(raw_id, "")).strip()
            body = item.get("content") if "content" in item else item.get("result")
            out.append((call_id, tool_name, _flatten_content(body)))
        return out
    return []


def _inspect_trace(
    trace_rows: list[dict[str, Any]],
    valid_ids: set[str] | None,
    *,
    dsh_jsonl_path: Path | None = None,
) -> tuple[list[str], int, int, str]:
    cited: list[str] = []
    ptc_errors = 0
    timeout_errors = 0
    last_text_blob = ""

    tool_name_by_id: dict[str, str] = {}
    dsh_results: list[tuple[int, str, str]] = []
    if dsh_jsonl_path is not None and dsh_jsonl_path.is_file():
        for line_idx, line in enumerate(dsh_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            tp = rec.get("type")
            if tp == "tool_call":
                cid = str(rec.get("callId") or "").strip()
                tname = str(rec.get("tool") or "").strip()
                if cid and tname:
                    tool_name_by_id[cid] = tname
            elif tp == "tool_result":
                cid = str(rec.get("callId") or "").strip()
                dsh_results.append((line_idx, cid, str(rec.get("result") or "")))

    for row in trace_rows:
        _record_tool_calls(row.get("assistant_message"), tool_name_by_id)
        msgs_for_map = row.get("request_messages")
        if not isinstance(msgs_for_map, list):
            msgs_for_map = row.get("new_messages") or []
        for msg in msgs_for_map:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                _record_tool_calls(msg, tool_name_by_id)

    def _is_ptc_code_result(real_call_id: str, tool_name: str) -> bool:
        t_low = tool_name.strip().lower()
        if t_low:
            return t_low in _PTC_CODE_TOOLS
        # Unnamed legacy fixtures count only when no explicit call_id exists; an unmapped call_id is ignored.
        return not real_call_id

    seen_tool_results: set[tuple[Any, ...]] = set()
    for row in trace_rows:
        if "world_icl_ids" in row:
            supplied = {value for value in (row["world_icl_ids"] or []) if isinstance(value, str)}
            valid_ids = supplied if valid_ids is None else valid_ids & supplied
        # Collect explicitly recorded citations if present.
        for cid in row.get("cited_ids") or []:
            if isinstance(cid, str) and (valid_ids is None or cid in valid_ids) and cid not in cited:
                cited.append(cid)
        assist = row.get("assistant_message") or {}
        if isinstance(assist, dict):
            atext = f"{assist.get('reasoning_content') or ''}\n{_flatten_content(assist.get('content'))}"
            for cid in extract_citations(atext, valid_ids):
                if cid not in cited:
                    cited.append(cid)
            if atext.strip():
                last_text_blob = atext

        has_full = isinstance(row.get("request_messages"), list)
        msgs = row["request_messages"] if has_full else (row.get("new_messages") or [])
        base_idx = 0 if has_full else int(row.get("prefix_len") or 0)
        for offset, msg in enumerate(msgs):
            if not isinstance(msg, dict):
                continue
            msg_idx = base_idx + offset
            role = str(msg.get("role") or "").strip().lower()
            for sub_idx, (call_id, tool_name, raw_text) in enumerate(_iter_tool_results(msg, tool_name_by_id)):
                clean_text = _WORLD_ICL_OVERLAY_RE.sub("", raw_text)
                real_call_id = "" if call_id.startswith("block:") else call_id
                if real_call_id:
                    dedup_key: tuple[Any, ...] = ("id", real_call_id)
                else:
                    digest = hashlib.sha256(clean_text.encode("utf-8", errors="replace")).hexdigest()[:16]
                    dedup_key = ("pos", msg_idx, sub_idx, role, digest)
                if dedup_key in seen_tool_results:
                    continue
                seen_tool_results.add(dedup_key)
                if _is_ptc_code_result(real_call_id, tool_name) and _PTC_ERR_RE.search(clean_text):
                    ptc_errors += 1
                if _TIMEOUT_RE.search(clean_text):
                    timeout_errors += 1

    # Reconcile Harness dsh.jsonl tool_result records (full fallback when trace.jsonl is absent, or
    # terminal tool results that completed after the final recorded LLM request in trace.jsonl).
    for line_idx, cid, raw_res in dsh_results:
        if trace_rows and not cid:
            continue
        dedup_key = ("id", cid) if cid else ("line", line_idx)
        if dedup_key in seen_tool_results:
            continue
        seen_tool_results.add(dedup_key)
        tname = tool_name_by_id.get(cid, "")
        clean_text = _WORLD_ICL_OVERLAY_RE.sub("", raw_res)
        if _is_ptc_code_result(cid, tname) and _PTC_ERR_RE.search(clean_text):
            ptc_errors += 1
        if _TIMEOUT_RE.search(clean_text):
            timeout_errors += 1

    return cited, ptc_errors, timeout_errors, last_text_blob


def _safe_seed(raw: Any) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    raise ConfigError("Missing or invalid episode seed in score.json")


def _classify_failure_mode(
    ep: dict[str, Any],
    digest: dict[str, Any],
    ptc_errors: int,
    timeout_errors: int,
    repeated_failures: int,
    scopes: list[str] | tuple[str, ...] = (),
) -> str:
    if not ep.get("valid", True):
        return "infra_error"
    ok = bool(ep.get("success")) if "success" in ep else bool(ep.get("complete"))
    if ok:
        return "success"
    steps = int(ep.get("steps") or 0)
    is_toy_assembly = isinstance(ep.get("counts"), dict)
    stage = str(ep.get("stage") or ep.get("endReason") or "")
    recent = digest.get("recentFailures") or []
    receipt_fail_blob = " ".join(
        f"{f.get('skill', '')} {f.get('state', '')} {f.get('message', '')}" for f in recent if isinstance(f, dict)
    )
    fail_blob = f"{stage} {receipt_fail_blob}"

    if is_toy_assembly:
        if ep.get("foreignMoved") or ep.get("foreignGrasped") or ep.get("foreignScrewsUsed"):
            return "foreign_kit_interference"
        if ptc_errors >= 2 or timeout_errors >= 2:
            if ptc_errors >= 2 and timeout_errors >= 2:
                return "ptc_sandbox_error" if ptc_errors >= timeout_errors else "vlm_or_observe_timeout"
            return "ptc_sandbox_error" if ptc_errors >= 2 else "vlm_or_observe_timeout"
        if repeated_failures >= 2:
            return "repeated_identical_failure"
        counts = ep.get("counts") or {}
        total = int(counts.get("total") or 0)
        placed = int(counts.get("placed") or 0)
        aligned = int(counts.get("aligned") or 0)
        seated = int(counts.get("seated") or 0)
        if total > 0:
            if placed == 0:
                return "placement_no_progress"
            if aligned < placed:
                return "alignment_tolerance_failure"
            if seated < aligned or seated < total:
                return "fastening_seat_failure"
        if ep.get("kitHeldByRobot") or ep.get("supportedByKitTable") is False:
            return "false_acceptance_finish"
        if _STALL_RE.search(fail_blob):
            return "horizon_or_stall"
        return "incomplete_execution"

    if steps == 0 and ptc_errors > 0:
        return "ptc_sandbox_error"
    if steps == 0 and timeout_errors > 0:
        return "vlm_or_observe_timeout"
    if repeated_failures >= 2:
        return "repeated_identical_failure"
    if _TRANSPORT_TIMEOUT_RE.search(receipt_fail_blob):
        return "transport_timeout"
    if _ROLLOUT_RE.search(receipt_fail_blob):
        return "false_acceptance_finish"
    if _ENCLOSURE_CLOSED_RE.search(fail_blob):
        return "enclosure_closed"
    if _WRONG_REFERENT_RE.search(fail_blob):
        return "wrong_referent"
    if _EDGE_MASK_RE.search(fail_blob):
        return "edge_mask_only"
    if _RELEASE_OUTSIDE_RE.search(fail_blob):
        return "release_outside_support"
    if _GRASP_MISS_RE.search(fail_blob):
        control_blob = f"{ep.get('task', '')} {ep.get('lang', '')} {fail_blob}"
        if "SKILL:pick_place" not in scopes and _CONTROL_ACTUATION_RE.search(control_blob):
            return "articulation_no_progress"
        return "empty_grasp_or_drop"
    if _ARTIC_RE.search(fail_blob) and (
        "failed" in fail_blob.lower() or "did not slide" in fail_blob.lower()
        or "0.0" in fail_blob or "incomplete" in stage
    ):
        return "articulation_no_progress"
    if _STALL_RE.search(receipt_fail_blob):
        return "horizon_or_stall"
    if ptc_errors >= 2 or timeout_errors >= 2:
        if ptc_errors >= 2 and timeout_errors >= 2:
            return "ptc_sandbox_error" if ptc_errors >= timeout_errors else "vlm_or_observe_timeout"
        return "ptc_sandbox_error" if ptc_errors >= 2 else "vlm_or_observe_timeout"
    if _STALL_RE.search(fail_blob):
        return "horizon_or_stall"
    if steps == 0:
        return "zero_steps"
    # Agent stopped early (under horizon) believing it succeeded without official pass.
    horizon = ep.get("horizonSteps")
    if horizon and steps < int(0.85 * int(horizon)) and str(ep.get("endReason") or "") in ("completed", "agent_done"):
        return "false_acceptance_finish"
    return "incomplete_execution"


def resolve_score_json(round_dir: Path, score_path: Path | None = None) -> Path:
    """Resolve ``score.json`` from an explicit path/dir or under ``<round_dir>`` / ``<round_dir>/score``."""
    if score_path is not None:
        sp = Path(score_path)
        if sp.is_dir():
            if (sp / "score.json").is_file():
                return sp / "score.json"
            if (sp / "score" / "score.json").is_file():
                return sp / "score" / "score.json"
        if sp.is_file():
            return sp
        raise FileNotFoundError(f"score.json not found at {sp}")

    rdir = Path(round_dir)
    if rdir.is_file() and rdir.suffix.lower() == ".json":
        return rdir
    nested = rdir / "score" / "score.json"
    direct = rdir / "score.json"
    if nested.is_file():
        return nested
    if direct.is_file():
        return direct
    raise FileNotFoundError(
        f"score.json not found under {rdir} (checked {direct} and {nested})"
    )


def analyze_round(
    round_dir: Path,
    *,
    score_path: Path | None = None,
    exclude_seeds: set[int] | list[int] | None = None,
    valid_playbook_ids: set[str] | None = None,
) -> RoundDiagnosis:
    """Analyze a scored round directory (strictly excluding ``exclude_seeds``)."""
    rdir = Path(round_dir)
    spath = resolve_score_json(rdir, score_path)

    fallback_base = spath.parent.parent if spath.parent.name == "score" else spath.parent
    data = json.loads(spath.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ConfigError(f"Expected an episodes list in {spath}")
    raw_eps = data["episodes"]
    holdout = set(int(s) for s in (exclude_seeds or ()))

    diag_eps: list[EpisodeDiagnosis] = []
    excluded_holdout = 0
    failure_counts: collections.Counter[str] = collections.Counter()
    seen_runs: set[str] = set()
    allowed_parents = {fallback_base.resolve()}
    if rdir.is_dir():
        allowed_parents.add(rdir.resolve())

    # Phase 1: strictly validate and reserve EVERY scored run identity (including holdout rows)
    # BEFORE filtering holdout seeds or reading any episode receipts/traces from disk.
    dev_rows: list[tuple[dict[str, Any], str, int, bool]] = []
    for ep in raw_eps:
        if not isinstance(ep, dict) or not isinstance(ep.get("valid"), bool):
            raise ConfigError("Expected scored episodes with a boolean valid flag")
        seed = _safe_seed(ep.get("seed"))
        run_name = ep.get("run") if "run" in ep else ep.get("episode")
        if (
            not isinstance(run_name, str)
            or not run_name
            or run_name in (".", "..")
            or Path(run_name).name != run_name
        ):
            raise ConfigError("Expected a valid episode directory name in score.json")
        if run_name in seen_runs:
            raise ConfigError(f"Duplicate scored run {run_name}")
        seen_runs.add(run_name)
        if seed in holdout:
            excluded_holdout += 1
            continue
        outcome_val = ep.get("success") if "success" in ep else ep.get("complete")
        if not isinstance(outcome_val, bool):
            raise ConfigError(f"Missing or invalid result for {run_name}")
        if "officialComparable" in ep and not isinstance(ep["officialComparable"], bool):
            raise ConfigError(f"Invalid officialComparable flag for {run_name}")
        if "official_comparable" in ep and not isinstance(ep["official_comparable"], bool):
            raise ConfigError(f"Invalid official_comparable flag for {run_name}")
        if not ep["valid"]:
            continue
        dev_rows.append((ep, run_name, seed, outcome_val))

    # Phase 2: inspect validated dev episode directories strictly within the scored round.
    for ep, run_name, seed, outcome_val in dev_rows:
        ep_dir = (
            (rdir / run_name)
            if (rdir.is_dir() and (rdir / run_name).exists())
            else (fallback_base / run_name)
        )
        resolved_ep = ep_dir.resolve()
        if not any(resolved_ep.is_relative_to(parent) and resolved_ep.parent == parent for parent in allowed_parents):
            raise ConfigError(f"Episode directory outside the scored round: {run_name}")
        meta_path = ep_dir / "episode.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigError(f"Unreadable episode.json for {run_name}: {exc}") from exc
            if not isinstance(meta, dict):
                raise ConfigError(f"Invalid episode.json for {run_name}")
            if _safe_seed(meta.get("seed")) != seed:
                raise ConfigError(f"Seed mismatch for {run_name}")
            meta_task = meta.get("task")
            row_task = ep.get("task") or ep.get("kit")
            if isinstance(meta_task, str) and meta_task.strip() and isinstance(row_task, str) and row_task.strip():
                if meta_task.strip() != row_task.strip():
                    raise ConfigError(f"Task mismatch for {run_name}: {meta_task!r} != {row_task!r}")
        digest = receipt_digest(ep_dir / "receipts") if (ep_dir / "receipts").is_dir() else {"available": False}
        trace_rows = _read_trace_rows(ep_dir / "trace.jsonl")
        cited, ptc_errs, timeout_errs, _ = _inspect_trace(
            trace_rows,
            valid_playbook_ids,
            dsh_jsonl_path=ep_dir / "logs" / "dsh.jsonl",
        )

        recent_fails = list(digest.get("recentFailures") or [])
        sig_counts = collections.Counter(
            (str(f.get("skill") or ""), str(f.get("message") or "")[:60])
            for f in recent_fails if isinstance(f, dict)
        )
        repeated = max(sig_counts.values(), default=0)

        bench = str(ep.get("benchmark") or "toy_assembly")
        task = str(ep.get("task") or ep.get("kit") or "default")
        lang = str(ep.get("lang") or "").strip()
        if not lang and (ep_dir / "eval.json").is_file():
            try:
                ev_obj = json.loads((ep_dir / "eval.json").read_text(encoding="utf-8"))
                if isinstance(ev_obj, dict):
                    lang = str(ev_obj.get("lang") or ev_obj.get("instruction") or "").strip()
            except (OSError, ValueError):
                pass
        renderer = str(ep.get("renderer") or "native")
        valid = True
        ok = bool(outcome_val)
        steps = int(ep.get("steps") or 0)
        horizon = ep.get("horizonSteps")
        stage = str(ep.get("stage") or ep.get("endReason") or ("success" if ok else "incomplete"))
        # Same (benchmark, task/lang, body) word-token inference the runner uses to render the overlay.
        cap_hint = f"{task} {lang}".strip() if (lang and lang not in task) else task
        if isinstance(ep.get("counts"), dict):
            cap_hint = f"{cap_hint} assembly screw fasten"
        if bench == "toy_assembly":
            scopes = episode_scopes("steward_bot", cap_hint, body="steward-bot")
        else:
            scopes = episode_scopes(bench, cap_hint)

        mode = _classify_failure_mode(ep, digest, ptc_errs, timeout_errs, repeated, scopes=scopes)
        if not ok:
            failure_counts[mode] += 1
        off_comp_raw = ep.get("officialComparable") if "officialComparable" in ep else ep.get("official_comparable")
        diag_eps.append(EpisodeDiagnosis(
            run=run_name,
            benchmark=bench,
            task=task,
            seed=seed,
            renderer=renderer,
            valid=valid,
            success=ok,
            steps=steps,
            horizon_steps=int(horizon) if horizon is not None else None,
            stage=stage,
            failure_mode=mode,
            turns=len(trace_rows),
            cited_ids=cited,
            repeated_failures=repeated,
            ptc_errors=ptc_errs,
            timeout_errors=timeout_errs,
            skill_outcomes=dict(digest.get("skillOutcomes") or {}),
            recent_failures=recent_fails[-4:],
            scopes=scopes,
            official_comparable=bool(off_comp_raw) if off_comp_raw is not None else (renderer == "native"),
            lang=lang,
        ))

    by_grp: dict[str, list[EpisodeDiagnosis]] = {}
    for e in diag_eps:
        if not e.valid:
            continue
        by_grp.setdefault(f"{e.benchmark}/{e.task}", []).append(e)

    groups: list[GroupTriage] = []
    for gname, items in sorted(by_grp.items()):
        passed = [e for e in items if e.success]
        failed = [e for e in items if not e.success]
        if failed and passed:
            triage = "full"
        elif not failed:
            triage = "vote_only"
        else:
            triage = "trap_only"

        mcounts = collections.Counter(e.failure_mode for e in failed)
        scopes_union: list[str] = []
        for e in items:
            for sc in e.scopes:
                if sc not in scopes_union:
                    scopes_union.append(sc)

        notes: list[str] = []
        if triage == "full":
            p_steps = sum(e.steps for e in passed) / len(passed)
            f_steps = sum(e.steps for e in failed) / len(failed)
            p_turns = sum(e.turns for e in passed) / len(passed)
            f_turns = sum(e.turns for e in failed) / len(failed)
            notes.append(
                f"passing avg steps={p_steps:.1f} turns={p_turns:.1f} vs failing avg steps={f_steps:.1f} turns={f_turns:.1f}"
            )
            if any(e.repeated_failures >= 2 for e in failed):
                notes.append("failing runs repeat identical failed skills without state recovery")
            if any(e.ptc_errors > 0 for e in failed) and not any(e.ptc_errors > 0 for e in passed):
                notes.append("failing runs hit PTC sandbox/script errors absent in passing runs")
        elif triage == "trap_only":
            top_mode = mcounts.most_common(1)[0][0] if mcounts else "incomplete_execution"
            notes.append(f"all {len(failed)} dev episode(s) failed; dominant mode={top_mode}")
        fail_ptc = sum(e.ptc_errors for e in failed)
        fail_to = sum(e.timeout_errors for e in failed)
        if fail_ptc > 0:
            notes.append(f"failing runs logged {fail_ptc} persistent-REPL SyntaxError or disallowed shell-out error(s)")
        if fail_to > 0:
            notes.append(f"failing runs logged {fail_to} /ego/* or perception HTTP timeout error(s)")

        groups.append(GroupTriage(
            group=gname,
            triage=triage,
            passed=len(passed),
            failed=len(failed),
            scopes=scopes_union,
            dominant_failure_modes=mcounts.most_common(3),
            contrast_notes=notes,
        ))

    valid_eps = [e for e in diag_eps if e.valid]
    return RoundDiagnosis(
        round_dir=str(rdir),
        total_episodes=len(raw_eps),
        excluded_holdout=excluded_holdout,
        valid_dev=len(valid_eps),
        passed_dev=sum(1 for e in valid_eps if e.success),
        failed_dev=sum(1 for e in valid_eps if not e.success),
        episodes=diag_eps,
        groups=groups,
        failure_counts=dict(failure_counts),
    )
