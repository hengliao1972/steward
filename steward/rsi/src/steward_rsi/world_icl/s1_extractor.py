"""S1 Replay / Passing-Run Workflow Card Extractor and Zero-Demo Card Synthesizer.

- ``anchor_mode = "s1_replay"``: extracts general, lint-verified relative :class:`WorkflowCard`
  skeletons (``Memory v0``) from offline PR #68 replays (``timeline.json``) or passing Dev
  evaluation directories (``eval.json`` + ``trace.jsonl``/``receipts``), stripping all coordinates,
  seed numbers, simulator truth IDs, and benchmark/task names.
- ``anchor_mode = "zero_demo"``: synthesizes or revises :class:`WorkflowCard` entries strictly
  from the agent's own Dev evaluation diagnostics without any external demonstration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .library import (
    WorkflowCard,
    WorkflowStage,
    card_signature,
    classify_operator_family,
    compound_operator_features,
    default_relative_params,
    embodiment_tags_from_scopes,
    extract_intent_terms,
    extract_semantic_tokens,
    make_card_id,
    merge_card_revision,
    operator_workflow_lessons,
)
from .linter import lint_workflow_card
from .reflect import (
    _MODE_STAGE_HINTS,
    _STAGE_TEMPLATES,
    _build_stages,
    _dedup_consecutive,
    _mine_episode_diagnostic_mode,
    _mode_card_proposal,
    synthesize_zero_demo_card_update,
    synthesize_zero_demo_card_updates,
)
from .schema import episode_scopes, infer_scopes

_SKILL_CALL_RE = re.compile(r"skill\s*[:=]\s*['\"]([a-z_]+)['\"]")
_SLOW_PATH_ROUTE_RE = re.compile(r"/ego/(?:color-blobs|depth-patch|pixel-to-3d|move-tcp-delta)\b")

# Holdout fail-closed: any of these markers in a source's split tag / episode id / path means the
# episode belongs to a blind / unseen / holdout split and is never used as a demonstration.
_HOLDOUT_MARKER_RE = re.compile(r"(?<![a-z0-9])(?:blind|unseen|holdout|held[-_ ]?out)(?![a-z])", re.I)
_SEED_TEXT_RES = (
    re.compile(r"(?<![a-z0-9])s(\d{1,5})(?![a-z0-9])", re.I),
    re.compile(r"(?<![a-z0-9])seed[\s_:=#-]*(\d{1,6})(?![0-9])", re.I),
    re.compile(r"(?<![a-z0-9])(?:idx|episode|init|variant|key|i)[\s_:=#-]*(\d{1,6})(?![0-9])", re.I),
    # "ep 2" / "ep_2" name a seed; runner directories "ep003-..." are episode indices, not seeds.
    re.compile(r"(?<![a-z0-9])ep[\s_:=#-]+(\d{1,6})(?![0-9])", re.I),
)
_SEED_KEYS = ("seed", "variant", "idx", "init", "episode", "key")


def _int_seed(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _seeds_in_text(text: str) -> set[int]:
    found: set[int] = set()
    for rx in _SEED_TEXT_RES:
        for m in rx.finditer(text or ""):
            found.add(int(m.group(1)))
    return found


def _collect_seed_evidence(data: dict[str, Any]) -> tuple[dict[str, int], set[int], list[str], bool]:
    """Collect ``(keyed_ints, all_ints, extra_texts, malformed)`` across all ``_SEED_KEYS``."""
    keyed: dict[str, int] = {}
    all_ints: set[int] = set()
    extra_texts: list[str] = []
    malformed = False
    for key in _SEED_KEYS:
        if key not in data:
            continue
        val = data.get(key)
        if val is None or val == "":
            continue
        parsed = _int_seed(val)
        if parsed is not None:
            keyed[key] = parsed
            all_ints.add(parsed)
        elif key == "episode" and isinstance(val, dict):
            sub_keyed, sub_all, sub_txt, sub_mal = _collect_seed_evidence(val)
            all_ints.update(sub_all)
            extra_texts.extend(sub_txt)
            if sub_mal:
                malformed = True
            if key not in keyed and len(set(sub_keyed.values())) == 1:
                keyed[key] = next(iter(sub_keyed.values()))
        elif isinstance(val, str):
            probe = f"{key}={val}"
            extra_texts.append(probe)
            if key in ("seed", "variant", "idx", "init") and not _seeds_in_text(probe):
                malformed = True
        else:
            malformed = True
    return keyed, all_ints, extra_texts, malformed


def _holdout_verdict(
    canonical_explicit: set[int],
    all_explicit: set[int],
    texts: list[str],
    exclude_seeds: set[int],
    *,
    malformed: bool = False,
    rng_seeds: set[int] | None = None,
    caller_seed: int | None = None,
) -> tuple[bool, str, int | None]:
    """Return ``(usable, reason, seed)``; fail closed on missing, held-out, malformed, or conflicting seeds.

    When ``caller_seed`` is explicitly supplied by the caller (e.g. an official demo init index),
    it takes precedence over noisy filename regex matches while still enforcing holdout markers and
    ``exclude_seeds`` quarantine.
    """
    blob = " | ".join(t for t in texts if t)
    if _HOLDOUT_MARKER_RE.search(blob):
        return False, "holdout_marker", None
    if caller_seed is not None:
        if malformed:
            return False, "malformed_seed", None
        c_seed = int(caller_seed)
        if c_seed in exclude_seeds:
            return False, f"holdout_seed:{c_seed}", c_seed
        return True, "ok", c_seed
    text_seeds = _seeds_in_text(blob)
    all_seeds = set(all_explicit) | set(canonical_explicit) | set(text_seeds)
    held = sorted(all_seeds & exclude_seeds)
    if held:
        return False, f"holdout_seed:{held[0]}", held[0]
    if malformed:
        return False, "malformed_seed", None
    if not all_seeds:
        return False, "unknown_seed", None
    if len(canonical_explicit) > 1:
        return False, "conflicting_seed", None
    if len(canonical_explicit) == 1:
        seed = next(iter(canonical_explicit))
        non_rng_text = text_seeds - set(rng_seeds or ())
        if non_rng_text and non_rng_text != {seed}:
            return False, "conflicting_seed", None
        return True, "ok", seed
    if len(text_seeds) != 1:
        return False, "ambiguous_seed", None
    return True, "ok", next(iter(text_seeds))


def _rel_parts(path: Path, root: Path | None) -> list[str]:
    try:
        rel = path.relative_to(root) if root is not None else Path(path.name)
    except ValueError:
        rel = Path(path.name)
    return [part for part in rel.parts if part not in (".", "")]

_SKILL_TO_FAMILY: dict[str, str] = {
    "look_around": "observe",
    "navigate": "navigate",
    "open": "open",
    "close": "close",
    "pick": "pick",
    "place": "place",
    "bimanual": "handover",
    "handover": "handover",
    "press": "press",
    "push": "push",
    "turn_on": "press",
    "turn_off": "press",
    "assemble_onto": "mate",
    "fasten_onto": "mate",
    "insert_screw_into_hole": "mate",
    "wipe": "press",
    "pour": "place",
}




def _timeline_holdout_check(data: dict[str, Any], timeline_path: Path, root: Path | None,
                            exclude_seeds: set[int]) -> tuple[bool, str]:
    keyed, all_ints, extra_texts, malformed = _collect_seed_evidence(data)
    texts = [
        str(data.get("split_tag") or ""),
        str(data.get("episode_id") or ""),
        *extra_texts,
        *_rel_parts(timeline_path.parent, root),
    ]
    usable, reason, _ = _holdout_verdict(
        set(keyed.values()), all_ints, texts, exclude_seeds, malformed=malformed,
    )
    return usable, reason


def _extract_from_timeline(timeline_path: Path, exclude_seeds: set[int] | None = None,
                           root: Path | None = None,
                           quarantine: list[dict[str, Any]] | None = None,
                           *,
                           track: str = "b") -> WorkflowCard | None:
    try:
        data = json.loads(timeline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    usable, reason = _timeline_holdout_check(data, timeline_path, root, set(exclude_seeds or ()))
    if not usable:
        if quarantine is not None:
            quarantine.append({"source": str(timeline_path), "reason": reason})
        return None
    verdict = data.get("verdict") or {}
    if str(verdict.get("status") or "").upper() != "PASS":
        return None

    goal_text = str(data.get("task_goal") or data.get("task_goal_full") or "")
    body = str(data.get("body_profile") or "")
    steps = data.get("steps") or []

    families: list[str] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        code = str(st.get("code") or "")
        for sk in _SKILL_CALL_RE.findall(code):
            fam = _SKILL_TO_FAMILY.get(sk)
            if fam:
                families.append(fam)
    if not families:
        return None

    verbs, roles, operators = extract_semantic_tokens(goal_text)
    for fam in families:
        if fam in ("pick", "place", "open", "close", "press", "push", "handover", "mate", "navigate"):
            verbs.add(fam)
    if not verbs:
        verbs.add("pick")
    if not roles:
        roles.add("graspable")

    scopes = infer_scopes(embodiment=body, capabilities=f"{goal_text} {' '.join(families)}")
    emb_tags = sorted(embodiment_tags_from_scopes(scopes)) or ["tabletop"]
    op_list = sorted(operators)
    stages = _build_stages(families, operators=op_list)
    for st in stages:
        if st.action_family in ("pick", "place", "open", "close", "press", "push", "handover", "mate", "navigate"):
            verbs.add(st.action_family)
    lessons = operator_workflow_lessons(op_list)
    intent_terms = extract_intent_terms(goal_text) if str(track or "b").strip().lower() == "a" else ()
    cid = make_card_id(
        sorted(verbs), sorted(roles), stages, operators=op_list, intent_terms=intent_terms, source="s1_replay"
    )
    return WorkflowCard(
        card_id=cid,
        action_verbs=sorted(verbs)[:6],
        object_roles=sorted(roles)[:6],
        operators=op_list,
        embodiment_tags=emb_tags,
        stages=stages,
        params=default_relative_params(),
        lessons=lessons,
        intent_terms=intent_terms,
        status="active",
        helpful=1,
        source="s1_replay",
    )


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _extract_families_from_trace(trace_path: Path) -> tuple[list[str], str]:
    """Mine executed action families and fallback user prompt text from ``trace.jsonl``."""
    if not trace_path.is_file():
        return [], ""
    families: list[str] = []
    user_goal = ""
    try:
        lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], ""
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            break
        if not isinstance(row, dict):
            continue
        if not user_goal:
            for msg in row.get("new_messages") or []:
                if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    user_goal = msg["content"][:400]
                    break
        assist = row.get("assistant_message") or {}
        if isinstance(assist, dict):
            blob = json.dumps(assist, ensure_ascii=False)
            for sk in _SKILL_CALL_RE.findall(blob):
                fam = _SKILL_TO_FAMILY.get(sk)
                if fam:
                    families.append(fam)
            if _SLOW_PATH_ROUTE_RE.search(blob):
                families.append("slow_path")
    return families, user_goal


def _extract_from_episode_dir(ep_dir: Path, exclude_seeds: set[int], root: Path | None = None,
                              quarantine: list[dict[str, Any]] | None = None,
                              *,
                              track: str = "b") -> WorkflowCard | None:
    ev_p = ep_dir / "eval.json"
    if not ev_p.is_file():
        return None
    try:
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(ev, dict) or ev.get("success") is not True or ev.get("infra_error"):
        return None
    # Collect every seed field across both episode.json and eval.json so conflicting metadata can
    # never mask a holdout seed, while recognizing ports where ``key`` is the episode seed and
    # ``seed`` (>= 1000) is the simulator's derived physics RNG seed.
    ep_meta = _read_json_dict(ep_dir / "episode.json")
    ep_keyed, ep_all, ep_txt, ep_mal = _collect_seed_evidence(ep_meta)
    ev_keyed, ev_all, ev_txt, ev_mal = _collect_seed_evidence(ev)
    ep_vals = set(ep_keyed.values())
    rng_seeds: set[int] = set()
    if (
        "key" in ev_keyed
        and "seed" in ev_keyed
        and ev_keyed["key"] != ev_keyed["seed"]
        and ev_keyed["seed"] >= 1000
        and (not ep_vals or ep_vals == {ev_keyed["key"]})
    ):
        rng_val = ev_keyed["seed"]
        rng_seeds.add(rng_val)
        ev_canonical = {
            v for k, v in ev_keyed.items()
            if not (k in ("seed", "episode") and v == rng_val)
        }
    else:
        ev_canonical = set(ev_keyed.values())
    canonical_explicit = ep_vals | ev_canonical
    all_explicit = ep_all | ev_all
    texts = [
        str(ev.get("split_tag") or ""),
        str(ev.get("episode_id") or ""),
        str(ep_meta.get("split_tag") or ""),
        str(ep_meta.get("run") or ""),
        *ep_txt,
        *ev_txt,
        *_rel_parts(ep_dir, root),
    ]
    usable, reason, _ = _holdout_verdict(
        canonical_explicit,
        all_explicit,
        texts,
        exclude_seeds,
        malformed=(ep_mal or ev_mal),
        rng_seeds=rng_seeds,
    )
    if not usable:
        if quarantine is not None:
            quarantine.append({"source": str(ep_dir), "reason": reason})
        return None

    families: list[str] = []
    rdir = ep_dir / "receipts"
    if rdir.is_dir():
        for rp in sorted(rdir.glob("receipts-*.jsonl")):
            for line in rp.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                receipt = row.get("receipt") or {}
                if isinstance(receipt, dict) and receipt.get("state") == "succeeded":
                    postcondition = receipt.get("postcondition") or row.get("postcondition") or {}
                    if isinstance(postcondition, dict) and postcondition.get("handover") is True:
                        fam: str | None = "handover"
                    else:
                        fam = _SKILL_TO_FAMILY.get(str(row.get("skill") or ""))
                    if fam:
                        families.append(fam)
    trace_families, trace_goal = _extract_families_from_trace(ep_dir / "trace.jsonl")
    if not families and trace_families:
        families.extend(trace_families)
    elif "slow_path" in trace_families and "slow_path" not in families:
        families.append("slow_path")

    lang_text = str(ev.get("lang") or ev.get("instruction") or "")
    task_ident = str(ep_meta.get("task") or ev.get("task") or ev.get("env") or ev.get("scenario") or "")
    goal_text = " ".join(part for part in (lang_text, task_ident) if part).strip() or trace_goal
    if not families:
        # Infer minimal families from instruction/task tokens if receipt and trace logs are absent.
        verbs0, _, _ = extract_semantic_tokens(goal_text)
        for fam in ("open", "pick", "handover", "place", "mate", "press", "push", "close"):
            if fam in verbs0:
                families.append(fam)
    if not families:
        return None

    verbs, roles, operators = extract_semantic_tokens(goal_text)
    verbs.update(f for f in families if f in ("pick", "place", "open", "close", "press", "push", "handover", "mate", "navigate"))
    if not verbs:
        verbs.add("pick")
    if not roles:
        roles.add("graspable")
    bench = str(ep_meta.get("benchmark") or ev.get("benchmark") or "")
    scopes = episode_scopes(bench, f"{task_ident} {goal_text} {' '.join(families)}")
    emb_tags = sorted(embodiment_tags_from_scopes(scopes)) or ["tabletop"]
    op_list = sorted(operators)
    stages = _build_stages(families, operators=op_list)
    for st in stages:
        if st.action_family in ("pick", "place", "open", "close", "press", "push", "handover", "mate", "navigate"):
            verbs.add(st.action_family)
    lessons = operator_workflow_lessons(op_list)
    intent_src = lang_text or trace_goal or goal_text
    intent_terms = extract_intent_terms(intent_src) if str(track or "b").strip().lower() == "a" else ()
    cid = make_card_id(
        sorted(verbs), sorted(roles), stages, operators=op_list, intent_terms=intent_terms, source="s1_replay"
    )
    return WorkflowCard(
        card_id=cid,
        action_verbs=sorted(verbs)[:6],
        object_roles=sorted(roles)[:6],
        operators=op_list,
        embodiment_tags=emb_tags,
        stages=stages,
        params=default_relative_params(),
        lessons=lessons,
        intent_terms=intent_terms,
        status="active",
        helpful=1,
        source="s1_replay",
    )


def extract_s1_cards(
    source_paths: list[Path],
    *,
    exclude_seeds: set[int] | None = None,
    strict_lint: bool = True,
    task_re: Any = None,
    track: str = "b",
) -> tuple[list[WorkflowCard], list[dict[str, Any]]]:
    """Extract and lint-verify ``Memory v0`` workflow cards from replays or passing Dev rounds.

    Fails closed on holdout: every timeline and episode directory must expose a known seed that
    is not in ``exclude_seeds`` and must carry no blind/unseen/holdout marker; anything else is
    quarantined (returned in ``rejected`` with ``reason``) instead of extracted.
    """
    eff_track = str(track or "b").strip().lower()
    if eff_track not in ("a", "b"):
        raise ValueError(f"track must be 'a' or 'b', got {track!r}")
    excluded = set(exclude_seeds or ())
    by_id: dict[str, WorkflowCard] = {}
    rejected: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []

    candidates: list[WorkflowCard] = []
    bddl_sources: list[Path] = []
    for raw_path in source_paths:
        p = Path(raw_path)
        if p.is_file() and p.suffix.lower() == ".bddl":
            bddl_sources.append(p)
        elif p.is_file() and p.name == "timeline.json":
            card = _extract_from_timeline(p, excluded, root=p.parent.parent, quarantine=quarantine, track=eff_track)
            if card is not None:
                candidates.append(card)
        elif p.is_dir():
            for tl in sorted(p.rglob("timeline.json")):
                card = _extract_from_timeline(tl, excluded, root=p.parent, quarantine=quarantine, track=eff_track)
                if card is not None:
                    candidates.append(card)
            for ev in sorted(p.rglob("eval.json")):
                card = _extract_from_episode_dir(ev.parent, excluded, root=p.parent, quarantine=quarantine, track=eff_track)
                if card is not None:
                    candidates.append(card)
            if any(p.rglob("*.bddl")):
                bddl_sources.append(p)
    if bddl_sources:
        from .s1_bddl import extract_bddl_s1_cards

        bddl_cards, bddl_rej = extract_bddl_s1_cards(
            bddl_sources,
            track=eff_track,
            exclude_seeds=excluded,
            strict_lint=strict_lint,
            task_re=task_re,
        )
        candidates.extend(bddl_cards)
        rejected.extend(bddl_rej)
    rejected.extend({"quarantined": True, **q} for q in quarantine)

    for card in candidates:
        viols = lint_workflow_card(card, task_re=task_re)
        if viols and strict_lint:
            rejected.append({
                "card_id": card.card_id,
                "violations": [{"rule": v.rule, "detail": v.detail} for v in viols],
            })
            continue
        if card.card_id in by_id:
            # Merge compatible embodiment tags and tally supporting trajectories across replays/Dev runs.
            existing = by_id[card.card_id]
            merged_tags = sorted(set(existing.embodiment_tags) | set(card.embodiment_tags))
            existing.embodiment_tags = merged_tags
            existing.helpful += max(1, int(card.helpful))
        else:
            by_id[card.card_id] = card

    return list(by_id.values()), rejected

__all__ = [
    "extract_s1_cards",
    "synthesize_zero_demo_card_update",
    "synthesize_zero_demo_card_updates",
]
