"""Contrastive Reflector -> Reviewer -> Linter staging for World-ICL playbook revisions.

Produces bounded, general, lint-verified candidate edits under a diminishing edit schedule.
Supports both LLM-backed Reflector+Reviewer (via :class:`steward_rsi.providers.Provider`)
and a deterministic offline rule-synthesis fallback for zero-cost rehearsal and testing.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

from ..providers import Provider, ProviderError
from .diagnosis import RoundDiagnosis
from .library import (
    WorkflowCard,
    WorkflowStage,
    card_signature,
    classify_operator_family,
    compound_operator_features,
    default_relative_params,
    embodiment_tags_from_scopes,
    extract_intent_terms,
    extract_relation_operators,
    extract_semantic_tokens,
    make_card_id,
    merge_card_revision,
    operator_workflow_lessons,
)
from .linter import LintViolation, lint_entry, lint_playbook, lint_workflow_card, overlap_ratio
from .schema import SCOPE_GLOBAL, Playbook, PlaybookEntry, approx_tokens

EDIT_BUDGET_SCHEDULE = (4, 3, 2, 1)

REFLECTOR_SYSTEM = (
    "You are the World-ICL Reflector for a general multi-embodiment robotics system. "
    "Given anonymized Tier-D failure statistics and contrastive diagnostics, propose concise, "
    "strictly general physical/operational playbook entries (rule, trap, recovery, or postcondition). "
    "NEVER mention benchmark names, task names, seed numbers, episode IDs, coordinates, simulator truth, "
    "or hardcoded absolute left/right arms. Return ONLY compact JSON."
)

REVIEWER_SYSTEM = (
    "You are an independent World-ICL Reviewer auditing proposed playbook edits against actual failure "
    "statistics. Reject any edit that is unsupported by the evidence, redundant with existing entries, "
    "or leaks task/seed/coordinate/ground-truth specifics. Return ONLY compact JSON."
)


@dataclasses.dataclass
class ProposalBatch:
    accepted: list[PlaybookEntry]
    rejected: list[dict[str, Any]]
    source: str  # "llm_reflector_reviewer" | "deterministic_fallback"
    edit_budget: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "editBudget": self.edit_budget,
            "accepted": [e.to_dict() for e in self.accepted],
            "rejected": list(self.rejected),
        }


def edit_budget_for_round(round_index: int) -> int:
    """Diminishing edit budget schedule ``[4, 3, 2, 1]``."""
    idx = max(0, min(int(round_index), len(EDIT_BUDGET_SCHEDULE) - 1))
    return EDIT_BUDGET_SCHEDULE[idx]


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    clean = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.S)
    if fence:
        clean = fence.group(1)
    else:
        start = clean.find("{")
        end = clean.rfind("}")
        if start >= 0 and end > start:
            clean = clean[start : end + 1]
    try:
        obj = json.loads(clean)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


# General Tier-D fallback templates keyed purely by observable failure mode (zero task/seed coupling).
_DETERMINISTIC_REMEDIES: dict[str, dict[str, str]] = {
    "false_acceptance_finish": {
        "scope": SCOPE_GLOBAL,
        "kind": "postcondition",
        "when": "A macro is still running at task end, sets postcondition.partial_warning, or flags mating/roll-out ambiguity",
        "do": (
            "NEVER finish or send a final reply while currentSkill.state is running: skill_wait until succeeded or "
            "failed; retry open/close once ONLY when postcondition.partial_warning is true, and recover on failed."
        ),
        "check": "Terminal succeeded is confirmed (including retract) and any partial_warning is retried once.",
    },
    "transport_timeout": {
        "scope": SCOPE_GLOBAL,
        "kind": "recovery",
        "when": "A skill receipt or robot link call fails with transport_timeout, TimeoutError, or connection timeout",
        "do": (
            "Do not assume the timed-out command had zero physical effect: query fresh ego_state first to inspect "
            "actual TCP, base, and holding state after link recovery before resuming or adjusting."
        ),
        "check": "Fresh ego_state confirms true post-timeout robot and object state without blind duplicate motions.",
    },
    "repeated_identical_failure": {
        "scope": SCOPE_GLOBAL,
        "kind": "trap",
        "when": "The same skill and target fail once with no meaningful robot or object state change",
        "do": (
            "Abort identical retries immediately; inspect reflection evidence, alter base standoff, switch to the "
            "opposite unobstructed arm, or transition to bounded slow-path atomic perception and TCP deltas."
        ),
        "check": "Next attempt uses a measurably different approach pose, arm, or atomic slow-path primitive.",
    },
    "ptc_sandbox_error": {
        "scope": SCOPE_GLOBAL,
        "kind": "trap",
        "when": "A run_code turn fails with persistent-REPL redeclaration, top-level return, or disallowed CLI call",
        "do": (
            "Execute each run_code snippet as `await (async () => { ...; console.log(out); return out; })()`; "
            "omit arm or pass 'auto' on macro skills, and ban JS JPEG decoders, python3, PIL, cv2, ffmpeg, "
            "node:fs, and child_process."
        ),
        "check": "Snippet runs with zero exceptions, returns or logs visible tool output, and advances perception or motion.",
    },
    "empty_grasp_or_drop": {
        "scope": "SKILL:pick_place",
        "kind": "recovery",
        "when": "A macro grasp closes empty, reports zero lift (lifted_dz_m == 0), or drops payload during transfer",
        "do": (
            "Re-observe freshly and retry macro pick (or dual-arm transfer via macro pick on the held entity with "
            "the opposite free arm); use surfaced atomicApi slow-path recovery only after repeated macro failures."
        ),
        "check": "Proprioceptive holding stays true after terminal macro lift or dual-arm transfer.",
    },
    "articulation_no_progress": {
        "scope": "SKILL:articulated",
        "kind": "recovery",
        "when": "An open, close, lever, or button/pad action finishes with zero displacement or partial_warning",
        "do": (
            "For a pure button/keypad/pad use ego_predict skill pick or close; for a lever or articulated mechanism "
            "use open or close on the control entity itself, waiting via skill_wait until terminal and retrying "
            "once if postcondition.partial_warning is true."
        ),
        "check": "Terminal receipt confirms measurable handle/lever travel or activated control state.",
    },
    "vlm_or_observe_timeout": {
        "scope": SCOPE_GLOBAL,
        "kind": "recovery",
        "when": "An ego_candidates, ego_query, or scene observation call hits an HTTP timeout or empty response",
        "do": (
            "Stop polling the timed-out endpoint immediately; issue a single focused ego_observe with short "
            "object nouns and proceed with macro skills once target detections update."
        ),
        "check": "Target detection is refreshed on the next turn without repeating a timed-out query endpoint.",
    },
    "horizon_or_stall": {
        "scope": SCOPE_GLOBAL,
        "kind": "recovery",
        "when": "Motion aborts on per-skill budget or consumes a large share of a short step horizon",
        "do": (
            "Wait via skill_wait until active macros reach terminal state (never call body_stop/skill_stop mid-run); "
            "skip repeat look_around sweeps once objects appear and commit directly to macro pick, place, open, "
            "close, or navigate with arm omitted/'auto'."
        ),
        "check": "Active macros finish cleanly without premature stop and conserve remaining episode step budget.",
    },
    "zero_steps": {
        "scope": SCOPE_GLOBAL,
        "kind": "rule",
        "when": "Multiple observation or query turns elapse without issuing any physical robot command",
        "do": (
            "Commit to a verified ego_predict and skill_run (or bounded slow-path probe) as soon as one valid "
            "candidate target is identified instead of looping on read-only queries."
        ),
        "check": "Robot executes physical motion and produces measurable proprioceptive or scene feedback.",
    },
    "foreign_kit_interference": {
        "scope": SCOPE_GLOBAL,
        "kind": "trap",
        "when": "Multiple separate workstations or kits exist in the same room",
        "do": (
            "Select parts and fasteners strictly from the target workstation's own support surface and keep "
            "base paths and temporary staging clear of neighboring kits."
        ),
        "check": "Every chosen part and fastener rests on the target support surface with neighboring objects untouched.",
    },
    "alignment_tolerance_failure": {
        "scope": "SKILL:pick_place",
        "kind": "recovery",
        "when": "A placed part sits near its mating interface but fails lateral alignment tolerance",
        "do": (
            "Retract to a clear viewpoint, re-observe both the body and loose part independently, then re-pick "
            "and re-seat using registered interface features rather than assuming a single release aligned cleanly."
        ),
        "check": "Fresh multi-view observation confirms the mating holes are coaxial and laterally centered.",
    },
    "fastening_seat_failure": {
        "scope": "SKILL:pick_place",
        "kind": "recovery",
        "when": "Mated parts or fasteners sit near their socket or hole without full axial seating",
        "do": (
            "Apply bounded axial /ego/move-tcp-delta seating strokes before releasing donor hold, then retract and "
            "check /ego/color-blobs + /ego/pixel-to-3d elevation stays >0.06m above tabletop rather than dropped."
        ),
        "check": "Independent post-release observation confirms seated elevation with zero fall to tabletop.",
    },
    "placement_no_progress": {
        "scope": "SKILL:pick_place",
        "kind": "recovery",
        "when": "No required components have been placed onto the target body yet",
        "do": (
            "Observe the workspace cleanly, verify the stationary body frame first, then pick one unobstructed "
            "loose component and place it onto its matching interface before attempting subsequent parts."
        ),
        "check": "Fresh observation confirms the first loose component rests stably on the intended interface.",
    },
}


def _anonymized_diagnosis_payload(diagnosis: RoundDiagnosis, playbook: Playbook, rejected_prior: list[str]) -> dict[str, Any]:
    """Build a strictly task-name-free and seed-free digest for Reflector/Reviewer prompts."""
    triage_summary = []
    for idx, grp in enumerate(diagnosis.groups):
        triage_summary.append({
            "cluster": f"cluster_{idx}",
            "triage": grp.triage,
            "passed": grp.passed,
            "failed": grp.failed,
            "scopes": grp.scopes,
            "dominantFailureModes": [[m, c] for m, c in grp.dominant_failure_modes],
            "contrastNotes": grp.contrast_notes,
        })
    return {
        "validDev": diagnosis.valid_dev,
        "passedDev": diagnosis.passed_dev,
        "failedDev": diagnosis.failed_dev,
        "failureCounts": diagnosis.failure_counts,
        "triageClusters": triage_summary,
        "existingEntries": [
            {"id": e.id, "scope": e.scope, "kind": e.kind, "when": e.when, "do": e.do, "check": e.check, "status": e.status}
            for e in playbook.active_entries()
        ],
        "rejectedPriorSummaries": rejected_prior[-8:],
    }


def _llm_propose_and_review(
    diagnosis: RoundDiagnosis,
    playbook: Playbook,
    provider: Provider,
    max_edits: int,
    rejected_prior: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = _anonymized_diagnosis_payload(diagnosis, playbook, rejected_prior)
    refl_user = (
        "Propose up to "
        f"{max_edits} new or revised general playbook entries that directly fix the recurring failure modes.\n"
        "Constraints: when <= 180 chars, do <= 300 chars, check <= 180 chars; valid macro skills are ONLY "
        "pick, place, open, close, navigate, assemble_onto; zero task/benchmark/seed/coordinate mentions.\n"
        "Return JSON: {\"proposals\": [{\"scope\": \"GLOBAL|EMBODIMENT:<name>|SKILL:<name>\", "
        "\"kind\": \"rule|trap|recovery|postcondition\", \"when\": \"...\", \"do\": \"...\", "
        "\"check\": \"...\", \"corrects\": \"\", \"evidence\": [\"mode:...\"]}]}\n\n"
        f"Diagnostics:\n```json\n{json.dumps(payload, indent=1)[:24000]}\n```"
    )
    reply = provider.complete(REFLECTOR_SYSTEM, refl_user)
    parsed = _extract_json(reply.text)
    if not isinstance(parsed, dict):
        parsed = {}
    raw_props = parsed.get("proposals")
    if not isinstance(raw_props, list) or not raw_props:
        return [], []

    # Independent Reviewer pass verifies every proposal against raw failure counts & existing entries.
    rev_user = (
        "Audit each proposed entry against the diagnostics and existing playbook. "
        "Approve ONLY entries backed by observed failures, non-redundant, and 100% general.\n"
        "Return JSON: {\"approved\": [<0-based indices>], \"rejected\": [{\"index\": 0, \"reason\": \"...\"}]}\n\n"
        f"Diagnostics:\n```json\n{json.dumps(payload, indent=1)[:16000]}\n```\n\n"
        f"Proposals:\n```json\n{json.dumps(raw_props, indent=1)[:8000]}\n```"
    )
    rev_reply = provider.complete(REVIEWER_SYSTEM, rev_user)
    rev_parsed = _extract_json(rev_reply.text)
    if not isinstance(rev_parsed, dict):
        rev_parsed = {}
    raw_approved = rev_parsed.get("approved")
    if not isinstance(raw_approved, list):
        raw_approved = []
    # bool is an int subclass: ``[false]`` / ``[true]`` must never approve proposal 0 / 1.
    approved_idx = {i for i in raw_approved if isinstance(i, int) and not isinstance(i, bool)}
    raw_rejected = rev_parsed.get("rejected")
    rev_rejected = [dict(r) for r in raw_rejected if isinstance(r, dict)] if isinstance(raw_rejected, list) else []
    approved: list[dict[str, Any]] = []
    for i in range(len(raw_props)):
        if i not in approved_idx:
            continue
        cand = raw_props[i]
        if not _is_valid_proposal_dict(cand):
            rev_rejected.append({"index": i, "reason": "malformed_proposal_fields"})
            continue
        approved.append(cand)
    return approved, rev_rejected


def _is_valid_proposal_dict(raw: Any) -> bool:
    """Validate that a raw proposal is a dict with string text fields and an optional list ``evidence``."""
    if not isinstance(raw, dict):
        return False
    for key in ("scope", "kind", "id", "when", "do", "check", "corrects"):
        val = raw.get(key)
        if val is not None and not isinstance(val, str):
            return False
    ev = raw.get("evidence")
    if ev is not None and not isinstance(ev, list):
        return False
    return True


# Foundation global entries that already cover generic sandbox/timeout/completion remedies.
_FOUNDATION_COVERED_MODES: dict[str, str] = {
    "ptc_sandbox_error": "G-11",
    "vlm_or_observe_timeout": "G-12",
    "false_acceptance_finish": "G-18",
}


def _dominant_non_global_scope(matching_eps: list[Any], *, prefix: str) -> str | None:
    counts: dict[str, int] = {}
    for ep in matching_eps:
        for sc in getattr(ep, "scopes", ()) or ():
            if isinstance(sc, str) and sc.startswith(prefix):
                counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _deterministic_proposals(
    diagnosis: RoundDiagnosis,
    playbook: Playbook,
    max_edits: int,
    rejected_prior: list[str],
) -> list[dict[str, Any]]:
    ranked = sorted(diagnosis.failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    proposals: list[dict[str, Any]] = []
    prior_lower = {r.lower() for r in rejected_prior}
    active_global = [e for e in playbook.active_entries([SCOPE_GLOBAL]) if e.scope == SCOPE_GLOBAL]
    active_global_ids = {e.id for e in active_global}
    global_saturated = len(active_global) >= 10
    has_uncovered_mode = any(
        (m in _DETERMINISTIC_REMEDIES)
        and (_FOUNDATION_COVERED_MODES.get(m) not in active_global_ids)
        for m, _ in ranked
    )
    for mode, count in ranked:
        if len(proposals) >= max_edits:
            break
        tpl = _DETERMINISTIC_REMEDIES.get(mode)
        if tpl is None:
            continue
        # When GLOBAL already holds the dense foundation (>=10 entries), skip modes already
        # covered by G-11/G-12/G-18 whenever other failure modes exist so S2 stays focused.
        covered_id = _FOUNDATION_COVERED_MODES.get(mode)
        if global_saturated and covered_id in active_global_ids and has_uncovered_mode:
            continue
        # Pick an embodiment scope if all failing episodes share one specific non-global scope,
        # or narrow to the dominant failing embodiment when GLOBAL is already dense (>=10 entries).
        scope = tpl["scope"]
        matching_eps = [e for e in diagnosis.failing_episodes if e.failure_mode == mode]
        if scope == SCOPE_GLOBAL and matching_eps:
            emb_scopes = [
                {s for s in e.scopes if s.startswith("EMBODIMENT:")}
                for e in matching_eps
            ]
            common_emb = set.intersection(*emb_scopes) if emb_scopes else set()
            if len(common_emb) == 1 and mode in ("horizon_or_stall", "empty_grasp_or_drop"):
                scope = next(iter(common_emb))
            elif global_saturated:
                dom = _dominant_non_global_scope(matching_eps, prefix="EMBODIMENT:")
                if dom is None:
                    dom = _dominant_non_global_scope(matching_eps, prefix="SKILL:")
                if dom is not None:
                    scope = dom
        narrowed_sig = f"{mode}:{scope}:{tpl['kind']}".lower()
        base_sig = f"{mode}:{tpl['scope']}:{tpl['kind']}".lower()
        if narrowed_sig in prior_lower or base_sig in prior_lower:
            continue
        proposals.append({
            "scope": scope,
            "kind": tpl["kind"],
            "when": tpl["when"],
            "do": tpl["do"],
            "check": tpl["check"],
            "corrects": "",
            "evidence": [f"diag:{mode}({count})"],
        })
    return proposals


def propose_revisions(
    diagnosis: RoundDiagnosis,
    playbook: Playbook,
    *,
    provider: Provider | None = None,
    round_index: int = 0,
    max_edits: int | None = None,
    strict_lint: bool = True,
    global_token_budget: int = 1200,
    scoped_token_budget: int = 700,
    rejected_prior: list[str] | None = None,
    task_re: re.Pattern | None = None,
) -> ProposalBatch:
    """Run Reflector -> Reviewer -> Linter staging and return lint-clean probation entries."""
    budget = edit_budget_for_round(round_index) if max_edits is None else max(0, int(max_edits))
    prior = list(rejected_prior or ())
    rejected: list[dict[str, Any]] = []
    source = "deterministic_fallback"
    raw_candidates: list[dict[str, Any]] = []

    if provider is not None and diagnosis.failed_dev > 0 and budget > 0:
        try:
            raw_candidates, rev_rej = _llm_propose_and_review(diagnosis, playbook, provider, budget, prior)
            rejected.extend({"stage": "reviewer", **r} for r in rev_rej if isinstance(r, dict))
            source = "llm_reflector_reviewer"
        except (ProviderError, ValueError, KeyError, TypeError, AttributeError) as exc:
            rejected.append({"stage": "reflector_error", "reason": str(exc)[:200]})
            raw_candidates = []

    if not raw_candidates and diagnosis.failed_dev > 0 and budget > 0:
        raw_candidates = _deterministic_proposals(diagnosis, playbook, budget, prior)
        source = "deterministic_fallback"

    def _stage_candidates(candidates: list[dict[str, Any]]) -> tuple[Playbook, list[PlaybookEntry]]:
        cur_staged = playbook.clone()
        cur_accepted: list[PlaybookEntry] = []
        for raw in candidates:
            if len(cur_accepted) >= budget:
                break
            if not _is_valid_proposal_dict(raw):
                rejected.append({"stage": "malformed_proposal", "reason": "invalid proposal structure or field types"})
                continue
            scope = str(raw.get("scope") or SCOPE_GLOBAL).strip()
            kind = str(raw.get("kind") or "rule").strip().lower()
            eid = str(raw.get("id") or "").strip() or cur_staged.next_id(scope)
            raw_ev = raw.get("evidence")
            ev_list = (
                [str(ev) for ev in raw_ev if ev is not None and not isinstance(ev, (dict, list, bool))]
                if isinstance(raw_ev, list)
                else []
            )
            entry = PlaybookEntry(
                id=eid,
                scope=scope,
                kind=kind,
                when=str(raw.get("when") or "").strip(),
                do=str(raw.get("do") or "").strip(),
                check=str(raw.get("check") or "").strip(),
                corrects=str(raw.get("corrects") or "").strip(),
                status="probation",
                evidence=ev_list,
            )
            # Entry-level lint + dedup against staged playbook.
            e_viols: list[LintViolation] = lint_entry(entry, task_re=task_re)
            if not e_viols:
                for existing in cur_staged.active_entries([entry.scope]):
                    if existing.id != entry.id and overlap_ratio(entry.content_text(), existing.content_text()) >= 0.80:
                        e_viols.append(LintViolation(entry.id, "near_duplicate", f"overlaps existing {existing.id}"))
                        break
            if e_viols and strict_lint:
                rejected.append({
                    "stage": "linter",
                    "id": entry.id,
                    "violations": [dataclasses.asdict(v) for v in e_viols],
                })
                continue

            trial = cur_staged.clone()
            trial.upsert(entry)
            pb_viols = lint_playbook(
                trial,
                global_token_budget=global_token_budget,
                scoped_token_budget=scoped_token_budget,
                previous=playbook,
                task_re=task_re,
            )
            if pb_viols and strict_lint:
                rejected.append({
                    "stage": "playbook_linter",
                    "id": entry.id,
                    "violations": [dataclasses.asdict(v) for v in pb_viols],
                })
                continue

            cur_staged = trial
            cur_accepted.append(entry)
        return cur_staged, cur_accepted

    _, accepted = _stage_candidates(raw_candidates)
    if not accepted and source == "llm_reflector_reviewer" and diagnosis.failed_dev > 0 and budget > 0:
        fallback_candidates = _deterministic_proposals(diagnosis, playbook, budget, prior)
        _, accepted = _stage_candidates(fallback_candidates)
        if accepted:
            source = "deterministic_fallback"

    return ProposalBatch(accepted=accepted, rejected=rejected, source=source, edit_budget=budget)


# Purely general stage templates mapped by normalized action family (zero task/seed hardcoding).
_STAGE_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "observe": (
        "Observe workspace and localize task-relevant objects",
        "any_free_arm",
        "Target entity is localized with consistent 3D extent and support relation",
    ),
    "navigate": (
        "Position mobile base facing target surface with clear standoff",
        "any_free_arm",
        "Target lies comfortably inside horizontal arm reach with clear obstacle margin",
    ),
    "open": (
        "Grasp or engage handle and actuate enclosing door or drawer open",
        "empty_gripper",
        "Fresh observation shows measurable door or drawer displacement and interior visibility",
    ),
    "pick": (
        "Approach target cleanly, close gripper, and lift clear of support",
        "closer_free_arm",
        "Proprioceptive holding remains true after initial upward lift",
    ),
    "handover": (
        "Transfer held object by calling macro pick on the held entity with the opposite free receiving arm",
        "opposite_free_arm",
        "Opposite receiving arm confirms holding after terminal macro pick transfer",
    ),
    "place": (
        "Transport payload to unobstructed destination and release cleanly",
        "active_holding_arm",
        "Gripper is empty and object rests stably on or inside target support",
    ),
    "mate": (
        "Align mating interfaces coaxially at shared staging pose before engaging",
        "dual_coordinated",
        "Fresh multi-view observation confirms seated coaxial alignment without drop",
    ),
    "close": (
        "Clear swing arc and push or pull articulated door or drawer closed",
        "empty_gripper",
        "Fresh observation confirms door or drawer returned to closed state",
    ),
    "press": (
        "Actuate pure button or pad via macro pick or close (or lever via open or close) on the control entity",
        "empty_gripper",
        "Terminal macro receipt confirms measurable control displacement or activated control state",
    ),
    "push": (
        "Slide or push target object cleanly to requested destination zone without actuating nearby controls",
        "closer_free_arm",
        "Target rests in requested destination zone with gripper clear",
    ),
    "slow_path": (
        "Localize unsegmented targets via /ego/color-blobs + /ego/pixel-to-3d and step bounded /ego/move-tcp-delta",
        "active_holding_arm",
        "Atomic POST returns ok with measured 3D progress excluding robot links",
    ),
    "verify": (
        "Retract gripper clear and re-observe to confirm all physical goal postconditions",
        "any_free_arm",
        "Post-motion observation independently confirms final physical goal state",
    ),
}



def _dedup_consecutive(items: list[str]) -> list[str]:
    out: list[str] = []
    for x in items:
        if not out or out[-1] != x:
            out.append(x)
    return out


def _build_stages(
    families: list[str],
    operators: set[str] | list[str] | tuple[str, ...] = (),
) -> list[WorkflowStage]:
    ops = {str(op).strip().lower() for op in (operators or ()) if str(op).strip()}
    is_compound_enclosure = bool(
        (ops & {"open_enclosure", "open_first"})
        and "inside" in ops
        and (ops & {"close_enclosure", "close_after"})
    )
    is_multi_obj = bool(ops & {"multi_object", "put_both"})
    has_vertical_rank = "vertical_rank" in ops
    has_compartment = "compartment_region" in ops

    seq = _dedup_consecutive(families)
    if is_compound_enclosure:
        # Enforce strict open -> pick -> place -> close ordering for compound enclosure workflows.
        seq = ["observe", "open", "pick", "place", "close", "verify"]
    else:
        if not seq or seq[0] != "observe":
            seq = ["observe", *seq]
        if seq[-1] != "verify":
            seq.append("verify")

    stages: list[WorkflowStage] = []
    has_compound = is_compound_enclosure or is_multi_obj or has_vertical_rank or has_compartment
    for fam in seq:
        goal, arm_pol, post = _STAGE_TEMPLATES.get(fam, _STAGE_TEMPLATES["verify"])
        if fam == "observe":
            if has_vertical_rank:
                goal = "Bind ranked drawer/shelf via spatialContext vertical=top/middle/bottom & z"
                post = "Rank bound"
            elif has_compound:
                goal = "Locate targets & dest via ego_state()/ego_candidates()"
                post = "Tracks localized"
        elif fam == "open" and is_compound_enclosure:
            goal = "Open enclosure FIRST before pick/place; verify opened"
            post = "Opened"
        elif fam == "pick":
            if is_multi_obj:
                goal = "Pick+lift item 1 first (grasp_height_frac)"
                post = "Item 1 holding true"
            elif is_compound_enclosure:
                goal = "Pick target (grasp_height_frac); lift post_grasp_lift_m"
                post = "Holding"
        elif fam == "place":
            if is_compound_enclosure and has_compartment:
                goal = "place(into=True, alignTo=<side>) INSIDE open cavity half (never roof/divider)"
                post = "holding_after==false & inside"
            elif is_compound_enclosure:
                goal = "place(into=True) INSIDE open cavity (never roof/top)"
                post = "holding_after==false & inside"
            elif is_multi_obj and has_compartment:
                goal = "Place+verify item 1 via place(into=True, alignTo=<side>), re-observe ego_state()/ego_candidates(), then item 2"
                post = "Both inside target half; holding_after==false"
            elif is_multi_obj:
                goal = "Place+verify item 1, re-observe ego_state()/ego_candidates(), then pick+place item 2"
                post = "Both settled; holding_after==false"
            elif has_compartment:
                goal = "place(into=True, alignTo=<side>) into target half (not divider)"
                post = "holding_after==false & inside target half"
        elif fam == "close" and is_compound_enclosure:
            goal = "Close enclosure & verify"
            post = "Closed"
        elif fam == "verify":
            if is_multi_obj:
                goal = "Verify BOTH items settled on/in dest & holding_after==false before stop"
                post = "Both confirmed"
            elif is_compound_enclosure:
                goal = "Wait terminal; check holding_after==false & closed"
                post = "Confirmed"
        stages.append(WorkflowStage(goal=goal, arm_policy=arm_pol, action_family=fam, postcondition=post))
    return stages



def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


# Concise <=120-char stage/lesson refinements mapped by observable receipt failure mode.
_TRACE_DIAGNOSTIC_MODES = frozenset({"wrong_peer_picked", "grasp_missed", "drawer_pull_stall"})
_TRACE_PICK_OK_RE = re.compile(
    r"(?:pick:succeeded|\"skill\"\s*:\s*\"pick\"[^\n]{0,160}\"succeeded\"|skill=pick[^\n]{0,80}succeeded)",
    re.I,
)
_TRACE_PLACE_OK_RE = re.compile(
    r"(?:place:succeeded|\"skill\"\s*:\s*\"place\"[^\n]{0,160}\"succeeded\"|skill=place[^\n]{0,80}succeeded)",
    re.I,
)
_TRACE_GRASP_MISS_RE = re.compile(
    r"(?:grasp_missed|empty.?grasp|grasp.?miss|not holding|gripper empty|failed to grasp|"
    r"lifted_dz_m\s*=\s*0(?:\.0+)?|pick:failed|\"skill\"\s*:\s*\"pick\"[^\n]{0,160}\"failed\")",
    re.I,
)
_TRACE_DRAWER_STALL_RE = re.compile(
    r"(?:drawer_pull_stall|handle did not slide|did not slide|drawer[^\n]{0,60}(?:stall|fail|closed|0\.0)|"
    r"open:failed|\"skill\"\s*:\s*\"open\"[^\n]{0,160}\"(?:failed|stalled)\")",
    re.I,
)
_TRACE_ROLLOUT_OR_OUTSIDE_RE = re.compile(
    r"\b(?:rolled_out|release_outside_support|outside_support|not_supported_by|rim_overhang)\b",
    re.I,
)

_MODE_STAGE_HINTS: dict[str, tuple[str, str, str]] = {
    "wrong_peer_picked": (
        "observe",
        "Verified via spatialContext elevated=/inside=/between=/on= & ego_inspect()",
        "Wrong peer picked: verify spatialContext elevated=/inside=/between=/on= & ego_inspect() visual traits before pick",
    ),
    "grasp_missed": (
        "pick",
        "Lowered grasp_height_frac secures body; holding confirmed",
        "Grasp missed: lower grasp_height_frac slightly, re-observe & grasp whole body",
    ),
    "drawer_pull_stall": (
        "open",
        "vertical=top/middle/bottom z verified; opened",
        "Drawer pull stall: verify vertical=top/middle/bottom z rank before open & re-aim handle",
    ),
    "wrong_referent": (
        "observe",
        "Target referent uniquely satisfies spatial operator among same-category peers",
        "Verify spatial operator against live anchors; re-observe if two same-category peers tie",
    ),
    "edge_mask_only": (
        "pick",
        "Whole-body grasp succeeds without slipping off a thin rim sliver",
        "Prefer whole-body vessel mask over edge slivers; re-observe full container before picking",
    ),
    "release_outside_support": (
        "place",
        "Carried footprint lies inside destination support rim and is supported-by destination",
        "Center carried bottom inside destination rim and clear release_height_margin_m before opening",
    ),
    "enclosure_closed": (
        "open",
        "Closed sliding or hinged front displaced open before interior pick or place",
        "Actuate closed enclosure front open along measured normal before accessing interior",
    ),
    "empty_grasp_or_drop": (
        "pick",
        "Holding remains true after post_grasp_lift_m without empty closure or slip",
        "Adjust grasp_height_frac and approach_clearance_m on whole body; verify holding after lift",
    ),
    "horizon_or_stall": (
        "verify",
        "Macro completes cleanly; change grasp site or clearance instead of repeating stalled calls",
        "Avoid repeating stalled identical grasp; adjust grasp site or approach_clearance_m",
    ),
    "incomplete_execution": (
        "verify",
        "Task goal state and holding_after==false verified before finishing; act promptly without extra scans",
        "Act decisively from ego_state()/ego_candidates() 3D poses; verify holding_after==false & goal before finish",
    ),
    "vlm_or_observe_timeout": (
        "observe",
        "Reuse cached ego_state()/ego_candidates() tracks without repeated slow observe loops",
        "Avoid redundant ego_observe() calls; reuse ego_state()/ego_candidates() poses and act within 3-4 turns",
    ),
    "transport_timeout": (
        "verify",
        "Wait terminal on active skill cleanly and recover once on transient timeout",
        "Keep skill calls compact; wait terminal and retry once on transient transport timeout without extra scans",
    ),
    "ptc_sandbox_error": (
        "observe",
        "Each run_code wrapped in { ... } block scope with zero top-level const/let/return",
        "Wrap every run_code in { ... } block scope; use ego_state()/ego_candidates() directly without decoders",
    ),
    "zero_steps": (
        "observe",
        "Bind target and issue first physical pick/open/press macro within 3 turns",
        "Never stall in inspection loops; bind target from ego_state()/ego_candidates() and issue pick/open/press early",
    ),
    "false_acceptance_finish": (
        "verify",
        "Confirm holding_after==false and target stably on or inside destination before finish",
        "Never finish early; confirm holding_after==false and observed on_target/support state after terminal place",
    ),
    "articulation_no_progress": (
        "open",
        "Control or enclosure front shows observed displacement along measured normal",
        "Re-aim on attached handle or knob directly (not body) and confirm observed displacement after actuation",
    ),
    "repeated_identical_failure": (
        "pick",
        "Grasp succeeds after adjusting grasp_height_frac or approach_clearance_m on retry",
        "Never repeat an identical failed grasp; re-observe once and adjust approach_clearance_m or grasp site",
    ),
}


def _mine_episode_diagnostic_mode(ep: Any, round_dir: Path | None) -> str:
    """Refine a failing episode's failure mode directly from deployable receipts and trace logs.

    Inspects ``ep.skill_outcomes``, ``ep.recent_failures``, and optional on-disk ``eval.json``,
    ``logs/dsh.jsonl``, and ``logs/ego.log`` (strictly coordinate-free, zero privileged reads).
    """
    raw_mode = str(getattr(ep, "failure_mode", "") or "incomplete_execution").strip()
    if raw_mode in _TRACE_DIAGNOSTIC_MODES:
        return raw_mode
    if bool(getattr(ep, "success", False)):
        return "success"

    outcomes = dict(getattr(ep, "skill_outcomes", None) or {})
    pick_ok = int(outcomes.get("pick:succeeded", 0) or 0) >= 1
    place_ok = int(outcomes.get("place:succeeded", 0) or 0) >= 1
    pick_fail = int(outcomes.get("pick:failed", 0) or 0) >= 1
    open_fail = int(outcomes.get("open:failed", 0) or 0) >= 1

    recent_blob = " ".join(
        f"{f.get('skill', '')} {f.get('state', '')} {f.get('message', '')}"
        for f in (getattr(ep, "recent_failures", None) or ())
        if isinstance(f, dict)
    )
    trace_grasp_miss = False
    trace_drawer_stall = False
    trace_rollout = bool(_TRACE_ROLLOUT_OR_OUTSIDE_RE.search(recent_blob))
    eval_failed = True

    run_name = str(getattr(ep, "run", "") or "").strip()
    ep_dir = (round_dir / run_name) if (round_dir is not None and run_name and (round_dir / run_name).is_dir()) else None
    if ep_dir is not None:
        ev = _read_json_dict(ep_dir / "eval.json")
        if ev and ev.get("success") is True:
            eval_failed = False
        log_chunks: list[str] = []
        for rel in (Path("logs") / "dsh.jsonl", Path("dsh.jsonl"), Path("logs") / "ego.log", Path("ego.log")):
            lp = ep_dir / rel
            if lp.is_file():
                try:
                    log_chunks.append(lp.read_text(encoding="utf-8", errors="replace")[-24000:])
                except OSError:
                    continue
        if log_chunks:
            blob = "\n".join(log_chunks)
            if _TRACE_PICK_OK_RE.search(blob):
                pick_ok = True
            if _TRACE_PLACE_OK_RE.search(blob):
                place_ok = True
            if _TRACE_GRASP_MISS_RE.search(blob):
                trace_grasp_miss = True
            if _TRACE_DRAWER_STALL_RE.search(blob):
                trace_drawer_stall = True
            if _TRACE_ROLLOUT_OR_OUTSIDE_RE.search(blob):
                trace_rollout = True

    if not eval_failed:
        return "success"

    ep_ops = extract_relation_operators(str(getattr(ep, "lang", "") or getattr(ep, "instruction_text", "") or ""))
    # Preserve explicit receipt modes that already carry specific remedies (except wrong_referent with pick+place ok).
    preserved_specific = {
        "edge_mask_only", "release_outside_support", "transport_timeout",
        "ptc_sandbox_error", "vlm_or_observe_timeout", "zero_steps", "repeated_identical_failure",
    }
    if raw_mode in preserved_specific:
        return raw_mode

    # 1. Both pick & place succeeded yet eval.success == False -> wrong peer picked!
    if pick_ok and place_ok and not trace_rollout:
        return "wrong_peer_picked"

    # 2. Drawer / vertical-rank stall during open
    if (ep_ops & {"drawer", "vertical_rank"}) and (
        trace_drawer_stall or open_fail or raw_mode in ("articulation_no_progress", "enclosure_closed")
    ):
        return "drawer_pull_stall"

    # 3. Grasp miss from receipts or execution logs
    if (trace_grasp_miss or pick_fail) and raw_mode in (
        "incomplete_execution", "empty_grasp_or_drop", "horizon_or_stall", "false_acceptance_finish"
    ):
        return "grasp_missed"

    return raw_mode


def _mode_card_proposal(mode: str) -> tuple[dict[str, float], list[str], list[str], list[str]]:
    """Map an observable failure mode to ``(param_targets, families, verbs, roles)``."""
    if mode == "wrong_peer_picked":
        return (
            {},
            ["observe", "pick", "place", "verify"],
            ["pick", "place"],
            ["graspable", "support_surface", "container"],
        )
    if mode == "grasp_missed":
        return (
            {"grasp_height_frac": 0.40, "approach_clearance_m": 0.06},
            ["observe", "pick", "place", "verify"],
            ["pick", "place"],
            ["graspable", "support_surface"],
        )
    if mode == "drawer_pull_stall":
        return (
            {"articulation_step_m": 0.12},
            ["observe", "open", "pick", "place", "verify"],
            ["open", "pick", "place"],
            ["sliding_part", "articulated_enclosure", "container"],
        )
    if mode == "wrong_referent":
        return (
            {"approach_clearance_m": 0.095},
            ["observe", "pick", "place", "verify"],
            ["pick", "place"],
            ["graspable", "support_surface", "container"],
        )
    if mode == "edge_mask_only":
        return (
            {"grasp_height_frac": 0.42, "approach_clearance_m": 0.06},
            ["observe", "pick", "place", "verify"],
            ["pick", "place"],
            ["graspable", "container", "support_surface"],
        )
    if mode == "release_outside_support":
        return (
            {"release_height_margin_m": 0.012, "post_place_retract_m": 0.24},
            ["pick", "place", "verify"],
            ["pick", "place"],
            ["graspable", "support_surface", "container"],
        )
    if mode == "enclosure_closed":
        return (
            {"articulation_step_m": 0.12},
            ["open", "pick", "place", "verify"],
            ["open", "pick", "place"],
            ["articulated_enclosure", "hinged_panel", "sliding_part", "container"],
        )
    if mode == "false_acceptance_finish":
        return (
            {"post_place_retract_m": 0.32, "release_height_margin_m": 0.012, "axial_seating_step_m": 0.022},
            ["pick", "place", "verify"],
            ["pick", "place", "mate"],
            ["graspable", "container", "support_surface"],
        )
    if mode == "empty_grasp_or_drop":
        return (
            {"grasp_height_frac": 0.40, "approach_clearance_m": 0.06, "post_grasp_lift_m": 0.16},
            ["pick", "place"],
            ["pick", "place", "handover"],
            ["graspable", "support_surface"],
        )
    if mode == "articulation_no_progress":
        return (
            {"articulation_step_m": 0.12, "standoff_distance_m": 0.50, "approach_clearance_m": 0.06},
            ["open", "press"],
            ["open", "close", "press"],
            ["articulated_enclosure", "hinged_panel", "sliding_part", "control_actuator"],
        )
    if mode in ("horizon_or_stall", "transport_timeout", "vlm_or_observe_timeout"):
        return (
            {"standoff_distance_m": 0.52, "approach_clearance_m": 0.10},
            ["navigate", "pick", "place"],
            ["navigate", "pick", "place"],
            ["graspable", "support_surface"],
        )
    if mode in ("alignment_tolerance_failure", "fastening_seat_failure"):
        return (
            {"axial_seating_step_m": 0.024, "release_height_margin_m": 0.012, "approach_clearance_m": 0.09},
            ["pick", "mate"],
            ["mate", "place", "pick"],
            ["fastener", "graspable"],
        )
    return (
        {"post_grasp_lift_m": 0.15, "post_place_retract_m": 0.31, "release_height_margin_m": 0.015},
        ["pick", "place"],
        ["pick", "place"],
        ["graspable", "container", "support_surface"],
    )


def synthesize_zero_demo_card_updates(
    diagnosis: RoundDiagnosis,
    existing_cards: list[WorkflowCard],
    *,
    iteration: int | None = None,
    task_re: Any = None,
    max_updates: int = 4,
    rejected_prior: list[str] | None = None,
    allow_stage_edits: bool = False,
    skip_incomplete: bool = False,
    out_signatures: list[str] | None = None,
) -> list[tuple[WorkflowCard, dict[str, float]]]:
    """Synthesize or refine Stage B card families strictly from Dev failure modes.

    Groups failing Dev episodes by observed failure mode, matches each mode to the highest-overlap
    eligible card family (weighting operators, verbs, roles, and embodiment), and applies either a
    bounded ``alpha_k`` trust-radius parameter update or a concise <=120-char stage/lesson edit
    while skipping signatures already present in ``rejected_prior``.
    """
    if not diagnosis.failing_episodes or max_updates <= 0:
        return []

    round_dir_str = str(getattr(diagnosis, "round_dir", "") or "").strip()
    round_dir = Path(round_dir_str) if (round_dir_str and Path(round_dir_str).is_dir()) else None
    has_intent_scoped = any(bool(c.intent_terms) for c in existing_cards if c.status != "retired")

    # Cluster failing Dev episodes by operator family (plus exact task intent_terms for Track A cards)
    # and round-robin across distinct families so one rehearsal pass upgrades all failing targets.
    by_family: dict[str, dict[tuple[str, tuple[str, ...]], list[Any]]] = {}
    for ep in diagnosis.failing_episodes:
        mode = _mine_episode_diagnostic_mode(ep, round_dir)
        if skip_incomplete and mode == "incomplete_execution":
            continue
        fam = classify_operator_family(ep.instruction_text, ep.scopes)
        intent_key = extract_intent_terms(ep.lang or ep.instruction_text) if has_intent_scoped else ()
        by_family.setdefault(fam, {}).setdefault((mode, intent_key), []).append(ep)

    family_queues: dict[str, list[tuple[tuple[str, tuple[str, ...]], list[Any]]]] = {}
    for fam, mode_map in by_family.items():
        family_queues[fam] = sorted(mode_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    ordered_families = sorted(
        family_queues,
        key=lambda fam: (-sum(len(eps) for _, eps in family_queues[fam]), fam),
    )
    ordered_clusters: list[tuple[tuple[str, tuple[str, ...]], list[Any]]] = []
    while ordered_families:
        next_families: list[str] = []
        for fam in ordered_families:
            q = family_queues[fam]
            if q:
                ordered_clusters.append(q.pop(0))
            if q:
                next_families.append(fam)
        ordered_families = next_families

    if not ordered_clusters:
        return []

    prior_set = {str(r).strip().lower() for r in (rejected_prior or ()) if str(r).strip()}
    updates: list[tuple[WorkflowCard, dict[str, float]]] = []
    used_ids: set[str] = {c.card_id for c in existing_cards}
    revised_ids: set[str] = set()

    for (mode, intent_key), mode_eps in ordered_clusters:
        if len(updates) >= max_updates:
            break
        param_targets, families, default_verbs, default_roles = _mode_card_proposal(mode)

        ep_verbs: set[str] = set()
        ep_roles: set[str] = set()
        ep_ops: set[str] = set()
        ep_intent: set[str] = set(intent_key)
        scopes_union: list[str] = []
        for ep in mode_eps:
            v_ep, r_ep, o_ep = extract_semantic_tokens(ep.instruction_text)
            ep_verbs.update(v_ep)
            ep_roles.update(r_ep)
            ep_ops.update(o_ep)
            if not ep_intent:
                ep_intent.update(extract_intent_terms(ep.lang or ep.instruction_text))
            for sc in ep.scopes:
                if sc not in scopes_union:
                    scopes_union.append(sc)
        emb_tags = sorted(embodiment_tags_from_scopes(scopes_union)) or ["tabletop"]
        query_verbs = ep_verbs or set(default_verbs)
        query_roles = ep_roles or set(default_roles)
        fallback_verbs = set(default_verbs)
        ep_cf = compound_operator_features(ep_ops)
        is_trace_diag = mode in _TRACE_DIAGNOSTIC_MODES

        scored_existing: list[tuple[float, str, WorkflowCard]] = []
        compatible_exists = False
        for card in existing_cards:
            if card.status == "retired":
                continue
            c_verbs = set(card.action_verbs)
            c_ops = set(card.operators)
            op_inter = len(ep_ops & c_ops) if (ep_ops and c_ops) else 0
            if not (c_verbs & query_verbs) and not (c_verbs & fallback_verbs) and op_inter == 0:
                continue
            intent_bonus = 0.0
            if card.intent_terms:
                c_intent = set(card.intent_terms)
                if ep_intent:
                    intent_jaccard = len(ep_intent & c_intent) / float(max(1, len(ep_intent | c_intent)))
                    if intent_jaccard < 0.4:
                        # Never mutate an unrelated Track A task-intent card.
                        continue
                    if intent_jaccard >= 0.5:
                        intent_bonus = 3.5 * intent_jaccard + (1.0 if ep_intent == c_intent else 0.0)
                else:
                    continue
            compatible_exists = True
            if card.card_id in revised_ids:
                continue
            has_param_hit = bool(set(card.params) & set(param_targets))
            has_stage_hit = (allow_stage_edits or is_trace_diag) and (mode in _MODE_STAGE_HINTS)
            if not has_param_hit and not has_stage_hit:
                continue
            v_ov = len(c_verbs & query_verbs) / float(max(1, len(c_verbs)))
            if v_ov == 0.0:
                v_ov = 0.5 * (len(c_verbs & fallback_verbs) / float(max(1, len(c_verbs))))
            r_ov = len(set(card.object_roles) & query_roles) / float(max(1, len(card.object_roles)))
            e_set = set(card.embodiment_tags)
            e_ov = len(set(emb_tags) & e_set) / float(max(1, len(e_set))) if e_set else 0.5
            op_ov = (3.0 * op_inter / float(len(ep_ops | c_ops))) if op_inter > 0 else 0.0
            c_cf = compound_operator_features(c_ops)
            cf_bonus = 0.0
            if ep_cf:
                cf_inter = len(ep_cf & c_cf)
                cf_missing = len(ep_cf - c_cf)
                cf_bonus = 1.8 * cf_inter - 1.2 * (cf_missing / float(len(ep_cf)))
            elif c_cf:
                cf_bonus = -0.45 * len(c_cf)
            scored_existing.append((-(2.0 * v_ov + 1.5 * r_ov + 1.0 * e_ov + op_ov + cf_bonus + intent_bonus), card.card_id, card))

        scored_existing.sort(key=lambda item: (item[0], item[1]))
        matched_revision = False
        for _neg_score, _cid, card in scored_existing:
            applicable = {k: v for k, v in param_targets.items() if k in card.params}
            diag_sig = f"card:{card.card_id}:{mode}:diag".lower()
            param_sig = f"card:{card.card_id}:{mode}:params".lower()
            hint_sig = f"card:{card.card_id}:{mode}:hint".lower()

            # Trace-mined concrete diagnostic modes apply sharp diagnostic lesson + bounded param tweak directly.
            if is_trace_diag and mode in _MODE_STAGE_HINTS and diag_sig not in prior_set:
                fam, post_txt, lesson_txt = _MODE_STAGE_HINTS[mode]
                revised = merge_card_revision(
                    card,
                    proposed_params=applicable or None,
                    stage_postconditions={fam: post_txt},
                    add_lessons=[lesson_txt],
                    prioritize_lessons=True,
                    iteration=iteration,
                )
                if (
                    card_signature(revised) != card_signature(card)
                    and not lint_workflow_card(revised, task_re=task_re)
                    and approx_tokens(revised.render_compact_block()) <= 320
                ):
                    updates.append((revised, applicable))
                    if out_signatures is not None:
                        out_signatures.append(f"card:{card.card_id}:{mode}:diag")
                    revised_ids.add(card.card_id)
                    matched_revision = True
                    break

            # Try 1: bounded numeric trust-radius update unless already rejected for this (card, mode)
            if applicable and param_sig not in prior_set:
                revised = merge_card_revision(card, proposed_params=applicable, iteration=iteration)
                if card_signature(revised) != card_signature(card) and not lint_workflow_card(revised, task_re=task_re):
                    updates.append((revised, applicable))
                    if out_signatures is not None:
                        out_signatures.append(f"card:{card.card_id}:{mode}:params")
                    revised_ids.add(card.card_id)
                    matched_revision = True
                    break

            # Try 2 (or when param update was rejected / saturated): concise <=120-char stage/lesson edit
            if allow_stage_edits and mode in _MODE_STAGE_HINTS and hint_sig not in prior_set:
                fam, post_txt, lesson_txt = _MODE_STAGE_HINTS[mode]
                revised = merge_card_revision(
                    card,
                    stage_postconditions={fam: post_txt},
                    add_lessons=[lesson_txt],
                    prioritize_lessons=True,
                    iteration=iteration,
                )
                if card_signature(revised) != card_signature(card) and not lint_workflow_card(revised, task_re=task_re):
                    updates.append((revised, {}))
                    if out_signatures is not None:
                        out_signatures.append(f"card:{card.card_id}:{mode}:hint")
                    revised_ids.add(card.card_id)
                    matched_revision = True
                    break
        if matched_revision or compatible_exists:
            continue

        op_list = sorted(ep_ops)
        stages = _build_stages(families, operators=op_list)
        lessons = operator_workflow_lessons(op_list)
        new_intent = tuple(sorted(ep_intent)) if has_intent_scoped else ()
        cid = make_card_id(
            default_verbs, default_roles, stages, operators=op_list, intent_terms=new_intent, source="zero_demo"
        )
        if cid in used_ids:
            continue
        base_card = WorkflowCard(
            card_id=cid,
            action_verbs=default_verbs,
            object_roles=default_roles,
            operators=op_list,
            embodiment_tags=emb_tags,
            stages=stages,
            params=default_relative_params(),
            lessons=lessons,
            intent_terms=new_intent,
            status="probation",
            source="zero_demo",
        )
        revised = merge_card_revision(base_card, proposed_params=param_targets, iteration=iteration)
        if not lint_workflow_card(revised, task_re=task_re):
            updates.append((revised, param_targets))
            used_ids.add(cid)
            revised_ids.add(cid)

    return updates


def synthesize_zero_demo_card_update(
    diagnosis: RoundDiagnosis,
    existing_cards: list[WorkflowCard],
    *,
    iteration: int | None = None,
    task_re: Any = None,
) -> tuple[WorkflowCard | None, dict[str, float]]:
    """Single-card convenience wrapper around :func:`synthesize_zero_demo_card_updates`."""
    updates = synthesize_zero_demo_card_updates(
        diagnosis, existing_cards, iteration=iteration, task_re=task_re, max_updates=1,
    )
    return updates[0] if updates else (None, {})
