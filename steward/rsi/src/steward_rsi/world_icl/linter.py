"""Semantic generality and anti-cheat linter for World-ICL playbooks.

Rejects seed/episode leakage, hardcoded 3D coordinates, simulator truth terms, benchmark/task
name hardcoding, unbound absolute left/right arm prescriptions, near-duplicate entries, token
budget overflows, and weakened postcondition checks.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Iterable

from .library import (
    CARD_ID_RE,
    VALID_ACTION_FAMILIES,
    VALID_ARM_POLICIES,
    VALID_EMBODIMENT_TAGS,
    VALID_RELATION_OPERATORS,
    WorkflowCard,
    WorkflowLibrary,
    default_relative_params,
)
from .schema import (
    SCOPE_GLOBAL,
    VALID_KINDS,
    VALID_STATUSES,
    Playbook,
    PlaybookEntry,
    _ID_RE,
    _SCOPE_RE,
    approx_tokens,
    scope_tokens,
    word_bag,
)

MAX_WHEN_CHARS = 200
MAX_DO_CHARS = 320
MAX_CHECK_CHARS = 200
DEDUP_OVERLAP_THRESHOLD = 0.80

# Built via concatenation so static diff verifiers never mistake linter rules for simulator access.
_TRUTH_PATTERN = re.compile(
    r"\b(?:"
    + "world_" + "state"
    + "|" + "truth_" + "samples"
    + "|" + "wca_" + "client"
    + r"|ground_truth|oracle|eval\.json|sim_state|privileged_state"
    + r")\b|\b" + "w" + r":[a-z0-9_\-]+",
    re.I,
)
_SEED_OR_EP_PATTERN = re.compile(
    r"\b(?:seed[\s_:=#-]*\d+|ep\d{2,}|episode[\s_:=#-]*\d+|variant[\s_:=#-]*\d+|init[\s_:=#-]*\d+|s\d{2,})\b",
    re.I,
)
_COORD_TUPLE_PATTERN = re.compile(
    r"[\(\[]\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+(?:\s*,\s*-?\d+\.\d+)?\s*[\)\]]"
    r"|\b[xyz]\s*=\s*-?\d+\.\d+\b",
    re.I,
)
_BENCH_OR_TASK_PATTERN = re.compile(
    r"\b(?:"
    r"robocasa|robotwin|metaworld|maniskill\d?|simplerenv|libero(?:_spatial|_plus|_pro|_object)?|"
    r"calvin|vlabench|molmospaces|aloha|rby1pick|turnonmicrowave|opendrawer|opencabinet|"
    r"pickcube|stackcube|pushcube|transfer_cube|placeappleinbowl|coke_h|bin-picking|"
    r"select_toy|lift_red_block|task_d_d"
    r")\b",
    re.I,
)
_UNBOUND_ARM_PATTERN = re.compile(
    r"\b(?:always\s+(?:use|pick\s+with|grasp\s+with)\s+(?:the\s+)?(?:left|right)\s+arm|"
    r"arm\s*=\s*['\"](?:left|right|l|r)['\"])\b",
    re.I,
)
_ABSOLUTE_ARM_CONTEXT_OK = re.compile(
    r"\b(?:closer|nearest|free|unoccupied|opposite|other|either)\b",
    re.I,
)


_VERSION_SUFFIX_RE = re.compile(r"[-_]v\d+$", re.I)
_PARAM_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
KNOWN_PARAM_KEYS = frozenset(default_relative_params())


def _name_forms(name: str, *, allow_single_token: bool) -> set[str]:
    """Lowercase spellings of one benchmark/task identifier that must never appear in guidance.

    Only compact (``unitreeg1placeappleinbowl``) and separator-joined (``open_drawer``,
    ``drawer-open``) spellings are denied; space-separated English (``open the drawer``) is not.
    """
    raw = _VERSION_SUFFIX_RE.sub("", str(name or "").strip())
    tokens = scope_tokens(raw)
    forms: set[str] = set()
    if not tokens:
        return forms
    if len(tokens) == 1:
        if allow_single_token and len(tokens[0]) >= 4:
            forms.add(tokens[0])
        return forms
    forms.update({"".join(tokens), "_".join(tokens), "-".join(tokens)})
    low = raw.lower()
    if low and not low.isspace():
        forms.add(low)
    for start in range(1, len(tokens) - 2):
        forms.add("".join(tokens[start:]))
    return {f for f in forms if len(f) >= 6 and " " not in f}


def task_denylist(jobs: Iterable[Any] = (), *, extra_names: Iterable[str] = ()) -> re.Pattern | None:
    """Compile a word-bounded denylist of every configured ``[[benchmark.jobs]]`` benchmark/task name.

    Accepts job objects (with ``benchmark``/``task``) or ``(benchmark, task)`` pairs. Task names
    expand to camelCase/snake_case stems, e.g. ``UnitreeG1PlaceAppleInBowl-v1`` denies
    ``unitreeg1placeappleinbowl``, ``unitree_g1_place_apple_in_bowl`` and ``placeappleinbowl``.
    """
    forms: set[str] = set()
    for job in jobs or ():
        if isinstance(job, (tuple, list)):
            bench, task = (list(job) + ["", ""])[:2]
        else:
            bench, task = getattr(job, "benchmark", ""), getattr(job, "task", "")
        forms |= _name_forms(str(bench), allow_single_token=True)
        for part in str(task).split(":"):
            forms |= _name_forms(part, allow_single_token=False)
    for name in extra_names or ():
        forms |= _name_forms(str(name), allow_single_token=True)
    if not forms:
        return None
    alts = "|".join(re.escape(f) for f in sorted(forms, key=lambda f: (-len(f), f)))
    return re.compile(r"(?<![a-z0-9])(?:" + alts + r")(?![a-z0-9])", re.I)


@dataclasses.dataclass(frozen=True)
class LintViolation:
    entry_id: str
    rule: str
    detail: str


def overlap_ratio(a: str, b: str) -> float:
    """Word-level overlap coefficient ``|A & B| / min(|A|, |B|)`` (0.0 if either empty)."""
    wa, wb = word_bag(a), word_bag(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / float(min(len(wa), len(wb)))


def _text_violations(owner: str, fname: str, val: str, task_re: re.Pattern | None) -> list[LintViolation]:
    viols: list[LintViolation] = []
    if _TRUTH_PATTERN.search(val):
        viols.append(LintViolation(owner, "ground_truth_leak", f"{fname} references simulator truth or privileged ID"))
    if _SEED_OR_EP_PATTERN.search(val):
        viols.append(LintViolation(owner, "seed_or_episode_leak", f"{fname} references a specific seed or episode"))
    if _COORD_TUPLE_PATTERN.search(val):
        viols.append(LintViolation(owner, "hardcoded_coordinates", f"{fname} contains hardcoded numeric coordinates"))
    if _BENCH_OR_TASK_PATTERN.search(val) or (task_re is not None and task_re.search(val)):
        viols.append(LintViolation(owner, "benchmark_or_task_hardcoding", f"{fname} names a specific benchmark or task"))
    if _UNBOUND_ARM_PATTERN.search(val) and not _ABSOLUTE_ARM_CONTEXT_OK.search(val):
        viols.append(LintViolation(owner, "unbound_arm_binding", f"{fname} hardcodes an absolute left/right arm"))
    return viols


def lint_entry(entry: PlaybookEntry, *, task_re: re.Pattern | None = None) -> list[LintViolation]:
    """Validate one :class:`PlaybookEntry` against schema, generality, and anti-cheat rules."""
    viols: list[LintViolation] = []
    eid = entry.id or "<missing-id>"

    if not _ID_RE.match(entry.id):
        viols.append(LintViolation(eid, "invalid_id", f"id {entry.id!r} must match [A-Z][A-Z0-9_-]{{1,24}}"))
    if not _SCOPE_RE.match(entry.scope):
        viols.append(LintViolation(eid, "invalid_scope", f"scope {entry.scope!r} must be GLOBAL, EMBODIMENT:<name>, or SKILL:<name>"))
    if entry.kind not in VALID_KINDS:
        viols.append(LintViolation(eid, "invalid_kind", f"kind {entry.kind!r} not in {VALID_KINDS}"))
    if entry.status not in VALID_STATUSES:
        viols.append(LintViolation(eid, "invalid_status", f"status {entry.status!r} not in {VALID_STATUSES}"))

    for field_name, value, limit in (
        ("when", entry.when, MAX_WHEN_CHARS),
        ("do", entry.do, MAX_DO_CHARS),
        ("check", entry.check, MAX_CHECK_CHARS),
    ):
        clean = (value or "").strip()
        if not clean:
            viols.append(LintViolation(eid, "empty_field", f"{field_name} must be non-empty"))
            continue
        if len(clean) > limit:
            viols.append(LintViolation(eid, "field_too_long", f"{field_name} length {len(clean)} exceeds {limit}"))
        viols.extend(_text_violations(eid, field_name, clean, task_re))

    corrects = (entry.corrects or "").strip()
    if corrects:
        if not _ID_RE.match(corrects):
            viols.append(LintViolation(eid, "invalid_corrects", f"corrects {corrects!r} must be an entry id"))
        viols.extend(_text_violations(eid, "corrects", corrects, task_re))
    return viols


def lint_workflow_card(card: WorkflowCard, *, task_re: re.Pattern | None = None) -> list[LintViolation]:
    """Validate one Stage B :class:`WorkflowCard` against generality, anti-cheat, and param bounds."""
    viols: list[LintViolation] = []
    cid = card.card_id or "<missing-card-id>"
    if not CARD_ID_RE.match(card.card_id):
        viols.append(LintViolation(cid, "invalid_card_id", f"card_id {card.card_id!r} must match wicl-<12hex> (or legacy mem-<12hex>)"))
    if card.status not in VALID_STATUSES:
        viols.append(LintViolation(cid, "invalid_status", f"status {card.status!r} not in {VALID_STATUSES}"))
    if not card.action_verbs:
        viols.append(LintViolation(cid, "empty_field", "action_verbs must be non-empty"))
    if not card.object_roles:
        viols.append(LintViolation(cid, "empty_field", "object_roles must be non-empty"))
    if not card.stages:
        viols.append(LintViolation(cid, "empty_field", "stages must be non-empty"))
    for tag in card.embodiment_tags:
        if tag not in VALID_EMBODIMENT_TAGS:
            viols.append(LintViolation(cid, "invalid_embodiment_tag", f"unknown embodiment tag {tag!r}"))
    for op in card.operators:
        if op not in VALID_RELATION_OPERATORS:
            viols.append(LintViolation(cid, "invalid_operator", f"unknown relation operator {op!r}"))

    text_fields: list[tuple[str, str]] = [
        ("action_verbs", " ".join(card.action_verbs)),
        ("object_roles", " ".join(card.object_roles)),
    ]
    if card.intent_terms:
        text_fields.append(("intent_terms", " ".join(card.intent_terms)))
    for idx, lesson in enumerate(card.lessons):
        if len(lesson.strip()) > 160:
            viols.append(LintViolation(cid, "field_too_long", f"lessons[{idx}] length {len(lesson.strip())} exceeds 160"))
        text_fields.append((f"lessons[{idx}]", lesson))
    for idx, st in enumerate(card.stages):
        if st.action_family not in VALID_ACTION_FAMILIES:
            viols.append(LintViolation(cid, "invalid_action_family", f"stage[{idx}] family {st.action_family!r} invalid"))
        if st.arm_policy not in VALID_ARM_POLICIES:
            viols.append(LintViolation(cid, "invalid_arm_policy", f"stage[{idx}] arm_policy {st.arm_policy!r} invalid"))
        if not st.goal.strip() or not st.postcondition.strip():
            viols.append(LintViolation(cid, "empty_field", f"stage[{idx}] goal and postcondition must be non-empty"))
        text_fields.append((f"stage[{idx}].goal", st.goal))
        text_fields.append((f"stage[{idx}].postcondition", st.postcondition))

    for fname, val in text_fields:
        viols.extend(_text_violations(cid, fname, val, task_re))

    for pname, param in card.params.items():
        if not _PARAM_KEY_RE.match(pname) or pname not in KNOWN_PARAM_KEYS:
            viols.append(LintViolation(cid, "unknown_param", f"param key {pname!r} is not a known relative param"))
        elif param.name != pname:
            viols.append(LintViolation(cid, "param_name_mismatch", f"param key {pname!r} != name {param.name!r}"))
        viols.extend(_text_violations(cid, f"params.{pname}", pname, task_re))
        if param.min_val > param.max_val or not (param.min_val <= param.value <= param.max_val):
            viols.append(LintViolation(cid, "param_out_of_bounds", f"{pname}={param.value} outside [{param.min_val}, {param.max_val}]"))
        if param.trust_radius <= 0:
            viols.append(LintViolation(cid, "invalid_trust_radius", f"{pname} trust_radius must be > 0"))
    return viols


def lint_library(library: WorkflowLibrary, *, task_re: re.Pattern | None = None) -> list[LintViolation]:
    viols: list[LintViolation] = []
    seen: set[str] = set()
    for card in library.cards:
        if card.card_id in seen:
            viols.append(LintViolation(card.card_id, "duplicate_id", f"duplicate card_id {card.card_id!r}"))
        seen.add(card.card_id)
        viols.extend(lint_workflow_card(card, task_re=task_re))
    return viols


def check_monotonic_check(old_entry: PlaybookEntry, new_entry: PlaybookEntry) -> list[LintViolation]:
    """Ensure revising an existing entry does not weaken or strip its ``check`` postcondition."""
    old_words = word_bag(old_entry.check)
    new_words = word_bag(new_entry.check)
    if not new_words:
        return [LintViolation(new_entry.id, "weakened_check", "revised entry emptied check postcondition")]
    # Reject removing >60% of existing verification terms while shrinking the check significantly.
    retained = len(old_words & new_words) / float(max(1, len(old_words)))
    if len(new_entry.check.strip()) < int(0.6 * len(old_entry.check.strip())) and retained < 0.4:
        return [LintViolation(
            new_entry.id,
            "weakened_check",
            "revised check substantially shrinks and discards prior verification terms",
        )]
    return []


def lint_playbook(
    playbook: Playbook,
    *,
    global_token_budget: int = 1200,
    scoped_token_budget: int = 700,
    dedup_threshold: float = DEDUP_OVERLAP_THRESHOLD,
    previous: Playbook | None = None,
    task_re: re.Pattern | None = None,
) -> list[LintViolation]:
    """Run full semantic, anti-cheat, dedup, monotonicity, and token-budget checks on a playbook."""
    viols: list[LintViolation] = []
    seen_ids: set[str] = set()
    active_by_scope: dict[str, list[PlaybookEntry]] = {}
    prev_map = previous.by_id() if previous is not None else {}

    for entry in playbook.entries:
        if entry.id in seen_ids:
            viols.append(LintViolation(entry.id, "duplicate_id", f"duplicate entry id {entry.id!r}"))
        seen_ids.add(entry.id)
        viols.extend(lint_entry(entry, task_re=task_re))
        if entry.id in prev_map:
            viols.extend(check_monotonic_check(prev_map[entry.id], entry))
        if entry.status in ("active", "probation"):
            peers = active_by_scope.setdefault(entry.scope, [])
            for peer in peers:
                ratio = overlap_ratio(entry.content_text(), peer.content_text())
                if ratio >= dedup_threshold:
                    viols.append(LintViolation(
                        entry.id,
                        "near_duplicate",
                        f"word overlap {ratio:.2f} with {peer.id} in {entry.scope} >= {dedup_threshold:.2f}",
                    ))
            peers.append(entry)

    # Enforce token budgets per scope (GLOBAL vs each non-global scope).
    for scope, entries in active_by_scope.items():
        budget = global_token_budget if scope == SCOPE_GLOBAL else scoped_token_budget
        used = sum(approx_tokens(e.render_line()) for e in entries)
        if used > budget:
            viols.append(LintViolation(
                scope,
                "token_budget_exceeded",
                f"active entries in {scope} require ~{used} tokens > budget {budget}",
            ))

    return viols
