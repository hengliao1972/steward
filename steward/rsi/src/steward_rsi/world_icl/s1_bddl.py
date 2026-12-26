"""Pure-stdlib S1 BDDL & demo-summary extractor for World-ICL.

Parses .bddl task files (``:language``, ``:fixtures``, ``:objects``, ``:init``,
``:goal``) and optional pre-extracted JSON demo summaries using Python stdlib only.

Strict anti-leakage contract:
- Strips ALL numeric coordinates, ``:regions`` ranges, task IDs, suite names, and seeds.
- Extracts ONLY general spatial/procedural relation operators, object categories/roles,
  multi-step subgoal families, enclosure dependencies, and bounded relative scalars.
- Supports Track B (PR #81 cross-task ``train -> val+test`` transferable Skill Cards) and
  Track A (within-task ``init=0 -> unseen init`` Task Memory Cards) with explicit init/seed
  holdout quarantine.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import ConfigError
from .library import (
    VALID_EMBODIMENT_TAGS,
    VALID_RELATION_OPERATORS,
    RelativeParam,
    WorkflowCard,
    WorkflowStage,
    default_relative_params,
    extract_intent_terms,
    extract_relation_operators,
    extract_semantic_tokens,
    make_card_id,
    merge_card_revision,
    operator_workflow_lessons,
)
from .linter import KNOWN_PARAM_KEYS, lint_workflow_card

_EVAL_SPLIT_MARKER_RE = re.compile(r"(?<![a-z0-9])(?:val|valid|validation|test|holdout|held[-_ ]?out|blind|unseen)(?![a-z0-9])", re.I)
_TRAILING_IDX_RE = re.compile(r"_[0-9]+$")
_ELEVATED_SUPPORT_REF_RE = re.compile(
    r"\bon\s+(?:top\s+of\s+)?(?:the\s+|a\s+|an\s+)?(?:(?!(?:of|and|or|to|in|into|inside|from|with|then)\b)[a-z]+\s+){0,3}"
    r"(?:box|cabinet|shelf|stand|platform|tray|rack|carton|block|pedestal)\b"
)
_COLOR_ATTRS = frozenset({"black", "white", "red", "blue", "green", "yellow", "pink", "brown", "wooden", "porcelain", "ceramic", "glass"})
_POS_ATTRS = frozenset({"top", "middle", "bottom", "left", "right", "front", "back"})
_FLAT_OR_RECEPTACLE_CATS = frozenset({
    "plate", "dish", "tray", "mat", "board", "coaster", "table", "basket", "bin", "rack",
})
_APPLIANCE_OPERATORS = frozenset({"microwave", "stove"})
_CANON_CATEGORIES: dict[str, tuple[str, ...]] = {
    "bowl": ("bowl",),
    "plate": ("plate", "dish"),
    "mug": ("mug", "cup"),
    "pot": ("pot", "kettle", "pan"),
    "bottle": ("bottle", "jar"),
    "can": ("can", "tin"),
    "box": ("box", "carton", "crate", "case"),
    "book": ("book",),
    "basket": ("basket", "bin", "tray", "rack", "organizer"),
    "drawer": ("drawer",),
    "cabinet": ("cabinet", "cupboard"),
    "table": ("table", "desk", "counter"),
}


@dataclasses.dataclass
class BddlTaskSpec:
    """Offline structural summary of one BDDL task file (zero coordinates or region ranges)."""

    language: str
    object_categories: list[str]
    object_attributes: list[str]
    operators: list[str]
    verbs: list[str]
    roles: list[str]
    subgoals: list[str]
    enclosure_dependencies: list[str]
    goal_place_kind: str = "support"  # "none" | "support" | "container" | "enclosure"
    has_elevated_support: bool = False


def _tokenize_sexp(text: str) -> list[str]:
    """Tokenize a PDDL/BDDL S-expression while stripping comments."""
    cleaned_lines = [line.split(";", 1)[0] for line in (text or "").splitlines()]
    src = "\n".join(cleaned_lines)
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
        elif ch in ("(", ")"):
            tokens.append(ch)
            i += 1
        elif ch == '"':
            j = i + 1
            buf: list[str] = []
            while j < n and src[j] != '"':
                if src[j] == "\\" and j + 1 < n:
                    buf.append(src[j + 1])
                    j += 2
                else:
                    buf.append(src[j])
                    j += 1
            tokens.append("".join(buf))
            i = j + 1
        else:
            j = i
            while j < n and not src[j].isspace() and src[j] not in ("(", ")"):
                j += 1
            tokens.append(src[i:j])
            i = j
    return tokens


def _parse_sexp(tokens: list[str]) -> list[Any]:
    """Iterative stack-based S-expression parser."""
    root: list[Any] = []
    stack: list[list[Any]] = [root]
    for tok in tokens:
        if tok == "(":
            node: list[Any] = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return root


def _parse_typed_declarations(items: list[Any]) -> dict[str, str]:
    """Parse ``a b - type_a c - type_b`` inside ``:objects`` or ``:fixtures``."""
    out: dict[str, str] = {}
    pending: list[str] = []
    i = 0
    while i < len(items):
        tok = items[i]
        if not isinstance(tok, str):
            i += 1
            continue
        if tok == "-" and i + 1 < len(items) and isinstance(items[i + 1], str):
            tp = items[i + 1].lower()
            for name in pending:
                out[name.lower()] = tp
            pending = []
            i += 2
        else:
            pending.append(tok)
            i += 1
    for name in pending:
        out[name.lower()] = name.lower()
    return out


def _flatten_predicates(node: Any) -> list[tuple[str, list[str]]]:
    """Walk ``:init`` or ``:goal`` S-expressions into ``(pred_name, arg_symbols)`` atoms."""
    if not isinstance(node, list) or not node:
        return []
    head = node[0]
    if isinstance(head, str):
        low = head.lower()
        if low in ("and", "or", "not"):
            out: list[tuple[str, list[str]]] = []
            for child in node[1:]:
                out.extend(_flatten_predicates(child))
            return out
        if all(isinstance(x, str) for x in node[1:]):
            return [(low, [str(x).lower() for x in node[1:]])]
    out = []
    for child in node:
        if isinstance(child, list):
            out.extend(_flatten_predicates(child))
    return out


def _generalize_symbol(sym: str) -> tuple[str, list[str]]:
    """Strip instance numbers and extract a general category + color/position attributes."""
    base = _TRAILING_IDX_RE.sub("", str(sym or "").strip().lower())
    parts = [p for p in re.split(r"[^a-z]+", base) if p]
    attrs = [p for p in parts if p in _COLOR_ATTRS or p in _POS_ATTRS]
    for canon, kws in _CANON_CATEGORIES.items():
        if any(p in kws for p in parts):
            return canon, attrs
    return (parts[-1] if parts else "object"), attrs


def _parse_region_parents(region_items: list[Any]) -> dict[str, str]:
    """Extract ONLY symbolic ``region_name -> target_parent`` links from ``:regions`` (zero coordinates/ranges)."""
    parents: dict[str, str] = {}
    for entry in region_items or ():
        if not isinstance(entry, list) or len(entry) < 2 or not isinstance(entry[0], str):
            continue
        rname = entry[0].strip().lower()
        if not rname:
            continue
        for sub in entry[1:]:
            if isinstance(sub, list) and len(sub) >= 2 and isinstance(sub[0], str) and sub[0].lower() == ":target":
                if isinstance(sub[1], str) and sub[1].strip():
                    parents[rname] = sub[1].strip().lower()
                    break
    return parents


def parse_bddl_text(text: str) -> BddlTaskSpec:
    """Parse a BDDL ``.bddl`` document into a coordinate-free :class:`BddlTaskSpec`."""
    tree = _parse_sexp(_tokenize_sexp(text))
    sections: dict[str, list[Any]] = {}
    region_parents: dict[str, str] = {}
    root = tree[0] if (tree and isinstance(tree[0], list)) else tree
    for child in root:
        if isinstance(child, list) and child and isinstance(child[0], str) and child[0].startswith(":"):
            sec_key = child[0].lower()
            # Explicitly discard numeric :regions ranges and :domain metadata; keep only symbolic region->parent links.
            if sec_key == ":regions":
                region_parents = _parse_region_parents(child[1:])
                continue
            if sec_key == ":domain":
                continue
            sections[sec_key] = child[1:]

    # 1. Language string (supports unquoted multi-token or quoted single token)
    lang_tokens = [str(x) for x in sections.get(":language", []) if isinstance(x, str)]
    language = " ".join(lang_tokens).strip().lower()

    # 2. Objects & fixtures (strictly generalized categories & attributes)
    fixtures = _parse_typed_declarations(sections.get(":fixtures", []))
    objects = _parse_typed_declarations(sections.get(":objects", []))
    interest = {str(x).lower() for x in sections.get(":obj_of_interest", []) if isinstance(x, str)}

    categories: set[str] = set()
    attributes: set[str] = set()
    for sym, tp in (*fixtures.items(), *objects.items()):
        cat, attrs = _generalize_symbol(tp or sym)
        categories.add(cat)
        attributes.update(attrs)

    # 3. Init & goal predicates
    init_atoms = _flatten_predicates(sections.get(":init", []))
    goal_atoms = _flatten_predicates(sections.get(":goal", []))

    open_in_init: set[str] = set()
    closed_in_init: set[str] = set()
    articulated_syms: set[str] = set()
    in_init_parents: dict[str, str] = {}
    on_init_parents: dict[str, str] = {}
    for pred, args in init_atoms:
        if pred == "open" and args:
            open_in_init.add(args[0])
            articulated_syms.add(args[0])
        elif pred == "close" and args:
            closed_in_init.add(args[0])
            articulated_syms.add(args[0])
        elif pred in ("in", "inside") and len(args) >= 2:
            in_init_parents[args[0]] = args[1]
        elif pred == "on" and len(args) >= 2:
            on_init_parents[args[0]] = args[1]
    for pred, args in goal_atoms:
        if pred in ("open", "close") and args:
            articulated_syms.add(args[0])

    # Augment symbolic region->parent links when :regions was omitted (match longest declared fixture prefix).
    fixture_syms = sorted(fixtures.keys(), key=len, reverse=True)

    def _region_parent(sym: str) -> str | None:
        s_low = sym.lower()
        if s_low in region_parents:
            return region_parents[s_low]
        for fsym in fixture_syms:
            if s_low != fsym and s_low.startswith(fsym + "_"):
                return fsym
        return None

    def _sym_or_parent_in(sym: str, sym_set: set[str]) -> bool:
        s_low = sym.lower()
        if s_low in sym_set:
            return True
        parent = _region_parent(s_low)
        return bool(parent and parent in sym_set)

    def _is_closed_at_init(sym: str) -> bool:
        if _sym_or_parent_in(sym, open_in_init):
            return False
        return _sym_or_parent_in(sym, closed_in_init)

    def _is_articulated_enclosure(sym: str) -> bool:
        return _sym_or_parent_in(sym, articulated_syms)

    # 4. Derive relation operators from language + structural predicates (never appliance names!)
    verbs, roles, ops = extract_semantic_tokens(language)
    ops -= _APPLIANCE_OPERATORS

    def _structural_ops(target_sym: str) -> None:
        t_low = target_sym.lower()
        if "compartment" in t_low or re.search(r"(?:back|front|left|right)_(?:compartment|section|half|slot)", t_low):
            ops.add("compartment_region")
            ops.add("inside")
        if _is_articulated_enclosure(t_low) and re.search(r"(?:^|_)(?:top|upper|middle|mid|bottom|lower)(?:_|$)", t_low):
            ops.add("vertical_rank")

    enclosure_deps: list[str] = []
    goal_place_objs: set[str] = set()
    goal_has_pick = False
    goal_has_place = False
    goal_place_into_enclosure = False
    goal_place_into_container = False
    goal_place_on_support = False
    goal_has_open = False
    goal_has_close = False
    goal_has_control = False

    is_pure_push = ("push" in verbs) and not bool(verbs & {"pick", "place", "press"})

    for pred, args in goal_atoms:
        if pred in ("in", "inside") and len(args) >= 2:
            src, dst = args[0], args[1]
            dst_low = dst.lower()
            is_artic = _is_articulated_enclosure(dst)
            is_closed_dst = _is_closed_at_init(dst)
            parent_dst = _region_parent(dst_low)
            parent_cat, _ = _generalize_symbol(fixtures.get(parent_dst or dst_low, parent_dst or dst_low))
            is_surface_zone = (parent_cat == "table") and not is_artic
            _structural_ops(dst)
            if is_pure_push and is_surface_zone:
                goal_place_on_support = True
                continue
            goal_has_pick = True
            goal_has_place = True
            goal_place_objs.add(src)
            ops.add("inside")
            if is_artic:
                goal_place_into_enclosure = True
                roles.add("articulated_enclosure")
                if is_closed_dst:
                    ops.add("open_first")
                    if "open_before_place" not in enclosure_deps:
                        enclosure_deps.append("open_before_place")
            else:
                goal_place_into_container = True
        elif pred == "on" and len(args) >= 2:
            src, dst = args[0], args[1]
            _structural_ops(dst)
            if is_pure_push:
                goal_place_on_support = True
                continue
            goal_has_pick = True
            goal_has_place = True
            goal_place_on_support = True
            goal_place_objs.add(src)
            ops.add("on_top_of")
            # Structure-driven stacking: movable object placed on another non-flat/non-receptacle movable object
            if dst in objects:
                dst_cat, _ = _generalize_symbol(objects.get(dst, dst))
                if dst_cat not in _FLAT_OR_RECEPTACLE_CATS:
                    ops.add("stack")
        elif pred in ("holding", "grasp", "grasped") and args:
            goal_has_pick = True
        elif pred == "open" and args:
            goal_has_open = True
            roles.add("articulated_enclosure")
            _structural_ops(args[0])
        elif pred == "close" and args:
            goal_has_close = True
            roles.add("articulated_enclosure")
            _structural_ops(args[0])
        elif pred == "turnon" and args:
            goal_has_control = True
            ops.add("turn_on")
            roles.add("control_actuator")
            _structural_ops(args[0])
        elif pred == "turnoff" and args:
            goal_has_control = True
            ops.add("turn_off")
            roles.add("control_actuator")
            _structural_ops(args[0])

    # Check if any object of interest or goal-placed target starts inside a closed enclosure or on an elevated support
    has_elevated_support = False
    for obj_sym in sorted(interest | goal_place_objs):
        parent = in_init_parents.get(obj_sym)
        if parent:
            ops.add("inside")
            _structural_ops(parent)
            if _is_closed_at_init(parent):
                roles.add("articulated_enclosure")
                ops.add("open_first")
                if "open_before_pick" not in enclosure_deps:
                    enclosure_deps.append("open_before_pick")
        sup = on_init_parents.get(obj_sym)
        if sup and not has_elevated_support:
            sup_cat, _ = _generalize_symbol(objects.get(sup, fixtures.get(sup, sup)))
            if sup_cat not in ("table", "plate", "mat", "board", "coaster", "floor"):
                has_elevated_support = True

    if len(goal_place_objs) >= 2:
        ops.add("put_both")
        ops.add("multi_object")
    if "put_both" in ops:
        ops.add("multi_object")
    if goal_has_open and (goal_has_pick or goal_has_place):
        ops.add("open_first")
    if goal_has_open or "open_first" in ops or bool(
        set(enclosure_deps) & {"open_before_pick", "open_before_place"}
    ):
        ops.add("open_enclosure")
    if goal_has_close and (goal_has_place or goal_has_open):
        ops.add("close_after")
        if "close_after_place" not in enclosure_deps:
            enclosure_deps.append("close_after_place")
    if goal_has_close or "close_after" in ops:
        ops.add("close_enclosure")

    has_goal_atoms = bool(goal_atoms)
    needs_place = goal_has_place or (not has_goal_atoms and "place" in verbs)
    needs_pick = goal_has_pick or needs_place or (not has_goal_atoms and "pick" in verbs)

    if goal_place_into_enclosure:
        goal_place_kind = "enclosure"
    elif goal_place_into_container:
        goal_place_kind = "container"
    elif goal_place_on_support:
        goal_place_kind = "support"
    elif needs_place:
        if ("inside" in ops) and ("on_top_of" not in ops):
            goal_place_kind = "enclosure" if ("articulated_enclosure" in roles) else "container"
        else:
            goal_place_kind = "support"
    else:
        goal_place_kind = "none"

    # Infer action-family subgoal sequence strictly from predicates & goals
    subgoals: list[str] = ["observe"]
    if "open_first" in ops or (goal_has_open and not needs_place):
        subgoals.append("open")
    if "turn_on" in ops:
        subgoals.append("press")
        verbs.add("press")
    if is_pure_push and not goal_has_control and "turn_on" not in ops and "turn_off" not in ops:
        subgoals.append("push")
        verbs.add("push")
    elif needs_place:
        subgoals.extend(["pick", "place"])
        verbs.update({"pick", "place"})
    elif needs_pick:
        subgoals.append("pick")
        verbs.add("pick")
        verbs.discard("place")
    if (goal_has_control or ("turn_off" in ops)) and "press" not in subgoals:
        subgoals.append("press")
        verbs.add("press")
    if goal_has_close or ("close_after" in ops):
        subgoals.append("close")
        verbs.add("close")
    if "open" in subgoals:
        verbs.add("open")
    subgoals.append("verify")

    # Deduplicate consecutive families while keeping order
    dedup_subgoals: list[str] = []
    for fam in subgoals:
        if not dedup_subgoals or dedup_subgoals[-1] != fam:
            dedup_subgoals.append(fam)

    # Ensure general capability roles reflect structural predicates (never appliance names)
    if "drawer" in ops:
        roles.add("sliding_part")
    if articulated_syms or (ops & {"open_enclosure", "close_enclosure", "open_first", "close_after"}):
        roles.add("articulated_enclosure")
    if "on_top_of" in ops or goal_place_on_support:
        roles.add("support_surface")
    if "inside" in ops:
        roles.add("container")
    if "turn_on" in ops or "turn_off" in ops or goal_has_control:
        roles.add("control_actuator")
    if needs_pick or is_pure_push or not roles:
        roles.add("graspable")
    if not verbs:
        verbs.add("pick")

    ops -= _APPLIANCE_OPERATORS
    clean_ops = sorted(ops & set(VALID_RELATION_OPERATORS))
    return BddlTaskSpec(
        language=language,
        object_categories=sorted(categories),
        object_attributes=sorted(attributes),
        operators=clean_ops,
        verbs=sorted(verbs),
        roles=sorted(roles),
        subgoals=dedup_subgoals,
        enclosure_dependencies=enclosure_deps,
        goal_place_kind=goal_place_kind,
        has_elevated_support=has_elevated_support,
    )


def parse_bddl(path: Path) -> BddlTaskSpec:
    """Read and parse a BDDL ``.bddl`` file (stripping coordinates and filename metadata)."""
    return parse_bddl_text(Path(path).read_text(encoding="utf-8", errors="replace"))


def _build_bddl_stages(spec: BddlTaskSpec) -> list[WorkflowStage]:
    """Build a crisp, compact actionable workflow tailored to ``spec.operators`` & ``spec.goal_place_kind``."""
    ops = set(spec.operators)
    place_kind = spec.goal_place_kind
    is_compound_enclosure = bool(
        (ops & {"open_enclosure", "open_first"})
        and "inside" in ops
        and (ops & {"close_enclosure", "close_after"})
    )
    is_multi_obj = bool(ops & {"multi_object", "put_both"})
    has_vertical_rank = "vertical_rank" in ops
    has_compartment = "compartment_region" in ops
    is_push_only = ("push" in spec.verbs) and not bool(set(spec.verbs) & {"pick", "place"})
    has_elevated_ref = bool(spec.has_elevated_support or _ELEVATED_SUPPORT_REF_RE.search(spec.language or ""))
    stages: list[WorkflowStage] = []
    for fam in spec.subgoals:
        if fam == "observe":
            if has_vertical_rank:
                if "inside" in ops and place_kind == "support":
                    goal = "Inspect spatialContext inside=<drawer/cabinet> & vertical=top/middle/bottom (z); open if closed, never pick open-table peer"
                    post = "Enclosed ranked target bound"
                else:
                    goal = "Bind ranked drawer/shelf via spatialContext inside=<drawer/cabinet>, vertical=top/middle/bottom & z"
                    post = "Rank bound"
            elif "between" in ops:
                goal = "Bind target via spatialContext between= anchors in ego_state()/ego_candidates()"
                post = "Unique target localized"
            elif "beside" in ops:
                goal = "Bind target beside anchor via ego_state()/ego_candidates()"
                post = "Unique target & dest localized"
            elif is_compound_enclosure:
                goal = "Locate front & target via ego_state()/ego_candidates()"
                post = "Tracks localized"
            elif ops & {"open_enclosure", "close_enclosure"} or place_kind == "enclosure":
                if has_elevated_ref and "on_top_of" in ops and "inside" not in ops:
                    goal = "Bind elevated target via spatialContext elevated=/on= & z (never pick table-level peer)"
                    post = "Elevated target & dest localized"
                else:
                    goal = "Locate enclosure front, target, dest via ego_state()/ego_candidates()"
                    post = "Front & tracks localized"
            elif "turn_on" in ops or "turn_off" in ops:
                goal = "Locate switch/knob & task objects via ego_state()/ego_candidates()"
                post = "Actuator & objects localized"
            elif is_push_only:
                goal = "Locate target & destination zone via ego_state()/ego_candidates() (never target appliance controls)"
                post = "Target & push zone localized"
            elif is_multi_obj:
                goal = "Locate both items & dest via ego_state()/ego_candidates()"
                post = "Items & dest localized"
            elif has_elevated_ref and "on_top_of" in ops:
                goal = "Bind elevated target via spatialContext elevated=/on= & z (never pick table-level peer)"
                post = "Elevated target & dest localized"
            else:
                goal = "Locate target & dest via ego_state()/ego_candidates() (ego_observe() only if missing)"
                post = "Target & dest localized"
            stages.append(WorkflowStage(goal=goal, arm_policy="any_free_arm", action_family="observe", postcondition=post))
        elif fam == "open":
            if is_compound_enclosure:
                stages.append(WorkflowStage(
                    goal="Open enclosure FIRST before pick/place; verify opened",
                    arm_policy="empty_gripper",
                    action_family="open",
                    postcondition="Opened",
                ))
            else:
                stages.append(WorkflowStage(
                    goal="Open closed enclosure front by articulation_step_m, then re-observe interior",
                    arm_policy="empty_gripper",
                    action_family="open",
                    postcondition="Open & interior re-observed",
                ))
        elif fam == "pick":
            if is_multi_obj:
                stages.append(WorkflowStage(
                    goal="Pick+lift item 1 first (grasp_height_frac)",
                    arm_policy="closer_free_arm",
                    action_family="pick",
                    postcondition="Item 1 holding true",
                ))
            elif is_compound_enclosure:
                stages.append(WorkflowStage(
                    goal="Pick target (grasp_height_frac); lift post_grasp_lift_m",
                    arm_policy="closer_free_arm",
                    action_family="pick",
                    postcondition="Holding",
                ))
            else:
                stages.append(WorkflowStage(
                    goal="Grasp whole body at grasp_height_frac; lift post_grasp_lift_m",
                    arm_policy="closer_free_arm",
                    action_family="pick",
                    postcondition="Holding true after lift",
                ))
        elif fam == "place":
            if is_multi_obj:
                if has_compartment:
                    goal = "Place+verify item 1 via place(on=dest_id, offset:[dx,dy]) into target half, re-observe ego_state(), then item 2"
                    post = "Both items inside target half; holding_after==false"
                elif place_kind in ("enclosure", "container"):
                    goal = "Place+verify item 1 into dest, re-observe ego_state()/ego_candidates(), then pick+place item 2"
                    post = "Both items in dest; holding_after==false"
                else:
                    goal = "Place+verify item 1 on dest, re-observe ego_state()/ego_candidates(), then pick+place item 2"
                    post = "Both items on dest; holding_after==false"
            elif is_compound_enclosure:
                if has_compartment:
                    goal = "place(on=enclosure_id, offset:[dx,dy]) INSIDE open enclosure interior half (never roof/divider)"
                    post = "holding_after==false & inside"
                else:
                    goal = "place(on=enclosure_id) INSIDE open enclosure interior (never roof/top)"
                    post = "holding_after==false & inside"
            elif has_compartment:
                goal = "Call place(on=container_id, offset:[dx,dy]) into target half (not divider) at release_height_margin_m"
                post = "holding_after==false & inside target half"
            elif place_kind == "enclosure":
                goal = "Call place(on=enclosure_id) into open enclosure interior (never roof/top) at release_height_margin_m"
                post = "holding_after==false & inside"
            elif place_kind == "container":
                goal = "Place into destination container at release_height_margin_m"
                post = "holding_after==false & inside"
            elif "stack" in ops:
                goal = "Center base on lower rim; release at release_height_margin_m"
                post = "holding_after==false & stacked"
            else:
                goal = "Center footprint on destination support; release at release_height_margin_m"
                post = "holding_after==false & on_target"
            stages.append(WorkflowStage(goal=goal, arm_policy="active_holding_arm", action_family="place", postcondition=post))
        elif fam == "press":
            stages.append(WorkflowStage(
                goal="Actuate control knob/switch directly; wait until terminal",
                arm_policy="empty_gripper",
                action_family="press",
                postcondition="Displacement or state change confirmed",
            ))
        elif fam == "push":
            stages.append(WorkflowStage(
                goal="Push/slide or smoothly relocate target to requested zone (never actuate nearby controls)",
                arm_policy="closer_free_arm",
                action_family="push",
                postcondition="Target rests in requested zone & holding_after==false",
            ))
        elif fam == "close":
            if is_compound_enclosure:
                stages.append(WorkflowStage(
                    goal="Close enclosure & verify",
                    arm_policy="empty_gripper",
                    action_family="close",
                    postcondition="Closed",
                ))
            else:
                stages.append(WorkflowStage(
                    goal="Clear arc and close enclosure panel flush",
                    arm_policy="empty_gripper",
                    action_family="close",
                    postcondition="Flush closed",
                ))
        elif fam == "verify":
            if is_multi_obj:
                stages.append(WorkflowStage(
                    goal="Verify BOTH items settled on/in dest & holding_after==false before stop",
                    arm_policy="any_free_arm",
                    action_family="verify",
                    postcondition="Both items confirmed",
                ))
            elif is_compound_enclosure:
                stages.append(WorkflowStage(
                    goal="Wait terminal; check holding_after==false & closed",
                    arm_policy="any_free_arm",
                    action_family="verify",
                    postcondition="Confirmed",
                ))
            else:
                stages.append(WorkflowStage(
                    goal="Wait terminal; check holding_after==false & goal",
                    arm_policy="any_free_arm",
                    action_family="verify",
                    postcondition="on_target/goal confirmed",
                ))
    return stages


def _build_bddl_lessons(spec: BddlTaskSpec) -> list[str]:
    """Build concise general operational lessons (strictly general, <=155 chars each)."""
    ops = set(spec.operators)
    lessons: list[str] = []
    op_lessons = operator_workflow_lessons(ops)
    has_elevated_ref = bool(spec.has_elevated_support or _ELEVATED_SUPPORT_REF_RE.search(spec.language or ""))
    if "push" in spec.verbs and "turn_on" not in ops and "turn_off" not in ops:
        lessons.append("Push/slide task: relocate target to requested zone; never press or turn on nearby appliance controls")
    elif op_lessons:
        lessons.extend(op_lessons[:2])
    elif "turn_on" in ops or "turn_off" in ops:
        lessons.append("Actuate knob/switch directly (not body); confirm state change & holding_after==false + on_target")
    elif ops & {"open_first", "open_enclosure", "close_after", "close_enclosure"} or spec.goal_place_kind == "enclosure":
        if has_elevated_ref and "on_top_of" in ops and "inside" not in ops:
            lessons.append("Verify spatialContext elevated=/on= & z before pick (never grab table-level peer); confirm holding_after==false")
        else:
            lessons.append("Confirm front displacement on open/close; re-observe interior after opening")
    elif "between" in ops:
        lessons.append("Check spatialContext between= anchors before pick (re-observe on tie); confirm holding_after==false & on_target")
    elif "beside" in ops:
        lessons.append("Confirm separated footprints beside anchor; verify holding_after==false & on_target")
    elif has_elevated_ref and "on_top_of" in ops:
        lessons.append("Verify spatialContext elevated=/on= & z before pick (never grab table-level peer); confirm holding_after==false")
    elif "on_top_of" in ops or "stack" in ops:
        lessons.append("Realign if overhanging rim; verify holding_after==false & on_target/support before finish")
    else:
        lessons.append("Verify holding_after==false & on_target/support before finish; avoid redundant ego_observe()")
    return lessons[:3]


def _select_card_params(
    spec: BddlTaskSpec,
    measured: dict[str, float] | None = None,
) -> dict[str, RelativeParam]:
    """Build compact relevant RelativeParam subset clamped to legal bounds."""
    defaults = default_relative_params()
    ops = set(spec.operators)
    keys = ["grasp_height_frac", "post_grasp_lift_m", "release_height_margin_m", "approach_clearance_m"]
    if ops & {"open_first", "close_after", "open_enclosure", "close_enclosure"} or spec.goal_place_kind == "enclosure" or "open" in spec.subgoals or "close" in spec.subgoals:
        keys.append("articulation_step_m")
    params: dict[str, RelativeParam] = {}
    for k in keys:
        p = copy.deepcopy(defaults[k])
        if measured and k in measured:
            try:
                p.value = p.clamp(float(measured[k]))
            except (TypeError, ValueError):
                pass
        params[k] = p
    return params


def _extract_demo_params(row: dict[str, Any]) -> dict[str, float]:
    """Read bounded relative scalar keys from a pre-extracted JSON demo summary."""
    raw = row.get("relative_params") if isinstance(row.get("relative_params"), dict) else row
    out: dict[str, float] = {}
    if not isinstance(raw, dict):
        return out
    for key in KNOWN_PARAM_KEYS:
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = float(val)
    return out


def _explicit_init_from_row(row: dict[str, Any]) -> int | None:
    for key in ("init", "seed", "init_id", "demo_init"):
        val = row.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().lstrip("-").isdigit():
            return int(val.strip())
    return None


def _load_demo_summary_rows(demo_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_p in demo_paths:
        p = Path(raw_p)
        files = [p] if p.is_file() else (sorted(p.rglob("*.json")) if p.is_dir() else [])
        for fp in files:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        rows.append({**item, "_source": str(fp)})
            elif isinstance(data, dict):
                if isinstance(data.get("demos"), list):
                    for item in data["demos"]:
                        if isinstance(item, dict):
                            rows.append({**item, "_source": str(fp)})
                else:
                    rows.append({**data, "_source": str(fp)})
    return rows


def _norm_bench_key(name: str) -> str:
    return re.sub(r"[\s_-]+", "_", str(name or "").strip().lower()).strip("_")


def _load_allowed_train_stems(
    split_manifest: Path | None,
    *,
    benchmark: str | None = None,
) -> tuple[set[str] | None, set[str]]:
    """Parse an official ``benchmark-splits.v1/v2.json`` or train/val/test JSON into ``(train_stems, eval_stems)``.

    Fails closed with :class:`ConfigError` whenever a ``split_manifest`` path is supplied but is
    missing, unreadable, invalid JSON, or establishes neither train nor eval split entries.
    """
    if split_manifest is None:
        return None, set()
    mp = Path(split_manifest)
    if not mp.is_file():
        raise ConfigError(f"Split manifest not found: {mp}")
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Unreadable or invalid split manifest {mp}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Split manifest must be a JSON object: {mp}")
    train_stems: set[str] = set()
    eval_stems: set[str] = set()

    def _add_suite_tid(obj: dict[str, Any], target: set[str]) -> None:
        suite = str(obj.get("suite") or "").strip().lower()
        tid = obj.get("task-id")
        if tid is None:
            tid = obj.get("task_id")
        if suite and tid is not None and str(tid).strip() != "":
            target.add(f"{suite}:{str(tid).strip()}")

    def _collect(entries: Any, target: set[str]) -> None:
        if not isinstance(entries, list):
            return
        for item in entries:
            if isinstance(item, str):
                target.add(Path(item).stem.lower())
                target.add(item.strip().lower())
            elif isinstance(item, dict):
                for key in ("bddl", "task", "name", "stem", "task_name"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        target.add(Path(val).stem.lower())
                        target.add(val.strip().lower())
                _add_suite_tid(item, target)
                params = item.get("params")
                if isinstance(params, dict):
                    _add_suite_tid(params, target)

    def _collect_bench(bench_data: Any) -> None:
        if not isinstance(bench_data, dict):
            return
        _collect(bench_data.get("train"), train_stems)
        _collect(bench_data.get("validation"), eval_stems)
        _collect(bench_data.get("val"), eval_stems)
        _collect(bench_data.get("test"), eval_stems)

    if "benchmarks" in data and isinstance(data["benchmarks"], dict):
        benches = data["benchmarks"]
        norm_map = {_norm_bench_key(k): v for k, v in benches.items()}
        if benchmark:
            selected = norm_map.get(_norm_bench_key(benchmark))
            if selected is None:
                raise ConfigError(f"Benchmark {benchmark!r} not found in split manifest {mp}")
            _collect_bench(selected)
        else:
            holdouts = {_norm_bench_key(h) for h in (data.get("holdouts") or ()) if isinstance(h, str)}
            for bname, bench_data in benches.items():
                if _norm_bench_key(bname) in holdouts:
                    continue
                _collect_bench(bench_data)
    else:
        _collect(data.get("train"), train_stems)
        _collect(data.get("validation"), eval_stems)
        _collect(data.get("val"), eval_stems)
        _collect(data.get("test"), eval_stems)
    if not train_stems and not eval_stems:
        raise ConfigError(f"Split manifest established no train or eval split entries: {mp}")
    return (train_stems or None), eval_stems


def _normalize_suite_task_map(
    suite_task_map: Mapping[str, Any] | None,
) -> tuple[dict[str, dict[str, str]], dict[str, set[str]]]:
    """Normalize ``suite_task_map`` into ``({suite: {tid_str: stem}}, {stem: {suite:tid}})``."""
    forward: dict[str, dict[str, str]] = {}
    reverse: dict[str, set[str]] = {}
    if not isinstance(suite_task_map, Mapping):
        return forward, reverse
    for raw_suite, entries in suite_task_map.items():
        suite = str(raw_suite or "").strip().lower()
        if not suite:
            continue
        suite_dict: dict[str, str] = {}
        if isinstance(entries, Mapping):
            items = entries.items()
        elif isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
            items = enumerate(entries)
        else:
            continue
        for raw_tid, raw_stem in items:
            if not isinstance(raw_stem, str) or not raw_stem.strip():
                continue
            tid_s = str(raw_tid).strip()
            stem = Path(raw_stem.strip()).stem.lower()
            suite_dict[tid_s] = stem
            reverse.setdefault(stem, set()).add(f"{suite}:{tid_s}")
            reverse.setdefault(raw_stem.strip().lower(), set()).add(f"{suite}:{tid_s}")
        if suite_dict:
            forward[suite] = suite_dict
    return forward, reverse


def _expand_suite_stems(stems: set[str] | None, forward_map: dict[str, dict[str, str]]) -> set[str] | None:
    if stems is None or not forward_map:
        return stems
    expanded = set(stems)
    for token in stems:
        if ":" not in token:
            continue
        suite, tid = token.split(":", 1)
        mapped = forward_map.get(suite.strip().lower(), {}).get(tid.strip())
        if mapped:
            expanded.add(mapped)
    return expanded


def _bddl_matches_set(
    bddl_path: Path,
    lang: str,
    stems: set[str],
    *,
    suite_keys: set[str] | tuple[str, ...] = (),
) -> bool:
    stem = bddl_path.stem.lower()
    if stem in stems or bddl_path.name.lower() in stems:
        return True
    for sk in suite_keys:
        if sk.lower() in stems:
            return True
    lang_slug = re.sub(r"[^a-z0-9]+", "_", lang.lower()).strip("_")
    return bool(lang_slug and lang_slug in stems)


def extract_bddl_s1_cards(
    bddl_sources: list[Path],
    *,
    track: str = "b",
    demo_json_sources: list[Path] | None = None,
    split_manifest: Path | None = None,
    suite_task_map: Mapping[str, Any] | None = None,
    benchmark: str | None = None,
    allowed_inits: set[int] | tuple[int, ...] | list[int] | None = None,
    exclude_seeds: set[int] | tuple[int, ...] | list[int] | None = None,
    embodiment_tags: list[str] | tuple[str, ...] | set[str] | None = None,
    strict_lint: bool = True,
    task_re: Any = None,
) -> tuple[list[WorkflowCard], list[dict[str, Any]]]:
    """Extract lint-verified World-ICL Skill Cards (Track B) or Task Memory Cards (Track A).

    Parameters
    ----------
    bddl_sources:
        List of ``.bddl`` files or directories containing ``*.bddl`` files.
    track:
        ``"b"`` (PR #81 cross-task transferable Skill Cards grouped by ``(verbs, roles, operators)``)
        or ``"a"`` (within-task ``init=0`` Task Memory Cards).
    demo_json_sources:
        Optional pre-extracted JSON demo summaries providing bounded relative scalars.
    split_manifest:
        Optional split manifest JSON (supports raw official ``benchmark-splits.v1/v2.json`` flat
        ``{"suite": ..., "task-id": ...}`` entries); in Track B any ``validation``/``test`` BDDL
        is quarantined.
    suite_task_map:
        Optional mapping from lowercase suite name to ordered BDDL stems or ``{task_id: stem}``,
        used to resolve ``suite:task_id`` split entries (falls back to BDDL suite directory order).
    benchmark:
        Optional benchmark key inside ``split_manifest["benchmarks"]`` (defaults to all
        non-holdout benchmarks in multi-benchmark manifests).
    allowed_inits:
        Explicit allowed init indices (defaults to ``{0}`` for Track A; unrestricted minus
        ``exclude_seeds`` for Track B).
    exclude_seeds:
        Holdout init/seed indices that are strictly quarantined.
    embodiment_tags:
        Optional embodiment capability tags (subset of ``VALID_EMBODIMENT_TAGS``; defaults to ``["tabletop"]``).
    """
    eff_track = str(track or "b").strip().lower()
    if eff_track not in ("a", "b"):
        raise ValueError(f"track must be 'a' or 'b', got {track!r}")
    if embodiment_tags is not None:
        eff_embodiments = sorted({str(t).strip().lower() for t in embodiment_tags if str(t).strip()})
        bad_emb = [t for t in eff_embodiments if t not in VALID_EMBODIMENT_TAGS]
        if bad_emb:
            raise ValueError(f"unknown embodiment_tags {bad_emb!r}; expected subset of {VALID_EMBODIMENT_TAGS}")
        if not eff_embodiments:
            eff_embodiments = ["tabletop"]
    else:
        eff_embodiments = ["tabletop"]
    holdout = {int(s) for s in (exclude_seeds or ())}
    eff_allowed = (
        {int(s) for s in allowed_inits}
        if allowed_inits is not None
        else ({0} if eff_track == "a" else None)
    )
    forward_suite_map, reverse_suite_map = _normalize_suite_task_map(suite_task_map)
    train_stems, eval_stems = _load_allowed_train_stems(split_manifest, benchmark=benchmark)
    train_stems = _expand_suite_stems(train_stems, forward_suite_map)
    eval_stems = _expand_suite_stems(eval_stems, forward_suite_map) or set()

    rejected: list[dict[str, Any]] = []

    # 1. Load & filter optional demo JSON summaries by explicit init/seed ONLY (never filename regex).
    demo_by_key: dict[str, list[dict[str, float]]] = {}
    for row in _load_demo_summary_rows(list(demo_json_sources or ())):
        split_tag = str(row.get("split") or row.get("split_tag") or "").strip().lower()
        if split_tag in ("val", "valid", "validation", "test", "holdout", "blind", "unseen"):
            rejected.append({"quarantined": True, "source": row.get("_source", ""), "reason": f"eval_split:{split_tag}"})
            continue
        init_val = _explicit_init_from_row(row)
        if init_val is None:
            rejected.append({"quarantined": True, "source": row.get("_source", ""), "reason": "unknown_init"})
            continue
        if init_val in holdout:
            rejected.append({"quarantined": True, "source": row.get("_source", ""), "reason": f"holdout_seed:{init_val}"})
            continue
        if eff_allowed is not None and init_val not in eff_allowed:
            rejected.append({"quarantined": True, "source": row.get("_source", ""), "reason": f"disallowed_init:{init_val}"})
            continue
        params = _extract_demo_params(row)
        if not params:
            continue
        for key_field in ("bddl_stem", "bddl", "task", "language"):
            kval = str(row.get(key_field) or "").strip().lower()
            if kval:
                demo_by_key.setdefault(Path(kval).stem.lower(), []).append(params)
                demo_by_key.setdefault(kval, []).append(params)

    # 2. Discover BDDL files consistently for BOTH file and directory inputs.
    bddl_files: list[Path] = []
    for src in bddl_sources:
        p = Path(src)
        if p.is_file() and p.suffix.lower() == ".bddl":
            bddl_files.append(p)
        elif p.is_dir():
            bddl_files.extend(sorted(p.rglob("*.bddl")))

    by_id: dict[str, WorkflowCard] = {}
    param_counts: dict[str, int] = {}
    suite_dir_cache: dict[Path, list[Path]] = {}

    for bddl_p in bddl_files:
        rel_str = str(bddl_p)
        if eff_track == "b" and split_manifest is None:
            # Fail closed if ANY ancestor directory component or filename stem carries a val/test/holdout marker.
            resolved_p = bddl_p.resolve()
            all_parts = (*resolved_p.parts[:-1], resolved_p.stem)
            if any(_EVAL_SPLIT_MARKER_RE.search(part) for part in all_parts):
                rejected.append({"quarantined": True, "source": rel_str, "reason": "eval_split_path"})
                continue
        try:
            spec = parse_bddl(bddl_p)
        except OSError as exc:
            rejected.append({"source": rel_str, "reason": f"read_error:{exc}"})
            continue

        if eff_track == "b" and (eval_stems or train_stems is not None):
            suite_keys: set[str] = set()
            suite_keys.update(reverse_suite_map.get(bddl_p.stem.lower(), ()))
            suite_keys.update(reverse_suite_map.get(bddl_p.name.lower(), ()))
            parent_suite = bddl_p.parent.name.lower()
            if parent_suite and parent_suite not in forward_suite_map and bddl_p.parent.is_dir():
                siblings = suite_dir_cache.get(bddl_p.parent)
                if siblings is None:
                    siblings = sorted(bddl_p.parent.glob("*.bddl"))
                    suite_dir_cache[bddl_p.parent] = siblings
                try:
                    idx = siblings.index(bddl_p)
                    suite_keys.add(f"{parent_suite}:{idx}")
                except ValueError:
                    pass
            if eval_stems and _bddl_matches_set(bddl_p, spec.language, eval_stems, suite_keys=suite_keys):
                rejected.append({"quarantined": True, "source": rel_str, "reason": "eval_split_manifest"})
                continue
            if train_stems is not None and not _bddl_matches_set(bddl_p, spec.language, train_stems, suite_keys=suite_keys):
                rejected.append({"quarantined": True, "source": rel_str, "reason": "not_in_train_split"})
                continue

        # Attach optional measured relative scalars from allowed demos matching this BDDL
        matched_demos = (
            demo_by_key.get(bddl_p.stem.lower())
            or demo_by_key.get(spec.language)
            or []
        )
        averaged: dict[str, float] = {}
        if matched_demos:
            keys_seen: set[str] = set()
            for d in matched_demos:
                keys_seen.update(d.keys())
            for k in sorted(keys_seen):
                vals = [d[k] for d in matched_demos if k in d]
                if vals:
                    averaged[k] = sum(vals) / float(len(vals))

        stages = _build_bddl_stages(spec)
        lessons = _build_bddl_lessons(spec)
        params = _select_card_params(spec, measured=averaged or None)
        intent_terms = extract_intent_terms(spec.language) if eff_track == "a" else ()
        cid = make_card_id(
            spec.verbs,
            spec.roles,
            stages,
            operators=spec.operators,
            intent_terms=intent_terms,
            source="s1_replay",
        )
        card = WorkflowCard(
            card_id=cid,
            action_verbs=spec.verbs[:6],
            object_roles=spec.roles[:6],
            operators=spec.operators,
            embodiment_tags=list(eff_embodiments),
            stages=stages,
            params=params,
            lessons=lessons,
            intent_terms=intent_terms,
            status="active",
            helpful=1,
            source="s1_replay",
        )
        viols = lint_workflow_card(card, task_re=task_re)
        if viols and strict_lint:
            rejected.append({
                "card_id": card.card_id,
                "source": rel_str,
                "violations": [{"rule": v.rule, "detail": v.detail} for v in viols],
            })
            continue

        if cid in by_id:
            existing = by_id[cid]
            count = param_counts.get(cid, 1) + 1
            param_counts[cid] = count
            if averaged:
                merged_card = merge_card_revision(existing, proposed_params=averaged, iteration=count)
                merged_card.helpful = existing.helpful + 1
                by_id[cid] = merged_card
            else:
                existing.helpful += 1
        else:
            by_id[cid] = card
            param_counts[cid] = 1

    return list(by_id.values()), rejected
