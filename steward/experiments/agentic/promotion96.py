"""Measured transfer for RSI. Diagnostic verdicts never enter the success counts."""

import ast
import json
from collections import Counter
from functools import lru_cache

from catalog96 import identity, load_taxonomy
from telemetry import reference_id

RULESET = "transfer-v3"


@lru_cache(maxsize=1)
def _skills():
    # Public task labels, not labels invented by the policy under review.
    return {row["template"]: row["task"] for row in load_taxonomy()["labels"]}


def skill(row):
    return _skills()["/".join(identity(row))]


def review_catalog(public, targets, baseline):
    """Expose only public task descriptors and finished baseline outcomes."""
    rows = []
    for row in public:
        k = row["benchmark"], row["index"]
        rows.append(
            dict(
                benchmark=k[0],
                index=k[1],
                body=row["body"],
                instruction=row["instruction"],
                skill=skill(row),
                original=k in targets,
                baseline_success=baseline.get(k),
            )
        )
    sources = {(r["benchmark"], r["skill"]) for r in rows if r["original"] and r["baseline_success"] is False}
    for row in rows:
        row["transfer_eligible"] = not row["original"] and bool(sources - {(row["benchmark"], row["skill"])})
    return rows


def _sets(change):
    gains, losses = (set(map(tuple, v)) for v in (change["gains"], change["losses"]))
    if (
        len(gains) != len(change["gains"])
        or len(losses) != len(change["losses"])
        or gains & losses
        or change["candidate"] - change["parent"] != len(gains) - len(losses)
    ):
        raise ValueError("Inconsistent paired evidence")
    return gains, losses


def pilot_stage(change, replicated, *, unexposed=()):
    gains, losses = _sets(change)
    excluded = set(unexposed)
    stable = set(map(tuple, replicated))
    if len(stable) != len(replicated) or not stable <= gains - excluded or not excluded <= gains | losses:
        raise ValueError("Unexpected pilot repeat")
    # Retaining a draft as a candidate is cheap. Expansion still needs a verified gain.
    return "candidate" if gains - excluded else "draft"


def reassess(change, reruns, *, unexposed=()):
    """Apply the same predeclared rule to improvements and regressions."""
    gains, losses = _sets(change)
    changed = gains | losses
    excluded = set(unexposed)
    if (
        set(reruns) != changed
        or not excluded <= changed
        or any(type(ok) is not bool for ok in reruns.values())
    ):
        raise ValueError("Require one valid candidate repeat per changed task")
    stable = {k for k in gains - excluded if reruns[k]}
    regressed = {k for k in losses - excluded if not reruns[k]}
    return dict(
        repeated=sorted(stable),
        repeated_losses=sorted(regressed),
        unconfirmed_gains=sorted(gains - stable - excluded),
        recovered=sorted(losses - regressed - excluded),
        unexposed=sorted(excluded),
        stable_net=len(stable) - len(regressed),
    )


def _definitions(policy):
    # actors96._component permits only independent top-level functions.
    return {
        reference_id(module + ".py", node.name): ast.dump(node)
        for module in ("helpers", "guards")
        for node in ast.parse(policy[module]).body
        if isinstance(node, ast.FunctionDef)
    }


def no_exposure(parent, candidate, control, first, repeats):
    """The unit of evaluation is the delivered policy, not a named Python function.

    A guidance change is visible from the start. For code-only changes require
    a reference to a changed function in the control or both candidate attempts.
    Missing evidence is neutral. A reference alone does not show causation.
    """
    if parent.get("robot") != candidate.get("robot"):
        from research_policy import source
        from research_trace import build
        def active_source(row):
            return {key for key, count in row.get("source_hits", {}).items()
                    if type(count) is int and count > 0}
        plans = None
        missing = set()
        for k in repeats:
            matched = active_source(first[k]) & active_source(repeats[k])
            if any(not key.endswith("]") for key in matched):
                continue
            # A deleted statement cannot be hit by the new version. Require
            # the control to have executed that exact line and both candidate
            # attempts to have entered the corresponding surviving function.
            lines = control.get(k, {}).get("source_lines", {})
            if lines and any(key.endswith("[deletion]") for key in matched):
                if plans is None:
                    plans = build(source(), *(json.loads(p["robot"])["changes"] for p in (parent,candidate)))
                if any(f"{name}@{method}[deletion]" in matched and
                       set(lines.get(name, ())).intersection(spec.get("removed", ()))
                       for name, methods in plans.items() for method, spec in methods.items()):
                    continue
            missing.add(k)
        return missing
    if "core" in parent or "core" in candidate:
        from core96 import changed_functions, counters
        native = changed_functions(parent["core"], candidate["core"])
        if native:
            # Require the same decision to have a real output difference on both attempts.
            # Timing changes clamped to the same final interval do not qualify.
            def active(row):
                return {k for k,v in counters(row.get("native_core")).items() if v["changed"]}
            return {k for k in repeats if not (native & active(first[k]) & active(repeats[k]))}
    if parent["guidance"] != candidate["guidance"]:
        return set()
    before, after = _definitions(parent), _definitions(candidate)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}

    def referenced(row, definitions):
        return changed.intersection(definitions, row.get("injected_references", ()))

    return {
        k
        for k in repeats
        if not referenced(control[k], before)
        and not (referenced(first[k], after) and referenced(repeats[k], after))
    }


def transfer(change, reruns, targets, panel, *, unexposed=()):
    """Use confirmed changes for every gate, including the group balances."""
    gains, losses = _sets(change)
    review = reassess(change, reruns, unexposed=unexposed)
    stable = set(review["repeated"])
    regressed = set(review["repeated_losses"])
    if not (gains | losses) <= panel.keys() or not 0 <= change["parent"] - len(losses) <= len(panel) - len(
        gains | losses
    ):
        raise ValueError("Result outside the fixed panel")

    # A single skill on different robot platforms can transfer, as can different
    # skills on one platform. A second instance of one task is not another skill.
    def by(group):
        counts = Counter(group(k) for k in stable)
        counts.subtract(group(k) for k in regressed)
        return dict(sorted(counts.items()))

    skills = by(lambda k: skill(panel[k]))
    platforms = by(lambda k: k[0])
    breadth = max(sum(v > 0 for v in counts.values()) for counts in (skills, platforms))
    outside = sorted(stable - set(map(tuple, targets)))
    reasons = []
    if review["stable_net"] <= 0:
        reasons.append("复现收益未超过复现退步")
    if breadth < 2:
        reasons.append("净收益尚未跨两类技能或两个平台")
    if not outside:
        reasons.append("原始样例之外缺少可复现的新增成功")
    return dict(
        eligible=not reasons,
        reasons=reasons,
        count=len(panel),
        parent=change["parent"],
        candidate=change["candidate"],
        net_gain=len(gains) - len(losses),
        **review,
        outside=outside,
        by_skill=skills,
        by_platform=platforms,
    )


def private_totals(change, reruns, *, unexposed=()):
    review = reassess(change, reruns, unexposed=unexposed)
    return dict(
        parent=change["parent"],
        candidate=change["candidate"],
        **{key: len(v) if isinstance(v, list) else v for key, v in review.items()},
    )


def shareable(transfer_result, audit):
    """Never return private identifiers to a model."""
    return transfer_result["eligible"] and audit["stable_net"] >= 0
