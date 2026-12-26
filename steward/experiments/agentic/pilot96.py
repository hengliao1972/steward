"""Queue the first candidate only after its approved review has been persisted."""

from experiment96 import collect, key, policysha, sha
from roles96 import path
from link96 import load, save


def pilot(n, rev, parent, checks, candidate, targets):
    plan = path(n, "plan")
    record = dict(parent=rev, candidate=policysha(candidate), checks=checks, targets=targets)
    if plan.exists():
        assert sha(load(plan)) == sha(record)
    else:
        save(plan, record)
    # Prioritize the changed policy on its original targets, then matched counterexamples.
    return collect(
        n, {rev: parent, f"r{n:02d}": candidate}, targets + [key(c) for c in checks], "训练配对与反例"
    )
