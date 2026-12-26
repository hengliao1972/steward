"""Watcher verdict contract (XR-Harness analogue).

A Watcher is an independent, non-acting judge of one executed step.  Every verdict is bound to
``(runId, skillCallId, stepIndex, beliefVersion)``; a verdict whose binding no longer matches the
current context is *stale* and is discarded, never used to advance the next step.  Four states:

    ongoing / complete / unrecoverable_error / recoverable_mistake

``mode='none'`` is the passive watcher: it observes and never fabricates ``complete`` no matter
what the executor reported.  ``rules`` maps the independent receipt-lifecycle outcome to a state.
"""

from __future__ import annotations

ONGOING = "ongoing"
COMPLETE = "complete"
UNRECOVERABLE = "unrecoverable_error"
RECOVERABLE = "recoverable_mistake"
STATES = (ONGOING, COMPLETE, UNRECOVERABLE, RECOVERABLE)
MODES = ("rules", "vlm", "human", "agent", "none")

_RECOVERABLE_HINTS = ("timeout", "timed out", "retry", "missed", "unreachable", "not ready", "timeoutCompletion")


def binding(run_id, skill_call_id, step_index, belief_version) -> dict:
    """The verdict binding: a verdict names exactly one run, call, step and belief version."""
    return {"runId": str(run_id), "skillCallId": str(skill_call_id),
            "stepIndex": int(step_index), "beliefVersion": int(belief_version)}


class Watcher:
    """Independent step adjudicator with stale-verdict rejection."""

    def __init__(self, mode: str = "rules"):
        self.mode = mode if mode in MODES else "rules"
        self.verdicts: dict[str, dict] = {}
        self._bindings: dict[int, dict] = {}

    def bind(self, step_index: int, current_binding: dict) -> None:
        """Remember the binding currently in force for a step."""
        self._bindings[int(step_index)] = dict(current_binding)

    def _map(self, outcome: dict | None, message: str = "", recoverable: bool | None = None) -> str:
        if self.mode == "none":
            return ONGOING  # passive watcher: never fabricates complete
        status = (outcome or {}).get("status")
        if status == "verified":
            return COMPLETE
        if status == "failed":
            if recoverable is None:
                text = f"{message} {(outcome or {}).get('reason', '')}".lower()
                recoverable = any(hint in text for hint in _RECOVERABLE_HINTS)
            return RECOVERABLE if recoverable else UNRECOVERABLE
        return ONGOING  # unknown: keep watching, never complete

    def verdict_from_outcome(self, current_binding: dict, outcome: dict | None,
                             message: str = "", recoverable: bool | None = None) -> dict:
        state = self._map(outcome, message, recoverable)
        return {"state": state, "mode": self.mode, "binding": dict(current_binding),
                "source": (outcome or {}).get("source"), "reason": (outcome or {}).get("reason", ""),
                "at": (outcome or {}).get("at")}

    def submit(self, verdict: dict, current_binding: dict) -> dict:
        """Accept a verdict only if its binding still equals the current one; otherwise drop it."""
        bound = verdict.get("binding") or {}
        if dict(bound) != dict(current_binding):
            return {"accepted": False, "stale": True,
                    "reason": "stale verdict dropped: binding no longer current",
                    "current": dict(current_binding)}
        self.verdicts[str(bound["skillCallId"])] = dict(verdict)
        self._bindings[int(bound["stepIndex"])] = dict(bound)
        return {"accepted": True, "verdict": dict(verdict)}

    def latest(self, skill_call_id: str) -> dict | None:
        return self.verdicts.get(str(skill_call_id))

    def is_complete(self, skill_call_id: str) -> bool:
        v = self.verdicts.get(str(skill_call_id))
        return bool(v and self.mode != "none" and v.get("state") == COMPLETE)

    def step_verdict(self, step_index: int, current_binding: dict) -> dict | None:
        """The step's latest verdict, only when its binding is still current (else dropped)."""
        for v in reversed(list(self.verdicts.values())):
            if int(v["binding"]["stepIndex"]) != int(step_index):
                continue
            if dict(v["binding"]) == dict(current_binding):
                return dict(v)
            return None
        return None

    def summary(self) -> dict:
        counts = {s: 0 for s in STATES}
        for v in self.verdicts.values():
            counts[v["state"]] = counts.get(v["state"], 0) + 1
        return {"mode": self.mode, "verdicts": len(self.verdicts), "counts": counts,
                "last": self.verdicts and list(self.verdicts.values())[-1]}
