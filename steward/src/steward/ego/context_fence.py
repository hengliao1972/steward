"""Causal context fence (Eq.4 analogue).

Every prediction captures a context snapshot ``(run_id, plan_rev, step, runtime_rev,
permission_epoch, correction_episode)``.  A write — executing the receipt, injecting an
instruction, revising the plan — is applied only if its snapshot still equals the live context;
otherwise it is rejected atomically and the live context is returned so the caller can re-read and
retry.  Permission changes (takeover / release) increment the monotonic ``permission_epoch``.
"""

from __future__ import annotations

import threading

FIELDS = ("run_id", "plan_rev", "step", "runtime_rev", "permission_epoch", "correction_episode")
_INT_FIELDS = ("plan_rev", "step", "runtime_rev", "permission_epoch", "correction_episode")


class ContextConflict(PermissionError):
    """A write carried a context that no longer matches the live one."""

    def __init__(self, message: str, latest: dict | None = None, mismatched=()):
        super().__init__(message)
        self.latest = dict(latest or {})
        self.mismatched = list(mismatched)


class ContextFence:
    def __init__(self, run_id: str = "run-1"):
        self._lock = threading.Lock()
        self._state = {"run_id": str(run_id), "plan_rev": 0, "step": 0,
                       "runtime_rev": 0, "permission_epoch": 0, "correction_episode": 0}

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def bump(self, field: str, delta: int = 1) -> dict:
        if field not in FIELDS or field == "run_id":
            raise KeyError(f"cannot bump context field {field!r}")
        with self._lock:
            self._state[field] += int(delta)
            return dict(self._state)

    def set_step(self, index: int) -> dict:
        with self._lock:
            self._state["step"] = int(index)
            return dict(self._state)

    def begin_correction(self) -> dict:
        return self.bump("correction_episode")

    def new_run(self, run_id: str | None = None) -> dict:
        with self._lock:
            self._state["run_id"] = str(run_id) if run_id else f"run-{self._state['run_id']}+"
            self._state["plan_rev"] = 0
            self._state["step"] = 0
            self._state["correction_episode"] = 0
            self._state["permission_epoch"] += 1
            return dict(self._state)

    def check(self, version: dict | None) -> tuple[bool, dict, list[str]]:
        """Compare ``version`` with the live context.

        Returns ``(ok, latest, mismatched_fields)``.  A legacy write without a snapshot is
        treated as admissible (pre-fence receipts); new receipts always carry one.
        """
        with self._lock:
            latest = dict(self._state)
        if not isinstance(version, dict):
            return True, latest, []
        mismatched = []
        for key in FIELDS:
            sent, live = version.get(key), latest[key]
            if key in _INT_FIELDS:
                try:
                    sent = int(sent)
                except (TypeError, ValueError):
                    mismatched.append(key)
                    continue
            if sent != live:
                mismatched.append(key)
        return (not mismatched), latest, mismatched

    def require(self, version: dict | None, what: str = "write") -> dict:
        """Raise :class:`ContextConflict` (carrying the latest context) unless ``version`` is current."""
        ok, latest, mismatched = self.check(version)
        if not ok:
            raise ContextConflict(
                f"{what} rejected: stale context ({', '.join(mismatched)}); latest={latest}", latest, mismatched)
        return latest
