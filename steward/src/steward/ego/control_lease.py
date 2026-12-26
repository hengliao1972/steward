"""Run-scoped control lease, frozen tool profile and stop-latch helpers.

* ``ControlLease`` — exclusive control is a lease with a TTL: a failed turn cannot hold the
  robot forever; the lease is reaped automatically when expired.  Every ownership change bumps
  a monotonic ``epoch``.
* ``ToolProfile`` — a session freezes the tool set it was started with; calls outside the frozen
  profile are rejected (the analogue of ``X-Tool-Profile``).
"""

from __future__ import annotations

import threading
import time
import uuid


class ControlLease:
    def __init__(self, ttl_s: float = 900.0):
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self.owner: str | None = None
        self.token: str | None = None
        self.expires_at: float = 0.0
        self.epoch: int = 0

    def now(self) -> float:  # patchable clock in tests
        return time.monotonic()

    def _expire_locked(self) -> bool:
        if self.owner is not None and self.now() >= self.expires_at:
            self.owner = None
            self.token = None
            self.expires_at = 0.0
            self.epoch += 1
            return True
        return False

    def acquire(self, owner: str) -> dict:
        if not owner:
            raise ValueError("control needs an owner name")
        with self._lock:
            self._expire_locked()
            if self.owner not in (None, owner):
                raise PermissionError(f"the robot is already controlled by {self.owner}")
            if self.owner != owner:
                self.epoch += 1
            self.owner = owner
            self.token = uuid.uuid4().hex[:12]
            self.expires_at = self.now() + self.ttl_s
            return {"owner": owner, "token": self.token, "epoch": self.epoch, "expiresInS": self.ttl_s}

    def renew(self, owner: str) -> bool:
        with self._lock:
            if self._expire_locked() or self.owner != owner:
                return False
            self.expires_at = self.now() + self.ttl_s
            return True

    def release(self, owner: str) -> bool:
        with self._lock:
            if self.owner == owner:
                self.owner = None
                self.token = None
                self.expires_at = 0.0
                self.epoch += 1
                return True
            return False

    def status(self, owner: str | None = None) -> dict:
        with self._lock:
            expired = self._expire_locked()
            return {"owner": self.owner, "busy": self.owner is not None, "expired": expired,
                    "epoch": self.epoch, "token": self.token,
                    "expiresInS": round(max(0.0, self.expires_at - self.now()), 3) if self.owner else 0.0}

    def may_control(self, owner: str | None) -> bool:
        with self._lock:
            self._expire_locked()
            return self.owner is None or owner == self.owner


class ToolProfile:
    """Frozen tool set per owner/run; tools outside the profile are hidden and rejected."""

    def __init__(self):
        self._lock = threading.Lock()
        self._profiles: dict[str, frozenset[str]] = {}

    def freeze(self, owner: str, tools) -> list[str]:
        frozen = frozenset(str(t) for t in tools)
        with self._lock:
            self._profiles[str(owner)] = frozen
        return sorted(frozen)

    def unfreeze(self, owner: str) -> bool:
        with self._lock:
            return self._profiles.pop(str(owner), None) is not None

    def visible(self, owner: str) -> list[str] | None:
        with self._lock:
            profile = self._profiles.get(str(owner))
            return None if profile is None else sorted(profile)

    def check(self, owner: str, tool: str) -> tuple[bool, str]:
        with self._lock:
            profile = self._profiles.get(str(owner))
        if profile is None:
            return True, "no profile frozen"
        if str(tool) in profile:
            return True, "ok"
        return False, f"tool {tool!r} is outside the frozen tool profile for {owner}"
