"""Capability declarations, contract digests, permission matrix and pre-write revalidation.

* ``declare`` registers an ``(instanceId, capability)`` with a typed schema, unit, frame and
  completion rule; the server-side ``digest`` pins the declaration (binding digest).
* A receipt pins the digest of the capability it was predicted against; ``run`` revalidates it
  against the live registry — a changed/removed capability fails fast instead of acting on a
  stale contract.
* ``set_enabled`` is the per-capability permission matrix: disabled capabilities disappear from
  ``describe()`` (the agent-facing catalogue) and are refused on write.
* ``write_batch`` is all-or-nothing: one disabled request rejects the whole batch.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

INSTANCE_ROBOT = "robot"


def _digest(spec: dict) -> str:
    body = {k: spec.get(k) for k in ("instanceId", "capability", "schema", "unit", "frame", "completionRule")}
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class CapabilityRegistry:
    def __init__(self, store_path: str | None = None):
        self._lock = threading.Lock()
        self._specs: dict[tuple[str, str], dict] = {}
        self._disabled: set[tuple[str, str]] = set()
        self._store_path = Path(store_path) if store_path else None
        if self._store_path and self._store_path.exists():
            try:
                data = json.loads(self._store_path.read_text(encoding="utf-8"))
                self._disabled = {tuple(x) for x in data.get("disabled", []) if len(x) == 2}
            except (OSError, ValueError, TypeError):
                self._disabled = set()

    def declare(self, instance_id: str, capability: str, *, schema: dict | None = None,
                unit: str | None = None, frame: str | None = None,
                completion_rule: str | None = None) -> dict:
        spec = {"instanceId": str(instance_id), "capability": str(capability),
                "schema": schema if isinstance(schema, dict) else {}, "unit": unit, "frame": frame,
                "completionRule": completion_rule}
        spec["digest"] = _digest(spec)
        with self._lock:
            self._specs[(spec["instanceId"], spec["capability"])] = spec
        return dict(spec)

    def digest_for(self, instance_id: str, capability: str) -> str | None:
        with self._lock:
            spec = self._specs.get((str(instance_id), str(capability)))
            return spec["digest"] if spec else None

    def set_enabled(self, instance_id: str, capability: str, enabled: bool) -> dict:
        key = (str(instance_id), str(capability))
        with self._lock:
            if key not in self._specs:
                raise KeyError(f"unknown capability {key}")
            if enabled:
                self._disabled.discard(key)
            else:
                self._disabled.add(key)
            self._persist_locked()
            return {"instanceId": key[0], "capability": key[1], "enabled": bool(enabled)}

    def _persist_locked(self) -> None:
        if not self._store_path:
            return
        try:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"disabled": [list(k) for k in sorted(self._disabled)]}
            self._store_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def describe(self, instance_id: str | None = None) -> list[dict]:
        """Live Describe: enabled capabilities only — disabled ones are hidden from the catalogue."""
        with self._lock:
            return [dict(spec) for (inst, cap), spec in sorted(self._specs.items())
                    if (instance_id is None or inst == instance_id) and (inst, cap) not in self._disabled]

    def check_write(self, instance_id: str, capability: str, contract_digest: str | None = None) -> tuple[bool, str, str | None]:
        key = (str(instance_id), str(capability))
        with self._lock:
            spec = self._specs.get(key)
            if spec is None:
                return False, f"unknown capability {key[0]}:{key[1]}", None
            if key in self._disabled:
                return False, f"capability {key[0]}:{key[1]} is disabled by the permission matrix", spec["digest"]
            if contract_digest is not None and contract_digest != spec["digest"]:
                return False, (f"contract digest mismatch for {key[1]}: pinned {contract_digest} "
                               f"!= live {spec['digest']}"), spec["digest"]
            return True, "ok", spec["digest"]

    def write(self, instance_id: str, capability: str, contract_digest: str | None = None,
              payload=None) -> dict:
        ok, reason, digest = self.check_write(instance_id, capability, contract_digest)
        return {"accepted": ok, "reason": reason, "digest": digest,
                "instanceId": str(instance_id), "capability": str(capability), "payload": payload}

    def write_batch(self, requests: list[dict]) -> dict:
        """All-or-nothing: any disabled / unknown / stale request rejects the whole batch."""
        for req in requests:
            inst = req.get("instanceId", INSTANCE_ROBOT)
            ok, reason, _ = self.check_write(inst, req.get("capability"), req.get("contractDigest"))
            if not ok:
                return {"accepted": False, "reason": f"batch rejected: {reason}", "rejected": dict(req),
                        "count": len(requests)}
        return {"accepted": True, "count": len(requests)}
