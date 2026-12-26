"""Conditional falsifiable experience card store (clean-room implementation inspired by Agentic SnowBall).

Hardened guarantees:
- All returned cards are `copy.deepcopy(...)` snapshots (callers cannot mutate internal state).
- Before every write, re-checks on-disk `frozen` flag to block stale-instance concurrent overwrites.
- Uses atomic temp-file + `os.replace` writes to prevent partial JSON corruption.
- Deduplicates `run_id` entries in both `supporting_evidence` and `counter_evidence`.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


class FrozenStoreError(RuntimeError):
    """Raised when attempting to mutate a frozen experience store during held-out evaluation."""


class ExperienceStore:
    def __init__(self, store_path: Path) -> None:
        self.store_path = Path(store_path)
        self._data: dict[str, Any] = {"frozen": False, "cards": {}}
        if self.store_path.exists():
            self._data = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._data.setdefault("frozen", False)
            self._data.setdefault("cards", {})

    def _is_disk_frozen(self) -> bool:
        if not self.store_path.exists():
            return False
        try:
            disk = json.loads(self.store_path.read_text(encoding="utf-8"))
            if not isinstance(disk, dict):
                raise ValueError("ExperienceStore root must be a JSON object")
            return bool(disk.get("frozen", False))
        except Exception as exc:
            raise FrozenStoreError(
                f"Failed to verify freeze state of {self.store_path}; failing closed: {exc}"
            ) from exc

    @property
    def frozen(self) -> bool:
        return bool(self._data.get("frozen", False)) or self._is_disk_frozen()

    def _save(self, *, allow_frozen_transition: bool = False) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.store_path.with_suffix(self.store_path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if (not allow_frozen_transition) and self._is_disk_frozen():
                    raise FrozenStoreError(
                        f"ExperienceStore {self.store_path} is frozen on disk; writes are forbidden."
                    )
                payload = json.dumps(self._data, indent=2) + "\n"
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".exp_store_", suffix=".tmp", dir=str(self.store_path.parent)
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(payload)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp_name, self.store_path)
                finally:
                    if os.path.exists(tmp_name):
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _recompute_confidence(card: dict[str, Any]) -> float:
        n_sup = len(card.get("supporting_evidence") or [])
        n_cnt = len(card.get("counter_evidence") or [])
        return round((n_sup + 1.0) / (n_sup + n_cnt + 2.0), 4)

    def freeze_store(self) -> None:
        """Freeze store so held-out evaluations cannot leak or mutate experience cards."""
        self._data["frozen"] = True
        for card in self._data["cards"].values():
            card["frozen"] = True
        self._save(allow_frozen_transition=True)

    def unfreeze_store(self) -> None:
        self._data["frozen"] = False
        for card in self._data["cards"].values():
            card["frozen"] = False
        self._save(allow_frozen_transition=True)

    def record_card(
        self,
        card_id: str,
        applicable_conditions: dict[str, Any],
        recommended_action: str,
        supporting_run_id: str,
        supporting_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        if self.frozen:
            raise FrozenStoreError(f"ExperienceStore {self.store_path} is frozen; writes are forbidden.")
        cards = self._data["cards"]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ev_entry = {
            "run_id": str(supporting_run_id),
            "metrics": copy.deepcopy(dict(supporting_metrics)),
            "timestamp": now,
        }
        if card_id in cards:
            card = cards[card_id]
            if card.get("frozen"):
                raise FrozenStoreError(f"Card {card_id} is frozen.")
            existing_ids = {str(e.get("run_id")) for e in card["supporting_evidence"]}
            if str(supporting_run_id) not in existing_ids:
                card["supporting_evidence"].append(ev_entry)
            card["recommended_action"] = recommended_action
            card["applicable_conditions"].update(copy.deepcopy(applicable_conditions))
        else:
            card = {
                "card_id": card_id,
                "applicable_conditions": copy.deepcopy(dict(applicable_conditions)),
                "recommended_action": recommended_action,
                "supporting_evidence": [ev_entry],
                "counter_evidence": [],
                "confidence": 0.6667,
                "frozen": False,
                "created_at": now,
            }
            cards[card_id] = card
        card["confidence"] = self._recompute_confidence(card)
        self._save()
        return copy.deepcopy(card)

    def add_counter_evidence(
        self,
        card_id: str,
        run_id: str,
        metrics: dict[str, Any],
        reason: str = "",
    ) -> dict[str, Any]:
        if self.frozen:
            raise FrozenStoreError(f"ExperienceStore {self.store_path} is frozen; writes are forbidden.")
        cards = self._data["cards"]
        if card_id not in cards:
            raise KeyError(f"Unknown card_id: {card_id}")
        card = cards[card_id]
        if card.get("frozen"):
            raise FrozenStoreError(f"Card {card_id} is frozen.")
        existing_ids = {str(e.get("run_id")) for e in card["counter_evidence"]}
        if str(run_id) not in existing_ids:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            card["counter_evidence"].append({
                "run_id": str(run_id),
                "metrics": copy.deepcopy(dict(metrics)),
                "reason": reason,
                "timestamp": now,
            })
        card["confidence"] = self._recompute_confidence(card)
        self._save()
        return copy.deepcopy(card)

    def query_cards(
        self,
        context: dict[str, Any],
        *,
        min_confidence: float = 0.50,
    ) -> list[dict[str, Any]]:
        """Return deep-copied matching cards sorted by confidence descending."""
        matches: list[dict[str, Any]] = []
        for card in self._data["cards"].values():
            if float(card.get("confidence", 0.0)) < min_confidence:
                continue
            conds = card.get("applicable_conditions") or {}
            ok = True
            for k, expected in conds.items():
                if k not in context:
                    ok = False
                    break
                actual = context[k]
                if isinstance(expected, list):
                    if actual not in expected:
                        ok = False
                        break
                elif actual != expected:
                    ok = False
                    break
            if ok:
                matches.append(copy.deepcopy(card))
        matches.sort(key=lambda c: (-float(c.get("confidence", 0.0)), -len(c.get("supporting_evidence") or [])))
        return matches
