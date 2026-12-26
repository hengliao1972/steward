"""Monitor: an objective, task-agnostic chronicle of scene changes (XR-Harness analogue).

The Monitor only *records*.  It watches the scene snapshot stream and writes a short running
chronicle of what changed (appeared / moved / changed / vanished / unclear), never commands and
never judges completion.  The planner (Brain) reads the chronicle instead of raw frames, and
takes **one fresh Read** (see ``observation_meta`` / runtime ``fresh_read``) when it must decide
something about the right now.

Entries are O(1) per change and bounded by ``max_entries``; unchanged frames add nothing, so a
long run compresses to a small chronicle instead of a growing frame log.
"""

from __future__ import annotations

from collections import deque


class MonitorChronicle:
    def __init__(self, max_entries: int = 500, window: int = 20, position_tol_m: float = 0.02):
        self.entries: deque[dict] = deque(maxlen=int(max_entries))
        self.window = int(window)
        self._tol = float(position_tol_m)
        self._last: dict[str, dict] = {}
        self._seq = 0

    def _append(self, entry: dict) -> None:
        self._seq += 1
        entry["seq"] = self._seq
        self.entries.append(entry)

    @staticmethod
    def _dist(a, b) -> float | None:
        if a is None or b is None:
            return None
        try:
            return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=False)) ** 0.5
        except (TypeError, ValueError):
            return None

    def observe(self, stamp: float, objects) -> int:
        """Diff ``objects`` against the last seen snapshot; append one entry per change. Returns entries added."""
        t = round(float(stamp), 2)
        seen: set[str] = set()
        added = 0
        for obj in objects:
            oid = str(obj.get("id"))
            if not oid:
                continue
            seen.add(oid)
            category = str(obj.get("category") or "")
            position = obj.get("position")
            last = self._last.get(oid)
            if last is None:
                entry = {"t": t, "event": "appeared", "entity": oid, "category": category}
                existence = obj.get("existence")
                if existence is not None and float(existence) < 0.5:
                    entry["unclear"] = f"low existence {float(existence):.2f}"
                self._append(entry)
                added += 1
            else:
                moved = self._dist(position, last.get("position"))
                changed = bool(category) and category != last.get("category")
                if changed:
                    entry = {"t": t, "event": "changed", "entity": oid, "category": category}
                    if last.get("category"):
                        entry["fromCategory"] = last["category"]
                    self._append(entry)
                    added += 1
                elif moved is not None and moved > self._tol:
                    self._append({"t": t, "event": "moved", "entity": oid,
                                  "category": category or last.get("category"), "movedM": round(moved, 3)})
                    added += 1
            if obj.get("uncertain") is True:
                self._append({"t": t, "event": "unclear", "entity": oid, "category": category,
                              "detail": str(obj.get("detail") or "observation marked uncertain")})
                added += 1
            self._last[oid] = {"category": category, "position": list(position) if position is not None else None}
        for oid in [k for k in self._last if k not in seen]:
            old = self._last.pop(oid)
            self._append({"t": t, "event": "vanished", "entity": oid, "category": old.get("category")})
            added += 1
        return added

    def since(self, seq: int = 0, limit: int | None = None) -> list[dict]:
        out = [dict(e) for e in self.entries if e["seq"] > int(seq)]
        return out[:limit] if limit else out

    def digest(self, last_n: int | None = None) -> list[str]:
        """The chronicle as short objective lines (the compact context the planner reads)."""
        entries = list(self.entries)[-int(last_n if last_n is not None else self.window):]
        lines = []
        for e in entries:
            if e["event"] == "appeared":
                extra = f"; unclear: {e['unclear']}" if e.get("unclear") else ""
                lines.append(f"t={e['t']}: {e['entity']} ({e.get('category')}) appeared{extra}")
            elif e["event"] == "moved":
                lines.append(f"t={e['t']}: {e['entity']} moved {e.get('movedM')} m")
            elif e["event"] == "changed":
                lines.append(f"t={e['t']}: {e['entity']} became {e.get('category')} (was {e.get('fromCategory')})")
            elif e["event"] == "vanished":
                lines.append(f"t={e['t']}: {e['entity']} vanished")
            elif e["event"] == "unclear":
                lines.append(f"t={e['t']}: {e['entity']} unclear ({e.get('detail')})")
        return lines

    def summary(self, last_n: int | None = None) -> dict:
        lines = self.digest(last_n)
        return {"count": len(self.entries), "lastSeq": self._seq, "window": len(lines),
                "text": "\n".join(lines),
                "unclear": [dict(e) for e in self.entries if e["event"] == "unclear"][-5:]}
