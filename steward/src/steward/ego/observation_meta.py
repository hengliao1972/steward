"""Observation provenance and time gating (RAP-style).

Every observation carries its source timestamp, clock id, coordinate-frame id and cross-stream
skew.  Consumers accept it only when:
    source_ts - now <= FUTURE_LIMIT_S (50 ms)        — not from the future
    now - source_ts <= max_age_s                     — fresh enough for the decision
    |skew| <= MAX_SKEW_S (100 ms)                    — streams agree within the gate
"""

from __future__ import annotations

FUTURE_LIMIT_S = 0.05
MAX_SKEW_S = 0.10
DEFAULT_MAX_AGE_S = 2.0


def observation(source: str, source_ts, *, clock_id: str, frame_id: str, skew_s: float = 0.0) -> dict:
    """Build the provenance block attached to a sensor observation."""
    return {"source": str(source),
            "sourceTs": None if source_ts is None else round(float(source_ts), 4),
            "clockId": str(clock_id), "frameId": str(frame_id),
            "skewS": round(abs(float(skew_s)), 4)}


def gate(meta: dict | None, now: float, *, max_age_s: float = DEFAULT_MAX_AGE_S,
         future_limit_s: float = FUTURE_LIMIT_S, max_skew_s: float = MAX_SKEW_S) -> tuple[bool, str]:
    """Time-gate one observation; returns ``(accepted, reason)``."""
    if not isinstance(meta, dict):
        return False, "missing provenance"
    for key in ("sourceTs", "clockId", "frameId"):
        if meta.get(key) in (None, ""):
            return False, f"missing provenance field {key}"
    try:
        ts, now = float(meta["sourceTs"]), float(now)
        skew = abs(float(meta.get("skewS") or 0.0))
    except (TypeError, ValueError):
        return False, "malformed provenance timestamp"
    if ts - now > future_limit_s:
        return False, f"observation is {ts - now:.3f}s in the future (> {future_limit_s}s)"
    age = now - ts
    if age > max_age_s:
        return False, f"stale observation: age {age:.3f}s > {max_age_s}s"
    if skew > max_skew_s:
        return False, f"cross-stream skew {skew:.3f}s > {max_skew_s}s"
    return True, "accepted"


def entity_meta(entity, *, clock_id: str = "world-sim", frame_id: str = "world") -> dict:
    """Provenance of an Ego-State entity's pose estimate (``pose.t`` is the observation time)."""
    pose = getattr(entity, "pose", None)
    return observation("es-pose", getattr(pose, "t", None), clock_id=clock_id, frame_id=frame_id)


def gate_entities(entities, now: float, *, max_age_s: float = DEFAULT_MAX_AGE_S,
                  future_limit_s: float = FUTURE_LIMIT_S, max_skew_s: float = MAX_SKEW_S) -> dict[str, dict]:
    """Gate a batch of ES entities; returns ``{entity_id: {accepted, reason, meta}}`` for rejects and accepts."""
    out = {}
    for ent in entities:
        meta = entity_meta(ent)
        ok, reason = gate(meta, now, max_age_s=max_age_s, future_limit_s=future_limit_s, max_skew_s=max_skew_s)
        out[getattr(ent, "id", str(ent))] = {"accepted": ok, "reason": reason, "meta": meta}
    return out
