"""Canonical robot-type alias normalization and metadata JSON extraction.

Pure Python standard library only (zero ML/CV/MuJoCo imports).
Used by Stage 1 (`from_scratch_builder.py`) and the pipeline (`run_video_v2.py`)
to map dataset metadata hints to canonical robot assets safely, falling back to
visual identification whenever hints are absent or unrecognized.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SUPPORTED_CANONICAL_FAMILIES: tuple[str, ...] = (
    "unitree_g1",
    "franka_emika_panda",
    "aloha",
    "agilex_piper",
    "so_arm101",
)

SUPPORTED_ROUTES: tuple[str, ...] = (
    "unitree_g1",
    "franka",
    "aloha",
    "piper_dual",
    "piper_single",
    "so_arm101",
)

DEFAULT_TOPK_ROUTES: tuple[str, ...] = (
    "piper_single",
    "franka",
    "aloha",
    "piper_dual",
    "so_arm101",
    "unitree_g1",
)

ROUTE_TO_CANONICAL: dict[str, str] = {
    "unitree_g1": "unitree_g1",
    "franka": "franka_emika_panda",
    "aloha": "aloha",
    "piper_dual": "agilex_piper",
    "piper_single": "agilex_piper",
    "so_arm101": "so_arm101",
}

ROUTE_TO_EMBODIMENT: dict[str, str] = {
    "unitree_g1": "unitree_g1",
    "franka": "franka_panda",
    "aloha": "aloha",
    "piper_dual": "agilex_piper_dual",
    "piper_single": "agilex_piper_single",
    "so_arm101": "so_arm101",
}

_SENTINEL_UNSET = frozenset({"", "unknown", "none", "null", "auto", "unset", "n/a", "na"})
_DUAL_MODIFIERS = frozenset({"dual", "bimanual", "bi", "two", "2arm", "2arms", "double", "duo"})
_SINGLE_MODIFIERS = frozenset({"single", "solo", "one", "1arm", "mono", "left", "right", "follower"})
_UNITREE_OTHER_MODELS = frozenset({"h1", "h1_2", "go1", "go2", "b1", "b2", "a1", "z1", "r1"})

_METADATA_KEYS: tuple[str, ...] = (
    "robot_type",
    "robot_expected",
    "robot_family",
    "embodiment",
    "robot_name",
    "robot",
)
_METADATA_CONTAINERS: tuple[str, ...] = ("metadata", "info", "dataset", "config")


def _tokenize_hint(raw: str) -> tuple[str, list[str]]:
    # Split CamelCase first so e.g. UnitreeG1, FrankaPanda, MobileAloha, SOArm101 tokenize cleanly.
    s = raw.strip()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = s.lower()
    norm = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    tokens = [t for t in norm.split("_") if t]
    return norm, tokens


def _match_canonical_families(norm: str, tokens: list[str]) -> list[str]:
    tok_set = set(tokens)
    matched: list[str] = []

    # 1. Unitree G1 (strict token match on g1; never match unitree_g100 / unitree_go2 / unitree_h1 or rig1 / leg1)
    has_g1 = (
        "g1" in tok_set
        or bool(re.search(r"(?:^|_)unitree_g1(?:_|$)", norm))
    )
    if has_g1 and not (tok_set & _UNITREE_OTHER_MODELS):
        matched.append("unitree_g1")

    # 2. Franka Emika Panda
    has_franka = (
        bool(tok_set & {"franka", "panda"})
        or bool(re.search(r"(?:^|_)(?:franka|panda)(?:_|$)", norm))
    )
    if has_franka:
        matched.append("franka_emika_panda")

    # 3. ALOHA / Trossen ViperX 300s
    has_aloha = (
        bool(tok_set & {"aloha", "vx300", "vx300s", "viperx", "viperx300", "viperx300s"})
        or bool(re.search(r"(?:^|_)viper_?x(?:_?300s?)?(?:_|$)", norm))
        or bool(re.search(r"(?:^|_)vx_?300s?(?:_|$)", norm))
    )
    if has_aloha:
        matched.append("aloha")

    # 4. AgileX Piper (single or dual/bimanual)
    has_piper = (
        bool(tok_set & {"piper", "piperx"})
        or bool(re.search(r"(?:^|_)piper(?:x)?(?:_|$)", norm))
    )
    if has_piper:
        matched.append("agilex_piper")

    # 5. SO-100 / SO-101 desktop hobby arm
    has_so101 = (
        bool(tok_set & {"so101", "so100", "soarm101", "soarm100"})
        or bool(re.search(r"(?:^|_)so_?(?:arm_?)?10[01](?:_|$)", norm))
    )
    if has_so101:
        matched.append("so_arm101")

    return matched


def normalize_robot_hint(raw: Any) -> dict[str, Any]:
    """Map an arbitrary robot-type string to canonical family, launcher route, and compiler embodiment.

    Never raises on unknown, empty, or non-string inputs; returns `matched=False` with
    `canonical="unknown"` so callers can safely fall back to visual identification.
    """
    if not isinstance(raw, str):
        return {
            "raw": None if raw is None else str(raw),
            "canonical": "unknown",
            "route": "unknown",
            "embodiment": "unknown",
            "arm_count": "unclear",
            "arm_mode": "exact",
            "matched": False,
            "reason": "empty_hint" if raw is None else "non_string_hint",
        }

    raw_stripped = raw.strip()
    if not raw_stripped:
        return {
            "raw": raw_stripped,
            "canonical": "unknown",
            "route": "unknown",
            "embodiment": "unknown",
            "arm_count": "unclear",
            "arm_mode": "exact",
            "matched": False,
            "reason": "empty_hint",
        }

    norm, tokens = _tokenize_hint(raw_stripped)
    if norm in _SENTINEL_UNSET or not tokens:
        return {
            "raw": raw_stripped,
            "canonical": "unknown",
            "route": "unknown",
            "embodiment": "unknown",
            "arm_count": "unclear",
            "arm_mode": "exact",
            "matched": False,
            "reason": "sentinel_unset",
        }

    hits = _match_canonical_families(norm, tokens)
    if len(hits) == 0:
        return {
            "raw": raw_stripped,
            "canonical": "unknown",
            "route": "unknown",
            "embodiment": "unknown",
            "arm_count": "unclear",
            "arm_mode": "exact",
            "matched": False,
            "reason": "unrecognized_hint",
        }
    if len(hits) > 1:
        return {
            "raw": raw_stripped,
            "canonical": "unknown",
            "route": "unknown",
            "embodiment": "unknown",
            "arm_count": "unclear",
            "arm_mode": "exact",
            "matched": False,
            "reason": f"ambiguous_multi_family_hint:{','.join(hits)}",
        }

    canonical = hits[0]
    tok_set = set(tokens)
    arm_mode = "exact"
    if canonical == "unitree_g1":
        route = "unitree_g1"
        emb = "unitree_g1"
        arm_count = "two"
    elif canonical == "franka_emika_panda":
        route = "franka"
        emb = "franka_panda"
        arm_count = "one"
    elif canonical == "aloha":
        route = "aloha"
        emb = "aloha"
        arm_count = "two"
    elif canonical == "so_arm101":
        route = "so_arm101"
        emb = "so_arm101"
        arm_count = "one"
    else:
        # agilex_piper: strict token modifiers; reject contradictory single+dual hints
        is_dual = bool(tok_set & _DUAL_MODIFIERS)
        is_single = bool(tok_set & _SINGLE_MODIFIERS)
        if is_dual and is_single:
            return {
                "raw": raw_stripped,
                "canonical": "unknown",
                "route": "unknown",
                "embodiment": "unknown",
                "arm_count": "unclear",
                "arm_mode": "exact",
                "matched": False,
                "reason": "conflicting_arm_count_modifiers",
            }
        if is_dual:
            route = "piper_dual"
            emb = "agilex_piper_dual"
            arm_count = "two"
            arm_mode = "exact"
        elif is_single:
            route = "piper_single"
            emb = "agilex_piper_single"
            arm_count = "one"
            arm_mode = "exact"
        else:
            route = "piper_single"
            emb = "agilex_piper_single"
            arm_count = "unclear"
            arm_mode = "piper_any"

    return {
        "raw": raw_stripped,
        "canonical": canonical,
        "route": route,
        "embodiment": emb,
        "arm_count": arm_count,
        "arm_mode": arm_mode,
        "matched": True,
        "reason": "canonical_alias_match",
    }


def normalize_robot_family(raw: Any) -> str:
    """Return canonical robot family bucket or 'unknown'."""
    return str(normalize_robot_hint(raw)["canonical"])


def _extract_from_mapping(obj: dict[str, Any], prefix: str = "") -> tuple[str | None, str | None]:
    for key in _METADATA_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), f"{prefix}{key}"
        if key == "robot" and isinstance(val, dict):
            for sub_key in ("type", "robot_type", "name", "family", "embodiment"):
                sub_val = val.get(sub_key)
                if isinstance(sub_val, str) and sub_val.strip():
                    return sub_val.strip(), f"{prefix}robot.{sub_key}"
    return None, None


def extract_robot_hint_from_metadata(metadata_path: Path | str) -> dict[str, Any]:
    """Read raw robot hint string from a JSON metadata file without crashing on malformed or unreadable paths."""
    try:
        p = Path(metadata_path)
        if not p.is_file():
            return {"raw": None, "metadata_key": None, "error": "metadata_file_missing"}
        raw_text = p.read_text(encoding="utf-8")
    except OSError as exc:
        return {"raw": None, "metadata_key": None, "error": f"metadata_io_error:{type(exc).__name__}"}
    except Exception as exc:
        return {"raw": None, "metadata_key": None, "error": f"metadata_read_error:{type(exc).__name__}"}
    try:
        obj = json.loads(raw_text)
    except Exception as exc:
        return {"raw": None, "metadata_key": None, "error": f"metadata_json_invalid:{type(exc).__name__}"}
    if not isinstance(obj, dict):
        return {"raw": None, "metadata_key": None, "error": "metadata_not_json_object"}

    raw_val, key_path = _extract_from_mapping(obj)
    if raw_val is not None:
        return {"raw": raw_val, "metadata_key": key_path, "error": None}
    for container_key in _METADATA_CONTAINERS:
        sub = obj.get(container_key)
        if isinstance(sub, dict):
            raw_val, key_path = _extract_from_mapping(sub, prefix=f"{container_key}.")
            if raw_val is not None:
                return {"raw": raw_val, "metadata_key": key_path, "error": None}
    return {"raw": None, "metadata_key": None, "error": "metadata_robot_key_not_found"}


def resolve_robot_hint(
    *,
    robot_hint: str | None = None,
    metadata_json: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve optional CLI `--robot-hint` and/or `--metadata-json` into a normalized audit spec.

    Explicit non-empty `--robot-hint` takes precedence over `--metadata-json`.
    Missing/invalid metadata files or unrecognized hint strings never crash; they yield
    `matched=False` so Stage 1 safely falls back to vision + Top-K backtracking.
    """
    raw_hint: str | None = None
    from_metadata = False
    metadata_key: str | None = None
    metadata_error: str | None = None

    if isinstance(robot_hint, str) and robot_hint.strip():
        raw_hint = robot_hint.strip()
    elif metadata_json is not None:
        meta = extract_robot_hint_from_metadata(metadata_json)
        raw_hint = meta.get("raw")
        metadata_key = meta.get("metadata_key")
        metadata_error = meta.get("error")
        from_metadata = raw_hint is not None

    norm = normalize_robot_hint(raw_hint)
    provided = raw_hint is not None
    unrecognized = bool(provided and not norm["matched"])
    return {
        "provided": provided,
        "from_metadata_json": from_metadata,
        "metadata_key": metadata_key,
        "metadata_error": metadata_error,
        "raw": raw_hint,
        "canonical": norm["canonical"],
        "route": norm["route"],
        "embodiment": norm["embodiment"],
        "arm_count": norm["arm_count"],
        "arm_mode": norm["arm_mode"],
        "matched": bool(norm["matched"]),
        "unrecognized": unrecognized,
        "reason": norm["reason"],
    }
