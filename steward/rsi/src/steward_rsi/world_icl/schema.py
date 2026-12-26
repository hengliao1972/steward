"""Structured schema and scope rendering for the native World-ICL branch of ``steward_rsi``."""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import time
from pathlib import Path
from typing import Any

WICL_METHOD = "wicl"
PLAYBOOK_FORMAT = "steward-wicl-playbook-v1"
MANIFEST_FORMAT = "steward-wicl-manifest-v1"
REHEARSAL_FORMAT = "steward-wicl-rehearsal-v1"
VALID_KINDS = ("rule", "trap", "recovery", "postcondition")
VALID_STATUSES = ("probation", "active", "retired")
SCOPE_GLOBAL = "GLOBAL"

_SCOPE_RE = re.compile(r"^(GLOBAL|(?:EMBODIMENT|SKILL):[a-z0-9_]+)$")
_ID_RE = re.compile(r"^[A-Z][A-Z0-9_-]{1,24}$")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_CITATION_TOKEN_RE = re.compile(r"\b(?:[A-Z](?:-[A-Z0-9]{1,8})?-\d{2,4}|(?:wicl|mem)-[0-9a-f]{12})\b")


def wicl_version_tag(version: int) -> str:
    """Format an integer revision number into a canonical WICL version tag (e.g. ``wicl-v2``)."""
    return f"wicl-v{int(version)}"


def default_wicl_dir(output_dir: Path) -> Path:
    """Default persistence directory for WICL artifacts under a run output root."""
    return Path(output_dir) / "wicl"


def default_playbook_path(output_dir: Path) -> Path:
    """Default WICL playbook path under a run output root."""
    return default_wicl_dir(output_dir) / "wicl_playbook.json"


def default_library_path(output_dir: Path) -> Path:
    """Default WICL workflow card library path under a run output root."""
    return default_wicl_dir(output_dir) / "wicl_library.json"


def read_wicl_manifest(manifest_path: Path) -> dict[str, Any] | None:
    """Read ``wicl_manifest.json`` safely in one read, returning ``None`` if absent or invalid."""
    mp = Path(manifest_path)
    if not mp.is_file():
        return None
    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def update_wicl_manifest_sections(
    manifest_path: Path,
    sections: dict[str, dict[str, Any]],
    *,
    publication: dict[str, Any] | None = None,
) -> Path:
    """Atomically upsert multiple artifact sections in ``wicl_manifest.json`` in one replace."""
    manifest = read_wicl_manifest(manifest_path) or {}
    manifest["method"] = WICL_METHOD
    manifest["format"] = MANIFEST_FORMAT
    manifest["updatedAt"] = round(time.time(), 3)
    for section, payload in sections.items():
        manifest[section] = payload
    if publication is not None:
        manifest["publication"] = publication
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def update_wicl_manifest(manifest_path: Path, section: str, payload: dict[str, Any]) -> Path:
    """Atomically upsert one artifact section (``playbook`` or ``library``) in ``wicl_manifest.json``.

    If a paired ``publication`` record already references ``section``, keeps that section's snapshot
    pointer synchronized so direct single-store saves remain coherent with manifest-first readers.
    """
    existing = read_wicl_manifest(manifest_path) or {}
    pub = existing.get("publication")
    new_pub: dict[str, Any] | None = None
    if isinstance(pub, dict):
        new_pub = dict(pub)
        if section == "playbook" and payload.get("snapshot"):
            new_pub["playbookVersion"] = payload.get("version")
            new_pub["playbookSnapshot"] = payload.get("snapshot")
            if payload.get("path"):
                new_pub["playbookPath"] = str(Path(payload["path"]).resolve())
        elif section == "library" and payload.get("snapshot"):
            new_pub["libraryVersion"] = payload.get("version")
            new_pub["librarySnapshot"] = payload.get("snapshot")
            if payload.get("path"):
                new_pub["libraryPath"] = str(Path(payload["path"]).resolve())
    return update_wicl_manifest_sections(manifest_path, {section: payload}, publication=new_pub)

# Capability-driven scope inference (strictly embodiment/skill families, never task/seed branching).
_EMBODIMENT_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("EMBODIMENT:bimanual", ("dual", "bimanual", "aloha", "viperx", "robotwin", "robotwin2", "piper", "rby1")),
    ("EMBODIMENT:humanoid", ("humanoid", "g1", "gr1", "rby1")),
    ("EMBODIMENT:mobile", ("mobile", "fetch", "omron", "kitchen", "robocasa", "steward-bot", "steward_bot", "rby1", "gr1")),
    ("EMBODIMENT:tabletop", ("tabletop", "fixed", "panda", "sawyer", "franka", "widowx", "google")),
)
_SKILL_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SKILL:articulated", ("open", "close", "drawer", "cabinet", "door", "fridge", "microwave", "faucet", "button", "press", "lever", "kitchen", "turn_on", "turn_off")),
    ("SKILL:pick_place", ("pick", "place", "put", "pnp", "retrieve", "retrieval", "swap", "stack", "insert", "insertion", "transfer", "cube", "bowl", "plate", "cup", "can", "apple", "bin", "basket", "assembly", "screw", "fasten")),
)
_CAMEL_LOWER_UPPER_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_CAMEL_ACRONYM_RE = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_ABBREV_PNP_RE = re.compile(r"(?<![A-Za-z])PnP(?=[A-Z0-9_\-]|$)")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def approx_tokens(text: str) -> int:
    """Fast stdlib token estimate (~4 chars per token, minimum 1 for non-empty strings)."""
    clean = (text or "").strip()
    if not clean:
        return 0
    return max(1, (len(clean) + 3) // 4)


def word_bag(text: str) -> set[str]:
    """Lowercased alphanumeric token set used for deduplication."""
    return set(_WORD_RE.findall((text or "").lower()))


def scope_tokens(text: str) -> list[str]:
    """Split identifiers into lowercase word tokens (camelCase, snake_case, kebab-case, paths).

    ``UnitreeG1PlaceAppleInBowl-v1`` -> ``[unitree, g1, place, apple, in, bowl, v1]``.
    """
    pre = _ABBREV_PNP_RE.sub("pnp ", text or "")
    spaced = _CAMEL_ACRONYM_RE.sub(" ", _CAMEL_LOWER_UPPER_RE.sub(" ", pre))
    return [t for t in _TOKEN_SPLIT_RE.split(spaced.lower()) if t]


def _keyword_hit(keyword: str, tokens: list[str], token_set: set[str]) -> bool:
    parts = scope_tokens(keyword)
    if not parts:
        return False
    if len(parts) == 1:
        kw = parts[0]
        return kw in token_set or f"{kw}s" in token_set or f"{kw}es" in token_set
    n = len(parts)
    return any(tokens[i:i + n] == parts for i in range(len(tokens) - n + 1))


def infer_scopes(
    *,
    embodiment: str = "",
    capabilities: str = "",
    extra_scopes: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Derive ordered context scopes (``GLOBAL`` first) from declarative body/capability hints.

    Hints match whole word tokens only (``bin`` never matches ``/usr/bin/python``; ``can`` never
    matches ``scans``). Pass benchmark/body/task identifiers, never shell commands or paths.
    """
    scopes: list[str] = [SCOPE_GLOBAL]
    tokens = scope_tokens(f"{embodiment} {capabilities}")
    token_set = set(tokens)
    for scope, keywords in (*_EMBODIMENT_HINTS, *_SKILL_HINTS):
        if scope not in scopes and any(_keyword_hit(kw, tokens, token_set) for kw in keywords):
            scopes.append(scope)
    for raw in extra_scopes:
        norm = str(raw or "").strip()
        if norm and _SCOPE_RE.match(norm) and norm not in scopes:
            scopes.append(norm)
    return scopes


def default_body_for_benchmark(benchmark: str) -> str:
    """Declarative default body profile of a built-in bench-driver adapter (``""`` if unknown)."""
    try:
        from ..bench_driver import PORT_SPECS
    except ImportError:  # pragma: no cover - partial installs
        return ""
    spec = PORT_SPECS.get(str(benchmark or "").strip())
    return spec.default_body if spec is not None else ""


def episode_scopes(
    benchmark: str,
    task: str,
    body: str = "",
    *,
    extra_scopes: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Scopes for one episode, inferred ONLY from ``(benchmark, task, body)`` identifiers."""
    body = body or default_body_for_benchmark(benchmark)
    return infer_scopes(embodiment=f"{benchmark} {body}", capabilities=task, extra_scopes=extra_scopes)


def extract_citations(text: str, valid_ids: set[str] | None = None) -> list[str]:
    """Extract ordered unique playbook entry IDs cited in assistant output or reasoning."""
    if not text:
        return []
    found: list[str] = []
    for match in _CITATION_TOKEN_RE.findall(text):
        if valid_ids is not None and match not in valid_ids:
            continue
        if match not in found:
            found.append(match)
    return found


@dataclasses.dataclass
class PlaybookEntry:
    """One atomic, typed World-ICL guidance item with lifecycle counters."""

    id: str
    scope: str
    kind: str
    when: str
    do: str
    check: str
    corrects: str = ""
    status: str = "probation"
    helpful: int = 0
    harmful: int = 0
    uncited_rounds: int = 0
    evidence: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "kind": self.kind,
            "when": self.when,
            "do": self.do,
            "check": self.check,
            "corrects": self.corrects,
            "status": self.status,
            "helpful": int(self.helpful),
            "harmful": int(self.harmful),
            "uncited_rounds": int(self.uncited_rounds),
            "evidence": list(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlaybookEntry":
        return cls(
            id=str(data["id"]).strip(),
            scope=str(data.get("scope", SCOPE_GLOBAL)).strip(),
            kind=str(data.get("kind", "rule")).strip().lower(),
            when=str(data.get("when", "")).strip(),
            do=str(data.get("do", "")).strip(),
            check=str(data.get("check", "")).strip(),
            corrects=str(data.get("corrects", "")).strip(),
            status=str(data.get("status", "probation")).strip().lower(),
            helpful=int(data.get("helpful", 0) or 0),
            harmful=int(data.get("harmful", 0) or 0),
            uncited_rounds=int(data.get("uncited_rounds", 0) or 0),
            evidence=[str(e) for e in (data.get("evidence") or [])],
        )

    def content_text(self) -> str:
        return f"{self.when} {self.do} {self.check}"

    def render_line(self) -> str:
        corr = f" [overrides {self.corrects}]" if self.corrects else ""
        return (
            f"- [{self.id}] ({self.kind}{corr}) "
            f"WHEN: {self.when} | DO: {self.do} | CHECK: {self.check}"
        )

    def approx_tokens(self) -> int:
        return approx_tokens(self.render_line())


@dataclasses.dataclass
class Playbook:
    """Versioned hierarchical World-ICL playbook with typed entries and bounded runtime params."""

    version: int = 1
    format: str = PLAYBOOK_FORMAT
    method: str = WICL_METHOD
    entries: list[PlaybookEntry] = dataclasses.field(default_factory=list)
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    history: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    @property
    def version_tag(self) -> str:
        return wicl_version_tag(self.version)

    def clone(self) -> "Playbook":
        return copy.deepcopy(self)

    def by_id(self) -> dict[str, PlaybookEntry]:
        return {e.id: e for e in self.entries}

    def active_entries(self, scopes: list[str] | tuple[str, ...] | None = None) -> list[PlaybookEntry]:
        allowed = set(scopes) if scopes is not None else None
        out = [
            e for e in self.entries
            if e.status in ("active", "probation") and (allowed is None or e.scope in allowed)
        ]
        # Prefer active over probation, higher net helpfulness first, then deterministic ID order.
        out.sort(key=lambda e: (
            0 if e.scope == SCOPE_GLOBAL else 1,
            0 if e.status == "active" else 1,
            -(e.helpful - e.harmful),
            e.id,
        ))
        return out

    def next_id(self, scope: str) -> str:
        if scope == SCOPE_GLOBAL:
            prefix = "G"
        elif scope.startswith("EMBODIMENT:"):
            tag = scope.split(":", 1)[1][:3].upper()
            prefix = f"E-{tag}"
        elif scope.startswith("SKILL:"):
            tag = scope.split(":", 1)[1][:3].upper()
            prefix = f"S-{tag}"
        else:
            prefix = "W"
        used = {e.id for e in self.entries}
        for n in range(1, 1000):
            cand = f"{prefix}-{n:02d}"
            if cand not in used:
                return cand
        raise ValueError(f"exhausted entry IDs for scope {scope!r}")

    def upsert(self, entry: PlaybookEntry) -> None:
        for idx, cur in enumerate(self.entries):
            if cur.id == entry.id:
                self.entries[idx] = entry
                return
        self.entries.append(entry)

    def render_context(
        self,
        scopes: list[str] | tuple[str, ...] | None = None,
        *,
        global_token_budget: int = 1200,
        scoped_token_budget: int = 700,
    ) -> tuple[str, list[str]]:
        """Render a compact, static, prefix-cache-friendly ICL block and return ``(text, included_ids)``."""
        selected_scopes = list(scopes) if scopes is not None else [SCOPE_GLOBAL]
        if SCOPE_GLOBAL not in selected_scopes:
            selected_scopes.insert(0, SCOPE_GLOBAL)

        active = self.active_entries(selected_scopes)
        if not active:
            return "", []

        by_scope: dict[str, list[PlaybookEntry]] = {}
        for entry in active:
            by_scope.setdefault(entry.scope, []).append(entry)

        included_ids: list[str] = []
        lines: list[str] = [
            f"[WORLD-ICL OPERATING PLAYBOOK {self.version_tag}]",
            (
                "MANDATORY run_code WRAPPER: "
                "await (async () => { const s = await tools.ego_state({}); console.log(s); return s; })() "
                "— NEVER write top-level const/let or top-level return across turns."
            ),
            "Optional prior experience (advisory only — prefer macro skills with arm omitted (or 'L'/'R' for dual-arm), "
            "judge relevance from live ego_state/ego_query, freely ignore or toggle via POST /ego/world_icl; cite applied IDs briefly):",
        ]

        # 1. Global scope under global_token_budget
        global_used = 0
        global_lines: list[str] = []
        for entry in by_scope.get(SCOPE_GLOBAL, []):
            line = entry.render_line()
            cost = approx_tokens(line)
            if global_used + cost > global_token_budget:
                continue
            global_lines.append(line)
            included_ids.append(entry.id)
            global_used += cost
        if global_lines:
            lines.append("## GLOBAL")
            lines.extend(global_lines)

        # 2. Scoped embodiment / skill families under scoped_token_budget (combined cap)
        scoped_used = 0
        for scope in selected_scopes:
            if scope == SCOPE_GLOBAL:
                continue
            entries = by_scope.get(scope, [])
            if not entries:
                continue
            section_lines: list[str] = []
            for entry in entries:
                line = entry.render_line()
                cost = approx_tokens(line)
                if scoped_used + cost > scoped_token_budget:
                    continue
                section_lines.append(line)
                included_ids.append(entry.id)
                scoped_used += cost
            if section_lines:
                lines.append(f"## {scope}")
                lines.extend(section_lines)

        if not included_ids:
            return "", []
        lines.append("[/WORLD-ICL OPERATING PLAYBOOK]")
        return "\n".join(lines), included_ids

    def render_markdown(self) -> str:
        """Human-readable archival view of the entire playbook (including retired entries)."""
        lines = [
            f"# Steward WICL Playbook ({self.version_tag})",
            "",
            f"- Method: `{self.method}`",
            f"- Format: `{self.format}`",
            f"- Entries: `{len(self.entries)}` "
            f"(active `{sum(1 for e in self.entries if e.status == 'active')}`, "
            f"probation `{sum(1 for e in self.entries if e.status == 'probation')}`, "
            f"retired `{sum(1 for e in self.entries if e.status == 'retired')}`)",
            "",
        ]
        by_scope: dict[str, list[PlaybookEntry]] = {}
        for entry in self.entries:
            by_scope.setdefault(entry.scope, []).append(entry)
        for scope in sorted(by_scope, key=lambda s: (0 if s == SCOPE_GLOBAL else 1, s)):
            lines.append(f"## {scope}")
            lines.append("")
            for e in by_scope[scope]:
                stats = f"status={e.status}, +{e.helpful}/-{e.harmful}, idle={e.uncited_rounds}"
                lines.append(f"- **`{e.id}`** (`{e.kind}`, {stats})")
                lines.append(f"  - WHEN: {e.when}")
                lines.append(f"  - DO: {e.do}")
                lines.append(f"  - CHECK: {e.check}")
                if e.corrects:
                    lines.append(f"  - OVERRIDES: `{e.corrects}`")
                if e.evidence:
                    lines.append(f"  - EVIDENCE: {', '.join(e.evidence[:4])}")
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "version": int(self.version),
            "version_tag": self.version_tag,
            "format": self.format,
            "entries": [e.to_dict() for e in self.entries],
            "params": dict(self.params),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Playbook":
        return cls(
            version=int(data.get("version", 1)),
            format=str(data.get("format", PLAYBOOK_FORMAT)),
            method=str(data.get("method") or WICL_METHOD),
            entries=[PlaybookEntry.from_dict(item) for item in (data.get("entries") or [])],
            params=dict(data.get("params") or {}),
            history=list(data.get("history") or []),
        )
