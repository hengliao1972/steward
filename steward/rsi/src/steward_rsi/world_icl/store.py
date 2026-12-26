"""Versioned persistence, candidate cloning, atomic merge, and citation lifecycle for World-ICL."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

from .bootstrap import build_foundation_playbook
from .linter import LintViolation, lint_playbook
from .schema import (
    WICL_METHOD,
    Playbook,
    default_library_path,
    default_playbook_path,
    read_wicl_manifest,
    update_wicl_manifest,
    wicl_version_tag,
)


@dataclasses.dataclass(frozen=True)
class PairedOutcome:
    """One paired baseline-vs-candidate episode outcome with the entry IDs cited during the run."""

    key: tuple[str, str, int, str]  # (benchmark, task, seed, renderer)
    baseline_pass: bool
    candidate_pass: bool
    cited_ids: tuple[str, ...] = ()


def update_lifecycle(
    playbook: Playbook,
    outcomes: list[PairedOutcome],
    *,
    min_retire_counts: int = 3,
    max_idle_rounds: int = 2,
    keep_foundation_active: bool = True,
) -> dict[str, list[str]]:
    """Update citation-tracked ``helpful``/``harmful``/``uncited_rounds`` and transition statuses.

    Transitions:
    - ``probation`` -> ``active`` when ``helpful > harmful`` and ``helpful >= 1``.
    - ``probation`` / ``active`` -> ``retired`` when ``harmful > helpful`` with
      ``helpful + harmful >= min_retire_counts``, or when ``uncited_rounds >= max_idle_rounds``
      (foundation entries are protected from idle retirement if ``keep_foundation_active`` is True).
    """
    cited_any: set[str] = set()
    helpful_delta: dict[str, int] = {}
    harmful_delta: dict[str, int] = {}

    for out in outcomes:
        cited = set(out.cited_ids)
        cited_any.update(cited)
        gained = (not out.baseline_pass) and out.candidate_pass
        lost = out.baseline_pass and (not out.candidate_pass)
        for eid in cited:
            if gained:
                helpful_delta[eid] = helpful_delta.get(eid, 0) + 1
            elif lost:
                harmful_delta[eid] = harmful_delta.get(eid, 0) + 1

    promoted: list[str] = []
    retired: list[str] = []

    for entry in playbook.entries:
        if entry.status == "retired":
            continue
        is_foundation = any(ev.startswith("foundation:") for ev in entry.evidence)
        entry.helpful += helpful_delta.get(entry.id, 0)
        entry.harmful += harmful_delta.get(entry.id, 0)
        if entry.id in cited_any:
            entry.uncited_rounds = 0
        else:
            entry.uncited_rounds += 1

        total_votes = entry.helpful + entry.harmful
        if entry.harmful > entry.helpful and total_votes >= min_retire_counts:
            entry.status = "retired"
            retired.append(entry.id)
        elif (not is_foundation or not keep_foundation_active) and entry.uncited_rounds >= max_idle_rounds:
            entry.status = "retired"
            retired.append(entry.id)
        elif entry.status == "probation" and entry.helpful > entry.harmful and entry.helpful >= 1:
            entry.status = "active"
            promoted.append(entry.id)

    return {"promoted": promoted, "retired": retired}


class PlaybookStore:
    """Disk-backed versioned store with isolated candidate caches and lint-guarded atomic commits."""

    def __init__(self, path: Path, *, bootstrap_foundation: bool = True):
        self.path = Path(path)
        self.bootstrap_foundation = bootstrap_foundation

    @property
    def markdown_path(self) -> Path:
        return self.path.with_suffix(".md")

    @property
    def manifest_path(self) -> Path:
        return self.path.parent / "wicl_manifest.json"

    def snapshot_path(self, version: int) -> Path:
        return self.path.parent / "snapshots" / f"{self.path.stem}_v{int(version)}.json"

    def _manifest_snapshot_path(self) -> Path | None:
        manifest = read_wicl_manifest(self.manifest_path)
        if not manifest:
            return None
        target_res = self.path.resolve()
        pub = manifest.get("publication")
        if isinstance(pub, dict):
            pub_path = pub.get("playbookPath")
            pub_snap = pub.get("playbookSnapshot")
            if pub_path and pub_snap and Path(pub_path).resolve() == target_res:
                sp = Path(pub_snap)
                if sp.is_file():
                    return sp
        sec = manifest.get("playbook")
        if isinstance(sec, dict):
            sec_path = sec.get("path")
            sec_snap = sec.get("snapshot")
            if sec_path and sec_snap and Path(sec_path).resolve() == target_res:
                sp = Path(sec_snap)
                if sp.is_file():
                    return sp
        return None

    def load(self) -> Playbook:
        snap = self._manifest_snapshot_path()
        if snap is not None:
            return Playbook.from_dict(json.loads(snap.read_text(encoding="utf-8")))
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return Playbook.from_dict(data)
        if self.bootstrap_foundation:
            pb = build_foundation_playbook()
            self.save(pb)
            return pb
        return Playbook(version=1)

    def save(self, playbook: Playbook) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(playbook.to_dict(), indent=2, ensure_ascii=False) + "\n"
        # Write immutable snapshot first, then convenience files, then switch manifest pointer last.
        snap = self.snapshot_path(playbook.version)
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap_tmp = snap.with_suffix(".json.tmp")
        snap_tmp.write_text(serialized, encoding="utf-8")
        snap_tmp.replace(snap)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(serialized, encoding="utf-8")
        tmp.replace(self.path)
        self.markdown_path.write_text(playbook.render_markdown(), encoding="utf-8")
        update_wicl_manifest(
            self.manifest_path,
            "playbook",
            {
                "version": playbook.version,
                "versionTag": playbook.version_tag,
                "format": playbook.format,
                "path": str(self.path),
                "markdown": str(self.markdown_path),
                "snapshot": str(snap),
                "active": sum(1 for e in playbook.entries if e.status == "active"),
                "probation": sum(1 for e in playbook.entries if e.status == "probation"),
                "retired": sum(1 for e in playbook.entries if e.status == "retired"),
            },
        )
        return self.path

    def clone_candidate(self, base: Playbook, out_dir: Path, label: str = "candidate") -> tuple[Playbook, Path]:
        """Create an isolated candidate playbook copy ``C = copy(M)`` under ``out_dir``."""
        cand = base.clone()
        out_dir.mkdir(parents=True, exist_ok=True)
        cand_path = out_dir / f"wicl_{label}_playbook.json"
        cand_path.write_text(json.dumps(cand.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return cand, cand_path

    def commit_candidate(
        self,
        base: Playbook,
        candidate: Playbook,
        *,
        summary: dict[str, Any],
        strict_lint: bool = True,
        global_token_budget: int = 1200,
        scoped_token_budget: int = 700,
        task_re: Any = None,
    ) -> tuple[Playbook, list[LintViolation]]:
        """Lint and atomically commit a verified candidate ``C -> M`` with bumped version."""
        viols = lint_playbook(
            candidate,
            global_token_budget=global_token_budget,
            scoped_token_budget=scoped_token_budget,
            previous=base,
            task_re=task_re,
        )
        if strict_lint and viols:
            return base, viols
        merged = candidate.clone()
        merged.version = int(base.version) + 1
        merged.history.append({
            "ts": round(time.time(), 3),
            "method": WICL_METHOD,
            "from_version": int(base.version),
            "to_version": merged.version,
            "from_version_tag": wicl_version_tag(base.version),
            "to_version_tag": merged.version_tag,
            **summary,
        })
        self.save(merged)
        return merged, viols


def _load_pair_from_manifest(
    manifest: dict[str, Any],
    pb_path: Path,
    seed_lib_path: Path | None,
    want_lib: bool,
) -> tuple[Playbook, Any | None] | None:
    """Resolve ``(playbook, library)`` coherently from one already-parsed ``wicl_manifest.json`` dict."""
    from .library import WorkflowLibrary

    pb_target = pb_path.resolve()
    lib_target = seed_lib_path.resolve() if seed_lib_path is not None else None

    # 1. Preferred: paired atomic `publication` record.
    pub = manifest.get("publication")
    if isinstance(pub, dict):
        pub_pb_path = pub.get("playbookPath")
        pub_pb_snap = pub.get("playbookSnapshot")
        pb_matches = bool(pub_pb_path and Path(pub_pb_path).resolve() == pb_target)
        if pb_matches and pub_pb_snap and Path(pub_pb_snap).is_file():
            if not want_lib:
                pb_obj = Playbook.from_dict(json.loads(Path(pub_pb_snap).read_text(encoding="utf-8")))
                return pb_obj, None
            pub_lib_snap = pub.get("librarySnapshot")
            pub_lib_path = pub.get("libraryPath")
            pub_seed_path = pub.get("seedLibraryPath")
            lib_matches = bool(
                lib_target is not None
                and (
                    (pub_lib_path and Path(pub_lib_path).resolve() == lib_target)
                    or (pub_seed_path and Path(pub_seed_path).resolve() == lib_target)
                )
            )
            if lib_matches and pub_lib_snap and Path(pub_lib_snap).is_file():
                pb_obj = Playbook.from_dict(json.loads(Path(pub_pb_snap).read_text(encoding="utf-8")))
                lib_obj = WorkflowLibrary.from_dict(json.loads(Path(pub_lib_snap).read_text(encoding="utf-8")))
                return pb_obj, lib_obj

    # 2. Fallback within the same single manifest dict: paired `playbook` + `library` section snapshots
    #    (e.g. right after initial v1 store bootstrap before any rehearsal publication has occurred).
    pb_sec = manifest.get("playbook")
    if isinstance(pb_sec, dict):
        sec_pb_path = pb_sec.get("path")
        sec_pb_snap = pb_sec.get("snapshot")
        if sec_pb_path and sec_pb_snap and Path(sec_pb_path).resolve() == pb_target and Path(sec_pb_snap).is_file():
            if not want_lib:
                pb_obj = Playbook.from_dict(json.loads(Path(sec_pb_snap).read_text(encoding="utf-8")))
                return pb_obj, None
            lib_sec = manifest.get("library")
            if isinstance(lib_sec, dict) and lib_target is not None:
                sec_lib_path = lib_sec.get("path")
                sec_lib_snap = lib_sec.get("snapshot")
                if sec_lib_path and sec_lib_snap and Path(sec_lib_path).resolve() == lib_target and Path(sec_lib_snap).is_file():
                    pb_obj = Playbook.from_dict(json.loads(Path(sec_pb_snap).read_text(encoding="utf-8")))
                    lib_obj = WorkflowLibrary.from_dict(json.loads(Path(sec_lib_snap).read_text(encoding="utf-8")))
                    return pb_obj, lib_obj

    return None


def load_published_wicl_pair(
    cfg: Any,
    *,
    playbook_path: Path | None = None,
    library_path: Path | None = None,
    include_library: bool | None = None,
) -> tuple[Playbook, Any | None]:
    """Coherently load ``(playbook, library)`` from ONE atomic ``wicl_manifest.json`` publication pointer.

    Resolves the single canonical manifest next to the active playbook path once, so concurrent
    readers observe either the previous revision pair or the next revision pair — never mixed
    versions. Protects the no-manifest fallback with a seqlock consistency check and retry so a
    concurrent first publication between the playbook and library reads can never return a torn pair.
    Also resolves published revisions derived from a read-only seed profile library
    (via ``publication.seedLibraryPath``) without mutating the seed profile.
    """
    from .library import WorkflowLibraryStore

    from ..config import BUNDLED_LIBRARY

    wcfg = cfg.world_icl
    if (wcfg.mode == "inject_only" and wcfg.library_path == BUNDLED_LIBRARY and not wcfg.playbook_path
            and playbook_path is None and library_path is None and include_library is not False):
        # An earlier rehearsal in the same output directory cannot change the V0 inference baseline.
        return Playbook(version=1), WorkflowLibraryStore(BUNDLED_LIBRARY, bootstrap_foundation=False).load()
    pb_path = Path(playbook_path or wcfg.playbook_path or default_playbook_path(cfg.output_dir))
    want_lib = (wcfg.stage == "b") if include_library is None else bool(include_library)
    seed_lib_path = (
        Path(library_path or wcfg.library_path or default_library_path(cfg.output_dir))
        if want_lib
        else None
    )
    manifest_path = pb_path.parent / "wicl_manifest.json"

    for _attempt in range(3):
        raw_before = manifest_path.read_text(encoding="utf-8") if manifest_path.is_file() else None
        if raw_before is not None:
            try:
                manifest_before = json.loads(raw_before)
            except ValueError:
                manifest_before = None
            if isinstance(manifest_before, dict):
                loaded = _load_pair_from_manifest(manifest_before, pb_path, seed_lib_path, want_lib)
                if loaded is not None:
                    return loaded

        pb_obj = PlaybookStore(pb_path, bootstrap_foundation=wcfg.bootstrap_foundation).load()
        if not want_lib or seed_lib_path is None:
            return pb_obj, None
        lib_obj = WorkflowLibraryStore(seed_lib_path, bootstrap_foundation=wcfg.bootstrap_foundation).load()

        # Seqlock verification: if wicl_manifest.json appeared or changed while reading pb_obj and lib_obj,
        # discard the potentially torn fallback pair and reload coherently from the manifest.
        raw_after = manifest_path.read_text(encoding="utf-8") if manifest_path.is_file() else None
        if raw_after == raw_before:
            return pb_obj, lib_obj
        if raw_after is not None:
            try:
                manifest_after = json.loads(raw_after)
            except ValueError:
                manifest_after = None
            if isinstance(manifest_after, dict):
                loaded = _load_pair_from_manifest(manifest_after, pb_path, seed_lib_path, want_lib)
                if loaded is not None:
                    return loaded

    # Final coherent read if seqlock retries exhausted during rapid consecutive publications.
    manifest_final = read_wicl_manifest(manifest_path)
    if manifest_final:
        loaded = _load_pair_from_manifest(manifest_final, pb_path, seed_lib_path, want_lib)
        if loaded is not None:
            return loaded
    return pb_obj, lib_obj
