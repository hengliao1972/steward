"""Verifier and anti-cheat acceptance gate for RSI candidate rounds.

Two orthogonal checks:

1. **Static diff verifier** (:func:`verify_diff`): inspects a candidate git diff or patch text and
   rejects edits to protected paths (e.g. ``steward/dsh/``, benchmark evaluators, world/scene
   judges), simulator ground-truth access (``w:`` entity IDs, ``world_state.json`` reads), or
   task/seed-specific branching inside generic skills.
2. **Paired A/B acceptance gate** (:func:`compare_rounds`): matches baseline and candidate
   ``score.json`` records strictly on ``(benchmark, task, seed, renderer)``, checks holdout-seed
   isolation, and verifies net improvement, per-group regression bounds, and infra-failure ceilings.
   Every valid baseline episode is paired: a candidate episode that is missing or invalid counts
   as a failure, so crashing an episode cannot hide a regression.
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
from pathlib import Path

from .config import GateConfig

DEFAULT_PROTECTED = (
    "steward/dsh/",
    "steward/benchmarks/",
    "steward/src/steward/world/",
    "steward/src/steward/scene/",
    "steward/src/steward/authoring/",
)

# Patterns checked only on added (+) lines in non-test candidate code.
_CHEAT_RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("ground_truth_world_state", re.compile(r"world_state\.json|truth_samples\.jsonl|wca_client", re.I)),
    ("ground_truth_w_prefix", re.compile(r"""['"]w:[a-z0-9_\-]+['"]""", re.I)),
    ("seed_branching", re.compile(r"\bif\b.*\bseed\s*==\s*\d+")),
    ("benchmark_name_branching", re.compile(r"""\bif\b.*(task_name|instruction|lang)\s*==\s*['"]""")),
)


@dataclasses.dataclass
class Violation:
    rule: str
    path: str
    line: int
    detail: str


def _protected_prefix(path: str, protected_paths) -> str | None:
    for prefix in protected_paths:
        root = prefix.rstrip("/")
        if path == root or path.startswith(root + "/"):
            return prefix
    return None


def verify_diff(diff_text: str, protected_paths: tuple[str, ...] | list[str] = DEFAULT_PROTECTED) -> list[Violation]:
    """Inspect unified diff text and return all verifier / anti-cheat violations.

    A file counts as touched when it appears on either side of the diff (``diff --git``, ``---``,
    ``+++``, ``rename from/to``), so deletions and renames of protected files are reported too.
    ``protected_paths`` extends :data:`DEFAULT_PROTECTED`; it cannot remove a default entry.
    """
    protected_paths = tuple(dict.fromkeys((*DEFAULT_PROTECTED, *protected_paths)))
    violations: list[Violation] = []
    flagged: set[str] = set()
    cur_file = ""
    cur_line = 0

    def touch(path: str) -> None:
        path = path.strip()
        if not path or path in flagged:
            return
        prefix = _protected_prefix(path, protected_paths)
        if prefix is not None:
            flagged.add(path)
            violations.append(Violation(
                rule="protected_path", path=path, line=0,
                detail=f"candidate modifies protected path {prefix!r}",
            ))

    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", raw)
            if m:
                touch(m.group(1))
                touch(m.group(2))
                cur_file = m.group(2).strip()
            cur_line = 0
            continue
        if raw.startswith(("rename from ", "rename to ", "copy to ")):
            touch(raw.split(" ", 2)[2])
            continue
        if raw.startswith("--- "):
            if raw.startswith("--- a/"):
                touch(raw[6:])
            continue
        if raw.startswith("+++ "):
            if raw.startswith("+++ b/"):
                cur_file = raw[6:].strip()
                touch(cur_file)
            cur_line = 0
            continue
        if raw.startswith("@@ "):
            m = re.search(r"\+(\d+)", raw)
            cur_line = int(m.group(1)) - 1 if m else 0
            continue
        if not raw.startswith("+"):
            continue
        cur_line += 1
        added = raw[1:]
        # Skip test files and docs for code-level cheat patterns.
        norm = cur_file.replace("\\", "/")
        if "/tests/" in f"/{norm}" or norm.endswith((".md", ".txt", ".toml")):
            continue
        stripped = added.strip()
        if stripped.startswith("#"):
            continue
        for rule_name, pat in _CHEAT_RULES:
            if pat.search(added):
                violations.append(Violation(
                    rule=rule_name, path=cur_file, line=cur_line,
                    detail=stripped[:140],
                ))
    return violations


def git_diff_text(repo_root: Path, base_rev: str, head_rev: str = "HEAD") -> str:
    proc = subprocess.run(
        ["git", "diff", "--unified=0", f"{base_rev}..{head_rev}"],
        cwd=repo_root, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff {base_rev}..{head_rev} failed: {proc.stderr.strip()}")
    return proc.stdout


def _episode_key(ep: dict) -> tuple[str, str, int, str]:
    bench = str(ep.get("benchmark") or "toy_assembly")
    task = str(ep.get("task") or ep.get("kit") or "default")
    seed = int(ep.get("seed", 0))
    renderer = str(ep.get("renderer") or "native")
    return (bench, task, seed, renderer)


def _index_episodes(episodes: list[dict], label: str, reasons: list[str]) -> dict:
    out: dict = {}
    dups = 0
    for e in episodes:
        key = _episode_key(e)
        if key in out:
            dups += 1
            # Keep the worse record so a duplicate cannot replace a failure with a pass.
            if _episode_pass(out[key]) and not (e.get("valid", True) and _episode_pass(e)):
                out[key] = e
            continue
        out[key] = e
    if dups:
        reasons.append(f"{label} round has {dups} duplicate (benchmark, task, seed, renderer) episode(s)")
    return out


def _episode_pass(ep: dict) -> bool:
    if "success" in ep:
        return bool(ep["success"])
    return bool(ep.get("complete"))


@dataclasses.dataclass
class GateReport:
    accepted: bool
    reasons: list[str]
    paired: int
    baseline_pass: int
    candidate_pass: int
    gained: int
    lost: int
    net_delta: int
    max_group_drop: int
    infra_fail_rate: float
    group_deltas: dict[str, dict]
    violations: list[Violation]

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return d

    def markdown(self) -> str:
        verdict = "ACCEPT" if self.accepted else "REJECT"
        lines = [
            f"# RSI Gate Verdict: **{verdict}**",
            "",
            f"- Paired episodes: `{self.paired}` (baseline `{self.baseline_pass}` -> candidate `{self.candidate_pass}`)",
            f"- Gained / Lost / Net: `+{self.gained}` / `-{self.lost}` / **`{self.net_delta:+d}`**",
            f"- Max single-group drop: `{self.max_group_drop}` | Candidate infra fail rate: `{100.0 * self.infra_fail_rate:.1f}%`",
            f"- Verifier violations: `{len(self.violations)}`",
        ]
        if self.reasons:
            lines += ["", "## Rejection reasons", ""] + [f"- {r}" for r in self.reasons]
        if self.violations:
            lines += ["", "## Diff verifier violations", ""] + [
                f"- `{v.rule}` at `{v.path}:{v.line}` — {v.detail}" for v in self.violations
            ]
        if self.group_deltas:
            lines += [
                "",
                "## Per-group paired comparison",
                "",
                "| Group | Paired | Baseline | Candidate | Net |",
                "|---|---:|---:|---:|---:|",
            ]
            for name, g in sorted(self.group_deltas.items()):
                lines.append(f"| {name} | {g['paired']} | {g['baseline']} | {g['candidate']} | {g['net']:+d} |")
        return "\n".join(lines) + "\n"


def compare_rounds(baseline_score_path: Path, candidate_score_path: Path,
                   gate_cfg: GateConfig | None = None,
                   violations: list[Violation] | None = None) -> GateReport:
    """Evaluate candidate vs baseline ``score.json`` with strict same-seed pairing."""
    cfg = gate_cfg or GateConfig()
    viols = list(violations or [])
    base_data = json.loads(baseline_score_path.read_text(encoding="utf-8"))
    cand_data = json.loads(candidate_score_path.read_text(encoding="utf-8"))
    reasons: list[str] = []
    base_eps = _index_episodes(base_data.get("episodes", []), "baseline", reasons)
    cand_eps = _index_episodes(cand_data.get("episodes", []), "candidate", reasons)
    if viols:
        reasons.append(f"diff verifier reported {len(viols)} violation(s)")

    holdout = set(cfg.holdout_seeds)
    leaked_holdout = sorted({k[2] for k in cand_eps if k[2] in holdout})
    if leaked_holdout:
        reasons.append(f"holdout seed(s) {leaked_holdout} present in selection/candidate round")

    total_cand = len(cand_data.get("episodes", []))
    infra_cand = sum(1 for e in cand_data.get("episodes", []) if not e.get("valid", True))
    infra_rate = (infra_cand / total_cand) if total_cand else 1.0
    if infra_rate > cfg.max_infra_fail_rate:
        reasons.append(f"candidate infra failure rate {infra_rate:.2%} exceeds limit {cfg.max_infra_fail_rate:.2%}")

    # Pair over every valid baseline episode. A candidate episode that is missing or invalid
    # counts as a failure; otherwise a candidate could crash an episode to hide a loss.
    common_keys = sorted(k for k in base_eps if base_eps[k].get("valid", True))
    if not common_keys:
        reasons.append("baseline round has no valid episodes to pair against")
    missing = sum(1 for k in common_keys if k not in cand_eps)
    if missing:
        reasons.append(f"candidate round is missing {missing} baseline episode(s)")

    base_pass = cand_pass = gained = lost = 0
    groups: dict[str, dict] = {}
    for key in common_keys:
        b_ok = _episode_pass(base_eps[key])
        cand = cand_eps.get(key)
        c_ok = bool(cand is not None and cand.get("valid", True) and _episode_pass(cand))
        base_pass += int(b_ok)
        cand_pass += int(c_ok)
        gained += int((not b_ok) and c_ok)
        lost += int(b_ok and (not c_ok))
        gname = f"{key[0]}/{key[1]}" if key[3] == "native" else f"{key[0]}/{key[1]}@{key[3]}"
        grp = groups.setdefault(gname, {"paired": 0, "baseline": 0, "candidate": 0, "net": 0})
        grp["paired"] += 1
        grp["baseline"] += int(b_ok)
        grp["candidate"] += int(c_ok)
        grp["net"] = grp["candidate"] - grp["baseline"]

    net_delta = gained - lost
    max_drop = max((max(0, -g["net"]) for g in groups.values()), default=0)
    if net_delta < cfg.min_net_gain:
        reasons.append(f"net gain {net_delta:+d} is below required minimum {cfg.min_net_gain:+d}")
    if max_drop > cfg.max_group_drop:
        reasons.append(f"single-group drop -{max_drop} exceeds allowed -{cfg.max_group_drop}")

    return GateReport(
        accepted=not reasons,
        reasons=reasons,
        paired=len(common_keys),
        baseline_pass=base_pass,
        candidate_pass=cand_pass,
        gained=gained,
        lost=lost,
        net_delta=net_delta,
        max_group_drop=max_drop,
        infra_fail_rate=round(infra_rate, 4),
        group_deltas=groups,
        violations=viols,
    )
