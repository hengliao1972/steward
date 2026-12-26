"""Anti-tamper verifier lock & same-layout paired A/B transactional commit gate.

Hardened guarantees (Codex R1 audit remediation):
1. Protected SHA-256 lock manifest covers ALL verifier/diagnosis/gate files:
   - `eval/isolated_verify.py`
   - `pipeline/run_e2e.py`
   - `rsi/commit_gate.py`
   - `rsi/e2rua_probe.py`
   - `rsi/trajectory_diagnosis.py`
   - `rsi/experience_store.py`
   - `rsi/rsi_router.py`
   `evaluate_paired_ab` REQUIRES a non-empty manifest containing all default protected files
   and verifies every path stays within `v2_root.resolve()`.
2. Exact set equality + duplicate rejection:
   - Rejects duplicate `scene_name` entries in either baseline or candidate.
   - Rejects any missing or extra scene (`set(baseline) != set(candidate)`), preventing
     regression hiding by dropping failing/regressed cases.
3. Direct raw-metric & `e2rua_probe` coupling:
   - Directly verifies finite `max_penetration_mm <= 5.0` (never blindly trusting boolean flags).
   - Runs `probe_verify_report` on every candidate run so tipped objects or clinging cloth
     cannot slip through as "passing".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

try:
    from .e2rua_probe import probe_verify_report
except ImportError:
    from e2rua_probe import probe_verify_report

HERE = Path(__file__).resolve().parent
V2_ROOT = HERE.parent

DEFAULT_PROTECTED_RELPATHS = [
    "eval/isolated_verify.py",
    "pipeline/run_e2e.py",
    "rsi/commit_gate.py",
    "rsi/e2rua_probe.py",
    "rsi/trajectory_diagnosis.py",
    "rsi/experience_store.py",
    "rsi/rsi_router.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_protected_manifest(
    v2_root: Path = V2_ROOT,
    relpaths: list[str] | None = None,
    out_manifest: Path | None = None,
) -> dict[str, Any]:
    """Snapshot SHA-256 hashes of all protected verifier/gate files."""
    root = Path(v2_root).resolve()
    paths = list(relpaths or DEFAULT_PROTECTED_RELPATHS)
    entries: dict[str, str] = {}
    for rel in paths:
        full = (root / rel).resolve()
        if root not in full.parents:
            raise ValueError(f"Protected path escapes root: {rel}")
        if not full.exists():
            raise FileNotFoundError(f"Protected file missing: {full}")
        entries[rel] = sha256_file(full)
    manifest = {
        "v2_root": str(root),
        "protected_files": entries,
    }
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_protected_hashes(
    manifest: dict[str, Any] | None,
    v2_root: Path | None = None,
    required_relpaths: list[str] | None = None,
) -> dict[str, Any]:
    """Verify every required protected verifier file is listed and matches its locked SHA-256."""
    if not isinstance(manifest, dict):
        return {"ok": False, "reason": "missing_protected_manifest", "mismatches": []}
    root = (Path(v2_root) if v2_root is not None else Path(manifest.get("v2_root", V2_ROOT))).resolve()
    protected = dict(manifest.get("protected_files") or {})
    if not protected:
        return {"ok": False, "reason": "empty_protected_manifest", "mismatches": []}

    req = list(required_relpaths or DEFAULT_PROTECTED_RELPATHS)
    mismatches: list[dict[str, Any]] = []
    for rel in req:
        if rel not in protected:
            mismatches.append({"file": rel, "reason": "missing_from_manifest", "expected": None, "actual": None})

    for rel, expected_hash in protected.items():
        full = (root / rel).resolve()
        if root not in full.parents:
            mismatches.append({"file": rel, "reason": "path_escape", "expected": expected_hash, "actual": None})
            continue
        if not full.exists():
            mismatches.append({"file": rel, "reason": "missing_file", "expected": expected_hash, "actual": None})
            continue
        actual_hash = sha256_file(full)
        if actual_hash != expected_hash:
            mismatches.append({"file": rel, "reason": "sha256_mismatch", "expected": expected_hash, "actual": actual_hash})

    return {
        "ok": len(mismatches) == 0,
        "checked_count": len(protected),
        "mismatches": mismatches,
    }


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _extract_run_metrics(run: dict[str, Any], *, run_probe: bool = False) -> dict[str, Any]:
    """Normalize a run entry with strict direct raw-metric checks and optional e2rua_probe coupling."""
    rep = run.get("verify_report", run)
    vis = run.get("vision_spec")
    tc = dict(rep.get("task_check") or {})
    max_pen = _finite_float(rep.get("max_penetration_mm"))
    nan_detected = bool(rep.get("nan_detected", False)) or (max_pen is None)
    # Direct raw metric check (never trust penetration_pass_5mm boolean alone!)
    pen_ok = (not nan_detected) and (max_pen is not None) and (max_pen <= 5.0)
    balance_ok = (rep.get("balance_pass", True) is True)
    pelvis_drop = _finite_float(rep.get("pelvis_drop_mm"))
    if rep.get("pelvis_drop_mm") is not None and (pelvis_drop is None or pelvis_drop > 30.0):
        balance_ok = False

    probe_pass: bool | None = None
    if run_probe:
        pr = probe_verify_report(rep, vis)
        probe_pass = bool(pr["all_probes_pass"])

    raw_overall = (rep.get("overall_physics_and_task_pass") is True)
    effective_pass = bool(raw_overall and pen_ok and balance_ok and (probe_pass is not False))

    return {
        "scene_name": str(run.get("scene_name") or rep.get("scene_name") or ""),
        "scene_sha256": str(rep.get("scene_sha256") or ""),
        "overall_pass": effective_pass,
        "raw_overall_pass": raw_overall,
        "probe_pass": probe_pass,
        "pen_ok": pen_ok,
        "max_pen_mm": max_pen if max_pen is not None else float("inf"),
        "balance_ok": balance_ok,
        "goal_xy_err_mm": _finite_float(tc.get("goal_xy_err_mm")),
        "nan_detected": nan_detected,
    }


def evaluate_paired_ab(
    baseline_runs: list[dict[str, Any]],
    candidate_runs: list[dict[str, Any]],
    *,
    protected_manifest: dict[str, Any] | None,
    v2_root: Path | None = None,
    min_err_improve_ratio: float = 0.15,
    require_all_candidates_safe: bool = True,
) -> dict[str, Any]:
    """Evaluate paired A/B candidate runs against baseline on identical (scene_name, scene_sha256) layouts."""
    reasons: list[str] = []
    if min_err_improve_ratio <= 0.0:
        reasons.append("invalid_non_positive_min_err_improve_ratio")

    # 1) Mandatory anti-tamper lock check (never skipped!)
    hash_check = verify_protected_hashes(protected_manifest, v2_root=v2_root)
    if not hash_check["ok"]:
        reasons.append(f"protected_verifier_tampered_or_missing:{hash_check}")

    # 2) Duplicate-free exact set ingestion
    base_map: dict[str, dict[str, Any]] = {}
    dup_base: list[str] = []
    for r in baseline_runs:
        m = _extract_run_metrics(r, run_probe=False)
        if not m["scene_name"] or not m["scene_sha256"]:
            reasons.append("baseline_missing_scene_name_or_sha256")
            continue
        if m["scene_name"] in base_map:
            dup_base.append(m["scene_name"])
            continue
        base_map[m["scene_name"]] = m

    cand_map: dict[str, dict[str, Any]] = {}
    dup_cand: list[str] = []
    for r in candidate_runs:
        m = _extract_run_metrics(r, run_probe=True)
        if not m["scene_name"] or not m["scene_sha256"]:
            reasons.append("candidate_missing_scene_name_or_sha256")
            continue
        if m["scene_name"] in cand_map:
            dup_cand.append(m["scene_name"])
            continue
        cand_map[m["scene_name"]] = m

    if dup_base:
        reasons.append(f"duplicate_baseline_scenes:{sorted(set(dup_base))}")
    if dup_cand:
        reasons.append(f"duplicate_candidate_scenes:{sorted(set(dup_cand))}")

    missing_in_cand = sorted(set(base_map.keys()) - set(cand_map.keys()))
    extra_in_cand = sorted(set(cand_map.keys()) - set(base_map.keys()))
    if missing_in_cand:
        reasons.append(f"candidate_dropped_scenes:{missing_in_cand}")
    if extra_in_cand:
        reasons.append(f"candidate_extra_unpaired_scenes:{extra_in_cand}")

    paired_names = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not paired_names:
        reasons.append("no_paired_scenes")

    regressions: list[str] = []
    new_physics_violations: list[str] = []
    unresolved_safety_violations: list[str] = []
    probe_failures: list[str] = []
    layout_mismatches: list[str] = []
    base_passes = 0
    cand_passes = 0
    base_errs: list[float] = []
    cand_errs: list[float] = []
    base_pens: list[float] = []
    cand_pens: list[float] = []

    for name in paired_names:
        b = base_map[name]
        c = cand_map[name]
        if b["scene_sha256"] != c["scene_sha256"]:
            layout_mismatches.append(f"{name}:{b['scene_sha256'][:8]}!={c['scene_sha256'][:8]}")
            continue
        if b["overall_pass"]:
            base_passes += 1
        if c["overall_pass"]:
            cand_passes += 1
        if b["overall_pass"] and (not c["overall_pass"]):
            regressions.append(name)
        if (b["pen_ok"] and not c["pen_ok"]) or (b["balance_ok"] and not c["balance_ok"]) or c["nan_detected"]:
            new_physics_violations.append(name)
        if (not c["pen_ok"]) or (not c["balance_ok"]) or c["nan_detected"]:
            unresolved_safety_violations.append(name)
        if c["raw_overall_pass"] and (c["probe_pass"] is False):
            probe_failures.append(name)
        if b["goal_xy_err_mm"] is not None and c["goal_xy_err_mm"] is not None:
            base_errs.append(b["goal_xy_err_mm"])
            cand_errs.append(c["goal_xy_err_mm"])
        if math.isfinite(b["max_pen_mm"]) and math.isfinite(c["max_pen_mm"]):
            base_pens.append(b["max_pen_mm"])
            cand_pens.append(c["max_pen_mm"])

    strict_all_safe = len(unresolved_safety_violations) == 0
    if layout_mismatches:
        reasons.append(f"scene_sha256_layout_mismatch:{layout_mismatches}")
    if regressions:
        reasons.append(f"previously_passing_case_regressed:{regressions}")
    if new_physics_violations:
        reasons.append(f"new_physics_or_balance_violation:{new_physics_violations}")
    if require_all_candidates_safe and unresolved_safety_violations:
        reasons.append(f"unresolved_safety_violation:{unresolved_safety_violations}")
    if probe_failures:
        reasons.append(f"candidate_failed_e2rua_probe:{probe_failures}")

    net_pass_gain = cand_passes - base_passes
    mean_err_improve = 0.0
    if base_errs and sum(base_errs) > 1e-6:
        mean_err_improve = (sum(base_errs) - sum(cand_errs)) / sum(base_errs)
    mean_pen_improve = 0.0
    if base_pens and sum(base_pens) > 1e-6:
        mean_pen_improve = (sum(base_pens) - sum(cand_pens)) / sum(base_pens)

    has_improvement = (
        (net_pass_gain > 0)
        or (mean_err_improve >= min_err_improve_ratio)
        or (mean_pen_improve >= min_err_improve_ratio)
    )
    if not has_improvement and not reasons:
        reasons.append("no_statistically_meaningful_improvement")

    approved = (len(reasons) == 0) and has_improvement
    return {
        "decision": "COMMIT_APPROVED" if approved else "REJECT_AND_ROLLBACK",
        "approved": approved,
        "paired_count": len(paired_names),
        "baseline_passes": base_passes,
        "candidate_passes": cand_passes,
        "net_pass_gain": net_pass_gain,
        "mean_goal_err_improve_ratio": round(mean_err_improve, 4),
        "mean_pen_improve_ratio": round(mean_pen_improve, 4),
        "regressions": regressions,
        "new_physics_violations": new_physics_violations,
        "unresolved_safety_violations": unresolved_safety_violations,
        "strict_all_safe": strict_all_safe,
        "probe_failures": probe_failures,
        "layout_mismatches": layout_mismatches,
        "hash_check": hash_check,
        "reasons": reasons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Lock protected verifier hashes or verify manifest.")
    ap.add_argument("--write-manifest", type=Path, default=None, help="Write protected SHA-256 manifest JSON")
    ap.add_argument("--verify-manifest", type=Path, default=None, help="Verify protected SHA-256 manifest JSON")
    args = ap.parse_args()

    if args.write_manifest is not None:
        m = build_protected_manifest(out_manifest=args.write_manifest)
        print(json.dumps(m, indent=2))
    elif args.verify_manifest is not None:
        m = json.loads(args.verify_manifest.read_text(encoding="utf-8"))
        res = verify_protected_hashes(m)
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            raise SystemExit(1)
    else:
        print(json.dumps(build_protected_manifest(), indent=2))


if __name__ == "__main__":
    main()
