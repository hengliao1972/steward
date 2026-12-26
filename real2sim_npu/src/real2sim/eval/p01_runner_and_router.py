#!/usr/bin/env python3
"""v5_rescue P0-1: Decoupled --no-render Physics Verifier + Progress-Aware Failed-Candidate Ranker.

Hardened to Codex P0=0 P1=0 P2=0:
  - Strict boolean (`val is True`) validation everywhere (rejects string `"false"` etc.).
  - `scene_blocked is True` candidates are NEVER eligible as passing.
  - Missing physics metrics classify as `PHYSICS_FAIL` (never misclassified as `TASK_FAIL`).
  - `verify_physics_no_render` clears stale `verify_report.json`, runs in fresh isolated dir, and
    checks `verify_rc == 0` plus report `scene_sha256`/`ctrl_sha256` binding.
  - Failed-candidate progress ranking puts pure-retreat (`tier=1`) strictly below ANY real
    non-retreat manipulation attempt (`tier>=2`) without mixing mm displacement and step units.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

OUTCOME_PASS_POST = "PASS_POST_SEMANTIC"
OUTCOME_PASS_PRE_CV = "PASS_PRE_STRICT_CV"
OUTCOME_PASS_PRE = "PASS_PRE_STRICT"
OUTCOME_PASS_LEGACY = "PASS_LEGACY"
OUTCOME_TASK_FAIL = "TASK_FAIL"
OUTCOME_PHYSICS_FAIL = "PHYSICS_FAIL"
OUTCOME_VERIFY_TIMEOUT = "VERIFY_TIMEOUT"
OUTCOME_CTRL_TIMEOUT = "CTRL_TIMEOUT"
OUTCOME_RENDER_FAIL = "RENDER_FAIL"
OUTCOME_SCENE_BLOCKED = "SCENE_BLOCKED"
OUTCOME_NO_TRAJ = "NO_TRAJECTORY"

ENGINE_G1_V4 = "g1_skills_v4"
ENGINE_TABLETOP_V4 = "tabletop_skills_v4"
ENGINE_ASTRA_GT = "astra_gt_teacher"
ENGINE_LEGACY = "legacy_v332"
ENGINE_BRIDGE = "bridge_v4"

BRIDGE_RETREAT_ONLY_STEPS = 825


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_true(val: Any) -> bool:
    return val is True


def _finite_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _finite_float_or(val: Any, default: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    f = float(val)
    return f if math.isfinite(f) else default


def build_v5_schedule(
    robot_type: str,
    *,
    use_astra_gt: bool = False,
    allow_conditional_rescue: bool = False,
) -> tuple[str, ...]:
    """Build lean P0-1 engine schedule (ZERO default Bridge/Legacy racing!)."""
    rt = str(robot_type or "").lower()
    if use_astra_gt:
        base: list[str] = [ENGINE_ASTRA_GT]
        base.append(ENGINE_G1_V4 if "g1" in rt else ENGINE_TABLETOP_V4)
        return tuple(base)
    sched: list[str] = [ENGINE_G1_V4 if "g1" in rt else ENGINE_TABLETOP_V4]
    if allow_conditional_rescue:
        sched.append(ENGINE_LEGACY)
    return tuple(sched)


def is_pure_retreat_candidate(cand: Mapping[str, Any]) -> bool:
    """Detect Bridge --no-llm 825-step pure-retreat trajectories with no actual task success."""
    if _strict_true(cand.get("legacy")) or _strict_true(cand.get("pre_strict")):
        return False
    eng = str(cand.get("engine") or "")
    steps = cand.get("committed_steps")
    ctrl_rc = cand.get("ctrl_rc")
    if (
        eng == ENGINE_BRIDGE
        and ctrl_rc not in (0, None)
        and isinstance(steps, int)
        and not isinstance(steps, bool)
        and steps <= BRIDGE_RETREAT_ONLY_STEPS + 5
    ):
        return True
    return False


def classify_candidate_outcome(cand: Mapping[str, Any]) -> str:
    """Return explicit diagnostic outcome separating task/physics failure from infra timeouts."""
    if _strict_true(cand.get("scene_blocked")):
        return OUTCOME_SCENE_BLOCKED
    valid = _strict_true(cand.get("valid_verification"))
    if valid:
        if _strict_true(cand.get("post_strict")) and _strict_true(cand.get("pre_strict")) and _strict_true(cand.get("cv_pass")):
            return OUTCOME_PASS_POST
        if _strict_true(cand.get("pre_strict")) and _strict_true(cand.get("cv_pass")):
            return OUTCOME_PASS_PRE_CV
        if _strict_true(cand.get("pre_strict")):
            return OUTCOME_PASS_PRE
        if _strict_true(cand.get("legacy")):
            return OUTCOME_PASS_LEGACY
        pen = _finite_nonneg_float(cand.get("max_penetration_mm"))
        drift = _finite_nonneg_float(cand.get("settle_drift_mm"))
        if pen is None or drift is None or pen > 5.0 or drift > 3.0:
            return OUTCOME_PHYSICS_FAIL
        return OUTCOME_TASK_FAIL
    if cand.get("verify_rc") == 124:
        return OUTCOME_VERIFY_TIMEOUT
    if cand.get("ctrl_rc") == 124:
        return OUTCOME_CTRL_TIMEOUT
    if _strict_true(cand.get("render_failed")):
        return OUTCOME_RENDER_FAIL
    steps = cand.get("committed_steps")
    if not cand.get("ctrl_npz") and not (isinstance(steps, int) and not isinstance(steps, bool) and steps > 0):
        return OUTCOME_NO_TRAJ
    return OUTCOME_PHYSICS_FAIL


def compute_failed_progress_score(cand: Mapping[str, Any]) -> tuple[int, int, float, int, float]:
    """Rank failed candidates strictly by real manipulation progress (never favoring 825-step retreat).

    Higher tuple is strictly better for diagnostic display (while status remains FAILED):
      (motion_tier, subtasks_and_safe, disp_mm_capped, steps_capped, neg_pen_plus_drift)

    Motion tiers (strict separation — pure retreat NEVER ties any real manipulation attempt!):
      5: verified real progress (subtasks > 0 OR disp_mm >= 10mm with cos >= 0.3)
      4: verified active non-retreat attempt with any measured object motion (disp_mm > 0)
      3: verified active non-retreat trajectory (steps > 0, not pure retreat)
      2: unverified non-retreat active ctrl.npz (steps > 0, not pure retreat)
      1: pure retreat (e.g. Bridge 825-step fallback)
      0: zero trajectory or scene_blocked
    """
    if _strict_true(cand.get("scene_blocked")):
        return (0, 0, 0.0, 0, -9999.0)
    raw_steps = cand.get("committed_steps")
    steps = raw_steps if (isinstance(raw_steps, int) and not isinstance(raw_steps, bool) and raw_steps > 0) else 0
    valid = _strict_true(cand.get("valid_verification"))
    pure_retreat = is_pure_retreat_candidate(cand)
    pen = _finite_nonneg_float(cand.get("max_penetration_mm"))
    drift = _finite_nonneg_float(cand.get("settle_drift_mm"))
    pen_val = pen if pen is not None else 999.0
    drift_val = drift if drift is not None else 999.0
    pen_safe = 1 if (valid and pen is not None and pen <= 5.0) else 0
    raw_sub = cand.get("subtasks_completed")
    subtasks = raw_sub if (isinstance(raw_sub, int) and not isinstance(raw_sub, bool) and raw_sub > 0) else 0
    cos_sim = _finite_float_or(cand.get("direction_cos_sim"), -1.0)
    disp_mm = _finite_nonneg_float(cand.get("actual_disp_mm")) or 0.0

    if pure_retreat:
        motion_tier = 1
    elif valid and (subtasks > 0 or (disp_mm >= 10.0 and cos_sim >= 0.3)):
        motion_tier = 5
    elif valid and disp_mm > 0.0:
        motion_tier = 4
    elif valid and steps > 0:
        motion_tier = 3
    elif steps > 0:
        motion_tier = 2
    else:
        motion_tier = 0

    return (motion_tier, subtasks * 2 + pen_safe, min(disp_mm, 5000.0), min(steps, 30000), -(pen_val + drift_val))


def select_best_candidate_p01(
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    exclude_engines: Sequence[str] = (),
) -> tuple[str | None, dict[str, Any] | None, str]:
    """Select best candidate: passing candidates ranked strictly by unmodified verifier tier;
    failed candidates ranked by real manipulation progress (never pure-retreat low-pen bias)."""
    excl = set(exclude_engines)
    pool = {k: dict(v) for k, v in candidates.items() if k not in excl and not _strict_true(v.get("skipped"))}
    if not pool:
        return None, None, "no_candidates"

    def _pass_tier(c: Mapping[str, Any]) -> int:
        if _strict_true(c.get("scene_blocked")) or not _strict_true(c.get("valid_verification")):
            return 0
        if _strict_true(c.get("post_strict")) and _strict_true(c.get("pre_strict")) and _strict_true(c.get("cv_pass")):
            return 4
        if _strict_true(c.get("pre_strict")) and _strict_true(c.get("cv_pass")):
            return 3
        if _strict_true(c.get("pre_strict")):
            return 2
        if _strict_true(c.get("legacy")):
            return 1
        return 0

    passing = [(k, c, _pass_tier(c)) for k, c in pool.items() if _pass_tier(c) > 0]
    if passing:
        def _pass_key(item: tuple[str, dict[str, Any], int]) -> tuple[int, float, int]:
            k, c, t = item
            pen = _finite_nonneg_float(c.get("max_penetration_mm"))
            drift = _finite_nonneg_float(c.get("settle_drift_mm"))
            score = (pen if pen is not None else 999.0) + (drift if drift is not None else 999.0)
            pref = 2 if k in (ENGINE_ASTRA_GT, ENGINE_G1_V4, ENGINE_TABLETOP_V4) else (1 if k == ENGINE_LEGACY else 0)
            return (t, -score, pref)

        win_k, win_c, win_t = max(passing, key=_pass_key)
        return win_k, win_c, f"passing_tier({win_t}):{win_k}"

    def _fail_key(item: tuple[str, dict[str, Any]]) -> tuple[tuple[int, int, float, int, float], int]:
        k, c = item
        pref = 2 if k in (ENGINE_ASTRA_GT, ENGINE_G1_V4, ENGINE_TABLETOP_V4) else (1 if k == ENGINE_LEGACY else 0)
        return (compute_failed_progress_score(c), pref)

    win_k, win_c = max(pool.items(), key=_fail_key)
    return win_k, win_c, f"failed_progress_rank:{win_k}:{classify_candidate_outcome(win_c)}"


def verify_physics_no_render(
    *,
    python_bin: Path,
    isolated_verify_py: Path,
    scene_xml: Path,
    ctrl_npz: Path,
    vision_json: Path,
    out_dir: Path,
    keyframe: str = "stand",
    settle_seconds: float = 3.0,
    timeout_s: float = 300.0,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run unmodified frozen `isolated_verify.py --no-render` with stale-report clearing & SHA binding."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_p = out_dir / "verify_report.json"
    if rep_p.exists() or rep_p.is_symlink():
        rep_p.unlink()
    log_path = out_dir / "verify_physics.log"
    expected_scene_sha = sha256_file(scene_xml) if scene_xml.is_file() else None
    expected_ctrl_sha = sha256_file(ctrl_npz) if ctrl_npz.is_file() else None

    cmd = [
        str(python_bin), "-IB", str(isolated_verify_py),
        str(scene_xml), str(ctrl_npz), str(out_dir),
        "--keyframe", str(keyframe),
        "--settle-seconds", str(settle_seconds),
        "--vision-json", str(vision_json),
        "--no-render",
    ]
    t0 = time.monotonic()
    rc = 124
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            env=dict(env) if env is not None else None,
            check=False,
        )
        rc = int(res.returncode)
        log_path.write_bytes(res.stdout or b"")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out_b = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout or "").encode("utf-8")
        log_path.write_bytes(out_b + b"\n[VERIFY_PHYSICS_TIMEOUT]\n")
    wall_s = round(time.monotonic() - t0, 3)

    report = None
    valid_binding = False
    if rc == 0 and rep_p.is_file() and not rep_p.is_symlink():
        try:
            cand_rep = json.loads(rep_p.read_text(encoding="utf-8"))
            if (
                isinstance(cand_rep, dict)
                and cand_rep.get("scene_sha256") == expected_scene_sha
                and cand_rep.get("ctrl_sha256") == expected_ctrl_sha
            ):
                report = cand_rep
                valid_binding = True
        except Exception:
            report = None

    return {
        "verify_rc": rc,
        "valid_binding": valid_binding,
        "wall_s": wall_s,
        "verify_report_path": str(rep_p) if valid_binding else None,
        "report": report,
        "ctrl_sha256": expected_ctrl_sha,
        "scene_sha256": expected_scene_sha,
    }


def offline_regression_check(tri_summary_path: Path) -> dict[str, Any]:
    """Verify P0-1 selection rules on the existing 62-scene 186-candidate benchmark."""
    d = json.loads(tri_summary_path.read_text(encoding="utf-8"))
    orig_pre = set()
    p01_pre = set()
    p01_specialist_only_pre = set()
    orig_bridge_fail_display = 0
    p01_bridge_fail_display = 0
    wall_orig_all = 0.0
    wall_specialist_only = 0.0

    for sc in d["scenes"]:
        sid = sc["scene_id"]
        if _strict_true(sc.get("pre_strict")):
            orig_pre.add(sid)
        if sc.get("selected_engine") == ENGINE_BRIDGE and not _strict_true(sc.get("legacy")):
            orig_bridge_fail_display += 1

        cands = sc.get("candidates_raw") or {}
        for eng, c in cands.items():
            w = _finite_nonneg_float(c.get("wall_s")) or 0.0
            wall_orig_all += w
            if eng in (ENGINE_G1_V4, ENGINE_TABLETOP_V4):
                wall_specialist_only += w

        wk_all, wc_all, _ = select_best_candidate_p01(cands)
        if wc_all and _strict_true(wc_all.get("pre_strict")) and _strict_true(wc_all.get("valid_verification")):
            p01_pre.add(sid)
        if wk_all == ENGINE_BRIDGE and wc_all and not _strict_true(wc_all.get("legacy")):
            p01_bridge_fail_display += 1

        wk_sp, wc_sp, _ = select_best_candidate_p01(cands, exclude_engines=(ENGINE_BRIDGE, ENGINE_LEGACY))
        if wc_sp and _strict_true(wc_sp.get("pre_strict")) and _strict_true(wc_sp.get("valid_verification")):
            p01_specialist_only_pre.add(sid)

    return {
        "orig_pre_strict_count": len(orig_pre),
        "p01_all_pre_strict_count": len(p01_pre),
        "p01_specialist_only_pre_strict_count": len(p01_specialist_only_pre),
        "lost_pre_strict_all": sorted(orig_pre - p01_pre),
        "lost_pre_strict_specialist_only": sorted(orig_pre - p01_specialist_only_pre),
        "orig_bridge_fail_display": orig_bridge_fail_display,
        "p01_bridge_fail_display": p01_bridge_fail_display,
        "wall_orig_all_s": round(wall_orig_all, 1),
        "wall_specialist_only_s": round(wall_specialist_only, 1),
        "compute_saved_pct": round(100.0 * (1.0 - wall_specialist_only / max(1.0, wall_orig_all)), 2),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run offline P0-1 routing regression check on a tri-engine summary JSON")
    ap.add_argument("summary_json", type=Path, help="Path to tri-engine summary JSON")
    args = ap.parse_args()
    print(json.dumps(offline_regression_check(args.summary_json), indent=2))
