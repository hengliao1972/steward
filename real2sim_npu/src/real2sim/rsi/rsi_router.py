"""Lightweight Doctor -> Engineer -> Tester inner-loop RSI router (pure JSON planning, zero code mutation).

Architecture:
- Doctor: runs `e2rua_probe` + `trajectory_diagnosis` (L1->L4) on a failed `verify_report.json` + `vision_json`.
- Memory: optionally queries `ExperienceStore` for matching high-confidence remediation cards.
- Engineer: maps verified failure modes through a strictly bounded declarative parameter/primitive
  remediation table (NEVER modifies Python source files or protected verifiers).
- Tester: emits a structured paired A/B verification plan referencing `commit_gate.evaluate_paired_ab`
  with `protected_verifiers_mutable: false`.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

try:
    from .experience_store import ExperienceStore
    from .trajectory_diagnosis import diagnose_trajectory
except ImportError:
    from experience_store import ExperienceStore
    from trajectory_diagnosis import diagnose_trajectory

# Strictly bounded, declarative parameter/primitive remediation table (zero code self-modification)
BOUNDED_REMEDIATION_TABLE: dict[str, dict[str, Any]] = {
    "cloth_clinging_on_release": {
        "target_stage": "control",
        "param_overrides": {
            "release_shake": True,
            "finger_open_alpha": 0.95,
            "cloth_friction": 0.78,
        },
        "rationale": "Widen release opening and add gentle lateral wipe to detach deformable cloth.",
    },
    "object_tipped_instead_of_lifted": {
        "target_stage": "control",
        "param_overrides": {
            "primitive": "pick_place",
            "approach_speed_scale": 0.75,
            "grasp_z_mode": "com_aligned",
        },
        "rationale": "Switch tall-object motion to COM-aligned pick_place to prevent tipping.",
    },
    "penetration_contact_spike": {
        "target_stage": "control",
        "param_overrides": {
            "grasp_margin_mm": 2.0,
            "descent_speed_scale": 0.70,
        },
        "rationale": "Increase clearance margin and slow descent to eliminate contact penetration spike.",
    },
    "gripper_too_tight": {
        "target_stage": "control",
        "param_overrides": {
            "close_alpha_relax": 0.08,
            "grasp_margin_mm": 2.0,
        },
        "rationale": "Relax gripper closure alpha to reduce finger-object penetration below 5.0 mm.",
    },
    "vision_3d_offset": {
        "target_stage": "perception",
        "param_overrides": {
            "reanchor_motion": True,
            "rgbd_patch_refinement": True,
        },
        "rationale": "Enable motion re-anchoring and local RGB-D patch refinement to cut 2D->3D offset < 20 mm.",
    },
    "pelvis_imbalance": {
        "target_stage": "control",
        "param_overrides": {
            "com_shift_limit_mm": 15.0,
            "arm_speed_scale": 0.70,
        },
        "rationale": "Tighten bipedal COM shift bound and slow arm swing to keep pelvis drop <= 30 mm.",
    },
    "zero_motion_slip": {
        "target_stage": "control",
        "param_overrides": {
            "close_alpha_tighten": 0.06,
            "z_pick_offset_mm": -3.0,
        },
        "rationale": "Lower grasp height slightly and tighten closure to eliminate empty grasp slip.",
    },
    "gripper_too_high": {
        "target_stage": "control",
        "param_overrides": {
            "z_pick_offset_mm": -4.0,
            "z_drop_offset_mm": -4.0,
        },
        "rationale": "Lower pick/release height closer to support plane for clean surface placement.",
    },
}


def route_remediation_plan(
    verify_report: dict[str, Any],
    vision_spec: dict[str, Any] | None = None,
    *,
    experience_store_path: Path | None = None,
    use_deepseek: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Execute Doctor -> Memory -> Engineer -> Tester planning loop (pure JSON, zero file mutation)."""
    # 1) Doctor: 5-probe + L1-L4 evidence-grounded diagnosis
    diagnosis = diagnose_trajectory(verify_report, vision_spec, use_deepseek=use_deepseek)
    failure_modes = list(diagnosis["verified_failure_modes"])
    is_flex = bool(diagnosis["e2rua_probe"].get("is_flex_object", False))

    # 2) Memory: query conditional experience store (read-only)
    matched_cards: list[dict[str, Any]] = []
    if experience_store_path is not None and Path(experience_store_path).exists():
        store = ExperienceStore(Path(experience_store_path))
        for fm in failure_modes:
            cards = store.query_cards({"is_flex_object": is_flex, "failure_mode": fm})
            for c in cards:
                if c["card_id"] not in {x["card_id"] for x in matched_cards}:
                    matched_cards.append(c)

    # 3) Engineer: assemble strictly bounded parameter/primitive overrides (zero source code edits)
    merged_overrides: dict[str, Any] = {}
    selected_rules: list[dict[str, Any]] = []
    for fm in failure_modes:
        rule = BOUNDED_REMEDIATION_TABLE.get(fm)
        if rule is not None:
            selected_rules.append({
                "failure_mode": fm,
                "target_stage": rule["target_stage"],
                "param_overrides": copy.deepcopy(rule["param_overrides"]),
                "rationale": rule["rationale"],
            })
            merged_overrides.update(copy.deepcopy(rule["param_overrides"]))

    # 4) Tester: paired A/B verification contract (never touches protected verifiers)
    if diagnosis["all_probes_pass"] and not failure_modes:
        action = "no_op_healthy"
    elif failure_modes:
        action = "propose_bounded_param_remediation"
    else:
        action = "escalate_unknown_failure"
    return {
        "mode": "dry_run" if dry_run else "plan_only",
        "action": action,
        "protected_verifiers_mutable": False,
        "code_self_modification_allowed": False,
        "doctor": {
            "status": diagnosis["status"],
            "all_probes_pass": diagnosis["all_probes_pass"],
            "verified_failure_modes": failure_modes,
            "pruned_unsupported_claims_count": len(diagnosis["pruned_unsupported_claims"]),
            "probe_status": diagnosis["e2rua_probe"]["probe_status"],
        },
        "memory": {
            "matched_experience_cards": matched_cards,
        },
        "engineer": {
            "selected_rules": selected_rules,
            "merged_param_overrides": merged_overrides,
        },
        "tester": {
            "gate": "commit_gate.evaluate_paired_ab",
            "requires_same_scene_sha256": True,
            "requires_protected_sha256_manifest": True,
            "requires_zero_regression": True,
            "requires_e2rua_probe_pass": True,
        },
    }


PROTECTED_CODE_DIRS = {"eval", "pipeline", "rsi", "control", "scene", "perception"}


def validate_safe_out_json_path(out_path: Path) -> Path:
    """Reject writing router JSON output to .py files or inside protected source directories."""
    resolved = out_path.resolve()
    if resolved.suffix.lower() != ".json":
        raise ValueError(f"--out-json must end with .json (refusing {resolved})")
    v2_root = Path(__file__).resolve().parent.parent
    for dname in PROTECTED_CODE_DIRS:
        pdir = (v2_root / dname).resolve()
        if pdir == resolved or pdir in resolved.parents:
            raise ValueError(f"Refusing to write output inside protected directory {pdir}: {resolved}")
    return resolved


def main() -> None:
    ap = argparse.ArgumentParser(description="Doctor->Engineer->Tester inner-loop RSI JSON router.")
    ap.add_argument("verify_json", type=Path)
    ap.add_argument("--vision-json", type=Path, default=None)
    ap.add_argument("--experience-store", type=Path, default=None)
    ap.add_argument("--use-deepseek", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Emit dry-run remediation plan without executing runs")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ver = json.loads(args.verify_json.read_text(encoding="utf-8"))
    vis = json.loads(args.vision_json.read_text(encoding="utf-8")) if (args.vision_json and args.vision_json.exists()) else None
    plan = route_remediation_plan(
        ver,
        vis,
        experience_store_path=args.experience_store,
        use_deepseek=args.use_deepseek,
        dry_run=args.dry_run,
    )
    if args.out_json is not None:
        safe_out = validate_safe_out_json_path(args.out_json)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
