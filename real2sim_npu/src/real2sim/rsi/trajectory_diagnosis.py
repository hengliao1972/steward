"""Four-stage evidence-grounded trajectory diagnosis (inspired by Trajectory Diagnosis, arXiv:2612.05648).

Stages:
- L1: Chronological event summary from verified numerical artifacts (`verify_report` + `e2rua_probe`).
- L2: Alignment of physical events to manipulation phases (`approach`, `grasp`, `lift`, `carry`, `release`, `settle`).
- L3: Observable-fact root-cause attribution from a structured failure taxonomy:
      {vision_3d_offset, gripper_too_high, gripper_too_tight, pelvis_imbalance,
       object_tipped_instead_of_lifted, cloth_clinging_on_release,
       penetration_contact_spike, zero_motion_slip}
      Every claim MUST cite explicit evidence keys.
- L4: Deterministic Python evidence verifier (+ optional DeepSeek API review via owner-verified AF_UNIX gateway socket)
      Unix domain socket with short timeout and safe offline fallback): validates EVERY claim
      (both deterministic and DeepSeek-proposed) against the raw evidence table and prunes
      any unsupported or hallucinated claim (`pruned_unsupported_claims`).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
from pathlib import Path
from typing import Any

try:
    from .e2rua_probe import probe_verify_report
except ImportError:
    from e2rua_probe import probe_verify_report

VALID_FAILURE_MODES = {
    "vision_3d_offset",
    "gripper_too_high",
    "gripper_too_tight",
    "pelvis_imbalance",
    "object_tipped_instead_of_lifted",
    "cloth_clinging_on_release",
    "penetration_contact_spike",
    "zero_motion_slip",
}

REQUIRED_EVIDENCE_BY_MODE: dict[str, set[str]] = {
    "vision_3d_offset": {"p_2d_to_3d_mm"},
    "gripper_too_high": {"p_release_detachment_ok"},
    "gripper_too_tight": {"max_penetration_mm", "p_penetration_ok"},
    "pelvis_imbalance": {"pelvis_drop_mm", "p_balance_ok"},
    "object_tipped_instead_of_lifted": {"tipped_instead_of_lifted"},
    "cloth_clinging_on_release": {"is_flex_object", "p_release_detachment_ok"},
    "penetration_contact_spike": {"max_penetration_mm", "p_penetration_ok"},
    "zero_motion_slip": {"actual_disp_mm", "expected_disp_mm"},
}


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Owner- and peer-UID-verified HTTP-over-Unix-domain-socket client for local DeepSeek gateway."""

    def __init__(self, socket_path: str, timeout: float = 8.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        import stat
        import struct

        sp = Path(self._socket_path)
        ps = sp.parent.lstat()
        ss = sp.lstat()
        uid = os.geteuid()
        if (
            ps.st_uid != uid
            or ss.st_uid != uid
            or (ps.st_mode & 0o077) != 0
            or (ss.st_mode & 0o077) != 0
            or not stat.S_ISSOCK(ss.st_mode)
        ):
            raise PermissionError(f"Refusing unverified Unix socket permissions/ownership: {sp}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._socket_path)
            if not hasattr(socket, "SO_PEERCRED"):
                raise PermissionError(
                    "Unix socket peer-credential verification (SO_PEERCRED) is unavailable on this platform"
                )
            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            _pid, peer_uid, _peer_gid = struct.unpack("3i", creds)
            if peer_uid != uid:
                raise PermissionError(f"Refusing Unix socket peer uid {peer_uid} != {uid}")
        except Exception:
            sock.close()
            raise
        self.sock = sock


def _query_deepseek_l3_claims(
    ev: dict[str, Any],
    *,
    socket_path: str | None = None,
    timeout: float = 8.0,
) -> tuple[list[dict[str, Any]], str]:
    """Query DeepSeek via an explicitly configured, owner-verified local Unix gateway socket.

    Never prints or logs any API key/token. Falls back safely to empty list on any error/timeout.
    """
    raw_sock = (socket_path or os.environ.get("REAL2SIM_DIAG_UNIX_SOCK", "")).strip()
    if not raw_sock:
        return [], "deepseek_socket_not_configured_fallback_offline"
    sock_p = Path(raw_sock)
    if not sock_p.exists():
        return [], "deepseek_socket_unavailable_fallback_offline"

    prompt = (
        "Given the following verified robotics simulation evidence JSON, return ONLY a JSON array of "
        "candidate failure claims. Each item must have keys: failure_mode (one of "
        f"{sorted(VALID_FAILURE_MODES)}), phase, cited_evidence (list of exact keys from evidence), summary. "
        f"Evidence: {json.dumps(ev, default=str)}"
    )
    body = json.dumps({
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    })
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: _UnixHTTPConnection | None = None
    try:
        conn = _UnixHTTPConnection(str(sock_p), timeout=timeout)
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            return [], f"deepseek_http_{resp.status}_fallback_offline"
        data = json.loads(raw)
        content = str(data["choices"][0]["message"]["content"]).strip()
        # Extract JSON array if wrapped in markdown fences
        if "```" in content:
            parts = content.split("```")
            for p in parts:
                p_s = p.strip()
                if p_s.startswith("json"):
                    p_s = p_s[4:].strip()
                if p_s.startswith("["):
                    content = p_s
                    break
        parsed = json.loads(content)
        if not isinstance(parsed, list):
            return [], "deepseek_non_list_fallback_offline"
        out_claims: list[dict[str, Any]] = []
        for item in parsed:
            if isinstance(item, dict):
                item_copy = dict(item)
                item_copy["source"] = "deepseek_api"
                out_claims.append(item_copy)
        return out_claims, "deepseek_api_verified_by_l4"
    except Exception:
        return [], "deepseek_request_failed_fallback_offline"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _build_flat_evidence(verify_report: dict[str, Any], probe: dict[str, Any]) -> dict[str, Any]:
    """Flatten raw numerical evidence into a single lookup table for deterministic L4 verification."""
    ev: dict[str, Any] = {}
    for k, v in (probe.get("probes") or {}).items():
        ev[k] = v
    for k, v in (probe.get("metrics") or {}).items():
        ev[k] = v
    ev["matched_body"] = probe.get("matched_body")
    ev["is_flex_object"] = probe.get("is_flex_object")
    ev["overall_physics_and_task_pass"] = verify_report.get("overall_physics_and_task_pass")
    return ev


def build_l1_chronological_summary(ev: dict[str, Any]) -> list[dict[str, Any]]:
    """L1: Factual chronological event list grounded strictly in report/probe numbers."""
    dt = float(ev.get("dt") or 0.002)
    act_s = round(int(ev.get("action_steps") or 0) * dt, 2)
    set_s = round(int(ev.get("settle_steps") or 0) * dt, 2)
    return [
        {
            "t_s": 0.0,
            "event": "initial_localization",
            "matched_body": ev.get("matched_body"),
            "is_flex_object": ev.get("is_flex_object"),
            "p_2d_to_3d_mm": ev.get("p_2d_to_3d_mm"),
        },
        {
            "t_s": act_s,
            "event": "action_end_summary",
            "actual_disp_mm": ev.get("actual_disp_mm"),
            "expected_disp_mm": ev.get("expected_disp_mm"),
            "direction_cos_sim": ev.get("direction_cos_sim"),
            "max_penetration_mm": ev.get("max_penetration_mm"),
            "worst_contact_pair": ev.get("worst_contact_pair"),
            "pelvis_drop_mm": ev.get("pelvis_drop_mm"),
        },
        {
            "t_s": round(act_s + set_s, 2),
            "event": "post_settle_end",
            "final_z_m": ev.get("final_z_m"),
            "final_max_vertex_z_m": ev.get("final_max_vertex_z_m"),
            "allowed_max_z_m": ev.get("allowed_max_z_m"),
            "detachment_excess_mm": ev.get("detachment_excess_mm"),
            "settle_drift_3s_mm": ev.get("settle_drift_3s_mm"),
        },
    ]


def build_l2_phase_alignment(ev: dict[str, Any]) -> dict[str, str]:
    """L2: Map observed probe outcomes to canonical manipulation phases."""
    return {
        "approach": "ok" if (ev.get("p_2d_to_3d_ok") is not False) else "offset_detected",
        "grasp": "slip_or_miss" if float(ev.get("actual_disp_mm") or 0.0) < 5.0 else "motion_observed",
        "lift": "tipped_or_unintended" if bool(ev.get("tipped_instead_of_lifted")) else "ok",
        "carry": "ok" if bool(ev.get("p_move_direction_ok")) else "trajectory_deviation",
        "release": "clinging_or_elevated" if (not bool(ev.get("p_release_detachment_ok", False))) else "detached",
        "settle": (
            "unstable_drift"
            if (ev.get("settle_drift_3s_mm") is not None and float(ev["settle_drift_3s_mm"]) > 3.0)
            else "settled"
        ),
    }


def generate_l3_claims_deterministic(ev: dict[str, Any]) -> list[dict[str, Any]]:
    """L3: Generate evidence-cited root-cause claims purely from observable probe facts."""
    claims: list[dict[str, Any]] = []

    if ev.get("p_2d_to_3d_mm") is not None and float(ev["p_2d_to_3d_mm"]) >= 20.0:
        claims.append({
            "failure_mode": "vision_3d_offset",
            "phase": "approach",
            "source": "deterministic",
            "cited_evidence": ["p_2d_to_3d_mm", "p_2d_to_3d_ok"],
            "summary": f"Visual source_xyz deviates by {ev['p_2d_to_3d_mm']} mm (>= 20 mm) from matched body.",
        })

    if not bool(ev.get("p_penetration_ok", False)):
        pair = ev.get("worst_contact_pair") or []
        pair_txt = " ".join(str(x).lower() for x in pair)
        if any(k in pair_txt for k in ("finger", "pad", "gripper", "follower")):
            claims.append({
                "failure_mode": "gripper_too_tight",
                "phase": "grasp",
                "source": "deterministic",
                "cited_evidence": ["max_penetration_mm", "worst_contact_pair", "p_penetration_ok"],
                "summary": f"Gripper-object penetration reached {ev['max_penetration_mm']} mm (> 5.0 mm) on {pair}.",
            })
        else:
            claims.append({
                "failure_mode": "penetration_contact_spike",
                "phase": "carry",
                "source": "deterministic",
                "cited_evidence": ["max_penetration_mm", "worst_contact_pair", "p_penetration_ok"],
                "summary": f"Contact penetration spike {ev['max_penetration_mm']} mm (> 5.0 mm) on {pair}.",
            })

    if not bool(ev.get("p_balance_ok", False)):
        claims.append({
            "failure_mode": "pelvis_imbalance",
            "phase": "carry",
            "source": "deterministic",
            "cited_evidence": ["pelvis_drop_mm", "p_balance_ok"],
            "summary": f"Pelvis drop {ev.get('pelvis_drop_mm')} mm exceeded bipedal stability threshold (30 mm).",
        })

    if bool(ev.get("tipped_instead_of_lifted", False)):
        claims.append({
            "failure_mode": "object_tipped_instead_of_lifted",
            "phase": "lift",
            "source": "deterministic",
            "cited_evidence": ["tipped_instead_of_lifted", "actual_disp_mm", "expected_disp_mm", "disp_z_mm", "object_height_m"],
            "summary": f"Tall object tipped instead of clean lift: {ev.get('tipped_reason')}.",
        })

    if not bool(ev.get("p_release_detachment_ok", False)) and ev.get("final_z_m") is not None:
        if bool(ev.get("is_flex_object", False)):
            claims.append({
                "failure_mode": "cloth_clinging_on_release",
                "phase": "release",
                "source": "deterministic",
                "cited_evidence": ["is_flex_object", "final_z_m", "allowed_max_z_m", "detachment_excess_mm", "p_release_detachment_ok"],
                "summary": (
                    f"Deformable cloth remained elevated after release: final_z={ev.get('final_z_m')} m "
                    f"> allowed {ev.get('allowed_max_z_m')} m (+{ev.get('detachment_excess_mm')} mm)."
                ),
            })
        else:
            claims.append({
                "failure_mode": "gripper_too_high",
                "phase": "release",
                "source": "deterministic",
                "cited_evidence": ["final_z_m", "allowed_max_z_m", "detachment_excess_mm", "p_release_detachment_ok"],
                "summary": f"Object did not detach/settle onto target surface (excess {ev.get('detachment_excess_mm')} mm).",
            })

    if (
        ev.get("expected_disp_mm") is not None
        and ev.get("actual_disp_mm") is not None
        and float(ev["expected_disp_mm"]) >= 20.0
        and float(ev["actual_disp_mm"]) < 5.0
    ):
        claims.append({
            "failure_mode": "zero_motion_slip",
            "phase": "grasp",
            "source": "deterministic",
            "cited_evidence": ["actual_disp_mm", "expected_disp_mm"],
            "summary": f"Object moved only {ev.get('actual_disp_mm')} mm vs expected {ev.get('expected_disp_mm')} mm.",
        })

    return claims


def verify_l4_claims(claims: list[dict[str, Any]], ev: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """L4 deterministic evidence verifier: prune any claim lacking valid, threshold-satisfying evidence."""
    verified: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    seen_modes: set[str] = set()

    for c in claims:
        if not isinstance(c, dict):
            pruned.append({"claim": c, "prune_reason": "malformed_non_dict_claim"})
            continue
        fm = str(c.get("failure_mode", ""))
        raw_cited = c.get("cited_evidence")
        if fm not in VALID_FAILURE_MODES:
            pruned.append({"claim": c, "prune_reason": f"unknown_failure_mode:{fm}"})
            continue
        if not isinstance(raw_cited, list) or not raw_cited:
            pruned.append({"claim": c, "prune_reason": "no_cited_evidence"})
            continue
        if not all(isinstance(k, str) and bool(k.strip()) for k in raw_cited):
            pruned.append({"claim": c, "prune_reason": "malformed_non_string_cited_evidence"})
            continue
        cited = list(raw_cited)
        req_keys = REQUIRED_EVIDENCE_BY_MODE.get(fm, set())
        missing_req = sorted(req_keys - set(cited))
        if missing_req:
            pruned.append({"claim": c, "prune_reason": f"missing_required_mode_evidence_keys:{missing_req}"})
            continue
        missing = [k for k in cited if (k not in ev) or (ev[k] is None)]
        if missing:
            pruned.append({"claim": c, "prune_reason": f"missing_evidence_keys:{missing}"})
            continue

        ok = False
        reason = "threshold_not_met"
        if fm == "vision_3d_offset":
            ok = ev.get("p_2d_to_3d_mm") is not None and float(ev["p_2d_to_3d_mm"]) >= 20.0
        elif fm in ("penetration_contact_spike", "gripper_too_tight"):
            ok = (not bool(ev.get("p_penetration_ok", False))) or (
                ev.get("max_penetration_mm") is not None and float(ev["max_penetration_mm"]) > 5.0
            )
        elif fm == "pelvis_imbalance":
            ok = (not bool(ev.get("p_balance_ok", False))) or (
                ev.get("pelvis_drop_mm") is not None and float(ev["pelvis_drop_mm"]) > 30.0
            )
        elif fm == "object_tipped_instead_of_lifted":
            ok = bool(ev.get("tipped_instead_of_lifted", False))
        elif fm == "cloth_clinging_on_release":
            ok = bool(ev.get("is_flex_object", False)) and (not bool(ev.get("p_release_detachment_ok", False)))
        elif fm == "gripper_too_high":
            ok = (not bool(ev.get("p_release_detachment_ok", False))) or (
                ev.get("actual_disp_mm") is not None
                and ev.get("expected_disp_mm") is not None
                and float(ev["actual_disp_mm"]) < 5.0
                and float(ev["expected_disp_mm"]) >= 20.0
            )
        elif fm == "zero_motion_slip":
            ok = (
                ev.get("actual_disp_mm") is not None
                and ev.get("expected_disp_mm") is not None
                and float(ev["actual_disp_mm"]) < 5.0
                and float(ev["expected_disp_mm"]) >= 20.0
            )

        if ok:
            if fm not in seen_modes:
                seen_modes.add(fm)
                c_copy = dict(c)
                c_copy["verified_values"] = {k: ev[k] for k in cited}
                verified.append(c_copy)
        else:
            pruned.append({"claim": c, "prune_reason": reason})

    return verified, pruned


def diagnose_trajectory(
    verify_report: dict[str, Any],
    vision_spec: dict[str, Any] | None = None,
    *,
    extra_candidate_claims: list[dict[str, Any]] | None = None,
    use_deepseek: bool = False,
    deepseek_socket: str | None = None,
) -> dict[str, Any]:
    """Run full L1->L2->L3->L4 evidence-grounded trajectory diagnosis."""
    probe = probe_verify_report(verify_report, vision_spec)
    ev = _build_flat_evidence(verify_report, probe)

    l1 = build_l1_chronological_summary(ev)
    l2 = build_l2_phase_alignment(ev)
    l3_raw = generate_l3_claims_deterministic(ev)
    if extra_candidate_claims:
        l3_raw = l3_raw + list(extra_candidate_claims)

    engine_mode = "offline_deterministic"
    if use_deepseek:
        ds_claims, engine_mode = _query_deepseek_l3_claims(ev, socket_path=deepseek_socket)
        if ds_claims:
            l3_raw = l3_raw + ds_claims

    l4_verified, l4_pruned = verify_l4_claims(l3_raw, ev)

    return {
        "status": "healthy" if (probe["all_probes_pass"] and not l4_verified) else "diagnosed_issues",
        "all_probes_pass": probe["all_probes_pass"],
        "engine_mode": engine_mode,
        "e2rua_probe": probe,
        "L1_chronological_events": l1,
        "L2_phase_alignment": l2,
        "L3_candidate_claims_count": len(l3_raw),
        "L4_verified_claims": l4_verified,
        "pruned_unsupported_claims": l4_pruned,
        "verified_failure_modes": [c["failure_mode"] for c in l4_verified],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 4-stage evidence-grounded trajectory diagnosis.")
    ap.add_argument("verify_json", type=Path)
    ap.add_argument("--vision-json", type=Path, default=None)
    ap.add_argument("--use-deepseek", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ver = json.loads(args.verify_json.read_text(encoding="utf-8"))
    vis = json.loads(args.vision_json.read_text(encoding="utf-8")) if (args.vision_json and args.vision_json.exists()) else None
    out = diagnose_trajectory(ver, vis, use_deepseek=args.use_deepseek)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
