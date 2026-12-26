"""Single-video from-scratch frame-0-locked MuJoCo scene builder for Real2Sim 1217 v2.

Given ONE anonymous real video (MP4) and a fresh output directory:
  1. Invokes the unmodified isolated generator (`launcher32/private.py run`) with
     host gate token passed strictly via file descriptor (>= 3, never env/argv/logs).
  2. Packages a standalone portable scene bundle via `portable32/collect.py`
     (with automatic fallback to `review60_1/collect.py` only when a single-level
     sibling `<include>` triggers `unsupported MJCF element`).
  3. Renders frame 0 from the packaged scene and runs the hard frame-0 temporal
     drift gate (`v2_arch/perception/video_motion_tracker.py --sim-frame0`) to
     catch end-frame drift (e.g. F01/K08).
  4. Runs pre-freeze PBR lighting fit, `condim=6` rolling-friction refinement,
     and 2.0s gravity-settling verification (`v2_arch/scene/visual_refiner.py`).
  5. Freezes a clean self-contained bundle (`frozen/scene.xml`, `frozen/assets/`,
     `frozen/SHA256SUMS`), re-verifies 2.0s gravity stability on the frozen XML,
     and emits `build_report.json`.

Zero dataset priors, zero object-name hardcoding, zero modification to `launcher32`
or `portable32` or `author58_17`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V2_ROOT = HERE.parent
REG_ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from common import robot_hint as _rh  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_python_bin(launcher_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    cfg_path = launcher_dir / "ascend_npu.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        py = Path(cfg["python"]) / "bin" / "python"
        if py.is_file() and os.access(py, os.X_OK):
            return py
    return Path(sys.executable)


def normalize_robot_family(raw: str | None) -> str:
    """Normalize hardware.json route/temporal family or portable32 probe_family to canonical bucket."""
    return _rh.normalize_robot_family(raw)


_HUMANOID_CUES = {"shared_torso", "humanoid", "robot_knees", "knees"}
_DARK_SLENDER_JAW_CUES = {
    "dark_slender_jaws",
    "compact_slide",
    "piper_jaw_carriage",
    "aloha_printed_fingers",
}
_PANDA_PROXIMAL_CUES = {
    "bulbous_white_links",
    "panda_black_collars",
    "panda_flared_wrist",
    "recessed_stripe",
    "flared_wrist",
    "rounded_link",
}
_FAKE_TORSO_GEOM_RE = re.compile(
    r"(^|_)(torso|chest|pedestal|robot_stand|shoulder_beam)(_|$|[0-9])",
    re.IGNORECASE,
)


def check_robot_family_consistency(
    job_dir: Path,
    job_tag: str,
    probe_family: str | None,
    scene_xml: Path | None = None,
) -> dict[str, Any]:
    """Compare hardware.json multi-frame vote & hardware cues against final packaged probe_family.

    Never returns `robot_family_match=True` when `hardware_route` is `unknown` (low confidence).
    """
    hw_path = job_dir / "runs" / job_tag / "hardware.json"
    hw_obj: dict[str, Any] = {}
    try:
        if hw_path.is_file():
            loaded_hw = json.loads(hw_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hw, dict):
                hw_obj = loaded_hw
    except Exception:
        hw_obj = {}
    hw_route = hw_obj.get("route")
    hw_conf = hw_obj.get("confidence")
    temporal_fam = ((hw_obj.get("temporal") or {}).get("classification") or {}).get("family")

    route_norm = normalize_robot_family(hw_route)
    temporal_norm = normalize_robot_family(temporal_fam)
    probe_norm = normalize_robot_family(probe_family)

    # Collect hardware cues from color, detail, and temporal stages (excluding rejected locator proposals).
    # Only count Panda proximal cues as corroborated when emitted by a stage that actually supports Panda
    # (medium/high confidence with family=franka, or temporal mechanically_supported=panda) so an unsupported
    # cue inside an unknown(low) observation can never disable suspected_gripper_misclass.
    all_hw_cues: set[str] = set()
    supported_panda_prox_cues: set[str] = set()
    ev = hw_obj.get("evidence") or {}
    for stage_key in ("color", "detail"):
        stage_obj = ev.get(stage_key) or {}
        stage_cues = {str(c).lower() for c in (stage_obj.get("cues") or [])}
        all_hw_cues |= stage_cues
        if (
            normalize_robot_family(stage_obj.get("family")) == "franka_emika_panda"
            and str(stage_obj.get("confidence") or "").lower() in ("medium", "high")
        ):
            supported_panda_prox_cues |= (stage_cues & _PANDA_PROXIMAL_CUES)
    temp_obj = hw_obj.get("temporal") or {}
    temp_cls = temp_obj.get("classification") or {}
    temp_cues = {str(c).lower() for c in (temp_cls.get("cues") or [])}
    all_hw_cues |= temp_cues
    if normalize_robot_family(temp_obj.get("mechanically_supported")) == "franka_emika_panda":
        supported_panda_prox_cues |= (temp_cues & _PANDA_PROXIMAL_CUES)

    # Detect wrist-cam dark slender jaw -> Franka Panda false fallback (e.g. R2_08)
    suspected_gripper_misclass = False
    gripper_misclass_reasons: list[str] = []
    if route_norm == "unknown" and probe_norm == "franka_emika_panda":
        dark_hits = sorted(all_hw_cues & _DARK_SLENDER_JAW_CUES)
        if dark_hits and not supported_panda_prox_cues:
            suspected_gripper_misclass = True
            gripper_misclass_reasons.append(
                f"panda_installed_against_non_panda_jaws:{','.join(dark_hits)}"
            )

    # Truthful identity status: NEVER pretend `unknown(low)` is a confirmed `robot_family_match=True`!
    if route_norm != "unknown" and probe_norm != "unknown":
        match = route_norm == probe_norm
        mismatch = not match
        identity_status = "matched" if match else "mismatch"
        hardware_identity_verified = True
    elif route_norm == "unknown" and probe_norm != "unknown":
        match = False
        mismatch = suspected_gripper_misclass
        identity_status = (
            "suspected_gripper_misclass" if suspected_gripper_misclass else "unverified_hardware_unknown"
        )
        hardware_identity_verified = False
    elif route_norm != "unknown" and probe_norm == "unknown":
        match = False
        mismatch = True
        identity_status = "probe_unrecognized"
        hardware_identity_verified = False
    else:
        match = False
        mismatch = False
        identity_status = "both_unknown"
        hardware_identity_verified = False

    temporal_conflict = bool(
        route_norm != "unknown" and temporal_norm != "unknown" and route_norm != temporal_norm
    )

    # Generic humanoid-vs-dual-desktop-arm misclass detector:
    # If probe_family is Panda_dual / Piper_dual / ALOHA AND hardware.json cues mention shared_torso/humanoid/robot_knees
    # OR the compiled scene XML contains static fake torso/chest/shoulder_beam geoms under worldbody.
    suspected_humanoid_misclass = False
    humanoid_misclass_reasons: list[str] = []
    probe_low = str(probe_family or "").lower()
    if probe_low in ("panda_dual", "piper_dual", "aloha"):
        hit_cues = sorted(all_hw_cues & _HUMANOID_CUES)
        if hit_cues:
            suspected_humanoid_misclass = True
            humanoid_misclass_reasons.append(f"hardware_humanoid_cues:{','.join(hit_cues)}")
        if scene_xml is not None and scene_xml.is_file():
            try:
                wb = ET.parse(scene_xml).getroot().find("worldbody")
                if wb is not None:
                    torso_geoms = [
                        g.get("name", "")
                        for g in wb.findall("geom")
                        if _FAKE_TORSO_GEOM_RE.search(g.get("name") or "")
                    ]
                    if torso_geoms:
                        suspected_humanoid_misclass = True
                        humanoid_misclass_reasons.append(f"xml_companion_torso_geoms:{len(torso_geoms)}")
            except Exception:
                pass

    return {
        "hardware_json_found": hw_path.is_file(),
        "hardware_route": hw_route,
        "hardware_confidence": hw_conf,
        "hardware_route_norm": route_norm,
        "hardware_robot_id_source": hw_obj.get("robot_id_source") or "vision",
        "hardware_top_k_candidates": hw_obj.get("top_k_candidates") if isinstance(hw_obj.get("top_k_candidates"), list) else [],
        "hardware_temporal_family": temporal_fam,
        "hardware_temporal_norm": temporal_norm,
        "hardware_temporal_conflict": temporal_conflict,
        "probe_family": probe_family,
        "probe_family_norm": probe_norm,
        "identity_status": identity_status,
        "hardware_identity_verified": hardware_identity_verified,
        "robot_family_match": bool(
            match and (not suspected_humanoid_misclass) and (not suspected_gripper_misclass)
        ),
        "robot_family_mismatch": bool(
            mismatch or suspected_humanoid_misclass or suspected_gripper_misclass
        ),
        "suspected_humanoid_misclass": suspected_humanoid_misclass,
        "humanoid_misclass_reasons": humanoid_misclass_reasons,
        "suspected_gripper_misclass": suspected_gripper_misclass,
        "gripper_misclass_reasons": gripper_misclass_reasons,
    }


def detect_robot_family_and_keyframe(scene_xml: Path) -> tuple[str, str]:
    """Identify robot family and default keyframe purely from XML kinematics."""
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    body_names = {b.get("name", "") for b in root.findall(".//body")}
    key_names = [k.get("name", "") for k in root.findall(".//keyframe/key") if k.get("name")]
    hinge_joints = [j for j in root.findall(".//joint") if j.get("type", "hinge") == "hinge"]

    if "pelvis" in body_names and any("ankle_roll_link" in n for n in body_names):
        kf = "stand" if "stand" in key_names else (key_names[0] if key_names else "stand")
        return "unitree_g1", kf
    if len(hinge_joints) >= 5:
        for cand in ("arm_home", "neutral_pose", "home", "stand"):
            if cand in key_names:
                return "single_arm", cand
        return "single_arm", (key_names[0] if key_names else "home")
    return "unknown", (key_names[0] if key_names else "home")


def run_launcher32(
    video: Path,
    video_sha: str,
    launcher_dir: Path,
    token_file: Path,
    python_bin: Path,
    log_path: Path,
    timeout_s: int = 7200,
    *,
    robot_hint: str | None = None,
    robot_hint_source: str | None = None,
    robot_hint_arm_mode: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Invoke `launcher32/private.py run` with gate authorization passed via fd >= 3."""
    if not token_file.is_file():
        raise FileNotFoundError(f"Gate token file not found: {token_file}")
    private_py = launcher_dir / "private.py"
    if not private_py.is_file():
        raise FileNotFoundError(f"launcher32/private.py not found: {private_py}")

    raw_fd = os.open(str(token_file), os.O_RDONLY)
    # Guarantee fd >= 3 as required by launcher32/launch.py
    extra_fds: list[int] = []
    fd = raw_fd
    while fd < 3:
        extra_fds.append(fd)
        fd = os.dup(raw_fd)
    for old in extra_fds:
        os.close(old)

    t0 = time.monotonic()
    job_tag: str | None = None
    lines: list[str] = []
    cmd = [
        str(python_bin),
        "-IB",
        str(private_py),
        "run",
        str(video),
        "--sha256",
        video_sha,
        "--gate-fd",
        str(fd),
    ]
    if robot_hint:
        cmd.extend(["--robot-hint", str(robot_hint)])
        if robot_hint_source:
            cmd.extend(["--robot-hint-source", str(robot_hint_source)])
        if robot_hint_arm_mode:
            cmd.extend(["--robot-hint-arm-mode", str(robot_hint_arm_mode)])
    if int(top_k) != 3:
        cmd.extend(["--top-k", str(int(top_k))])
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            pass_fds=(fd,),
            bufsize=1,
        )
    finally:
        # Parent closes its copy right after fork/exec
        os.close(fd)

    try:
        assert proc.stdout is not None
        with log_path.open("w", encoding="utf-8") as logf:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                lines.append(line.rstrip("\n"))
                m = re.match(r"^JOB\s+([0-9a-f]{16})\s*$", line.strip())
                if m:
                    job_tag = m.group(1)
                    print(f"[from_scratch] launcher32 started JOB {job_tag}", flush=True)
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        rc = 124

    elapsed = round(time.monotonic() - t0, 2)
    if not job_tag:
        raise RuntimeError(
            f"launcher32 failed before emitting JOB tag (rc={rc}). Tail: {lines[-10:]}"
        )

    job_dir = launcher_dir / "jobs" / job_tag
    status_path = job_dir / "status.json"
    status_obj = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    return {
        "job_tag": job_tag,
        "job_dir": str(job_dir),
        "rc": rc,
        "generation_seconds": elapsed,
        "status": status_obj,
        "log_path": str(log_path),
    }


def _recover_single_arm_aloha_probe_family(
    probe_obj: dict[str, Any],
    relocated_xml: Path | None = None,
) -> tuple[str | None, bool]:
    """Recover single-arm ALOHA scenes misclassified as 'unrecognized_or_incomplete' by dual-arm template.

    Strict whitelist: only promotes when:
      (a) robot_schemas contains 'arm_ALOHA' with zero missing meshes, zero parent/transmission defects,
          and no other failing robot schema in robot_schemas;
      (b) missing_bodies (>= 9) and missing_actuators (>= 7) all belong exclusively to ONE side
          ('arm_right/' or 'arm_left/');
      (c) reload, idle, and dynamic checks are all literal True, and 6 <= actuators <= 8 (single arm);
      (d) relocated_xml (verified via XML parse) has ZERO bodies/actuators with the missing-side prefix
          and >= 6 bodies + >= 6 actuators with the kept-side prefix (proving an intact single arm and
          complete absence of a partially broken second arm).
    """
    ident = probe_obj.get("identity") if isinstance(probe_obj, dict) else None
    if not isinstance(ident, dict):
        return None, False
    probe_family = ident.get("family")
    if probe_family != "unrecognized_or_incomplete":
        return probe_family, False
    schemas = ident.get("robot_schemas")
    if not isinstance(schemas, dict) or "arm_ALOHA" not in schemas or len(schemas) != 1:
        return probe_family, False
    aloha_schema = schemas.get("arm_ALOHA")
    if not isinstance(aloha_schema, dict):
        return probe_family, False

    # (a) Strict structural integrity: zero missing reference meshes, zero parent/transmission defects
    if (
        aloha_schema.get("missing_reference_meshes") != []
        or aloha_schema.get("changed_parent") != []
        or aloha_schema.get("wrong_transmission") != []
    ):
        return probe_family, False

    # (b) Entire opposite arm missing: >= 9 missing bodies and >= 7 missing actuators, all under SAME side prefix
    missing_bodies = aloha_schema.get("missing_bodies")
    missing_actuators = aloha_schema.get("missing_actuators")
    if (
        not isinstance(missing_bodies, list)
        or not isinstance(missing_actuators, list)
        or len(missing_bodies) < 9
        or len(missing_actuators) < 7
        or not all(isinstance(x, str) for x in missing_bodies)
        or not all(isinstance(x, str) for x in missing_actuators)
    ):
        return probe_family, False

    missing_prefix: str | None = None
    for prefix in ("arm_right/", "arm_left/"):
        if all(x.startswith(prefix) for x in missing_bodies) and all(x.startswith(prefix) for x in missing_actuators):
            missing_prefix = prefix
            break
    if missing_prefix is None:
        return probe_family, False

    # (c) reload, idle, and dynamic checks must all be literal True, and single-arm actuator count 6..8
    checks = probe_obj.get("checks")
    if not isinstance(checks, dict):
        return probe_family, False
    if not (
        checks.get("reload") is True
        and checks.get("idle") is True
        and checks.get("dynamic") is True
    ):
        return probe_family, False
    actuators = ident.get("actuators")
    if not isinstance(actuators, int) or isinstance(actuators, bool) or not (6 <= actuators <= 8):
        return probe_family, False

    # (d) Independent XML verification: entire missing side absent AND surviving side intact
    if relocated_xml is None or not Path(relocated_xml).is_file():
        return probe_family, False
    try:
        root = ET.parse(relocated_xml).getroot()
    except Exception:
        return probe_family, False
    kept_prefix = "arm_left/" if missing_prefix == "arm_right/" else "arm_right/"
    kept_bodies = 0
    for b in root.iter("body"):
        bn = b.get("name") or ""
        if bn.startswith(missing_prefix):
            return probe_family, False
        if bn.startswith(kept_prefix):
            kept_bodies += 1
    kept_acts = 0
    for act_block in root.findall("actuator"):
        for act in list(act_block):
            an = act.get("name") or ""
            if an.startswith(missing_prefix):
                return probe_family, False
            if an.startswith(kept_prefix):
                kept_acts += 1
    if kept_bodies < 6 or kept_acts < 6:
        return probe_family, False

    return "aloha", True


def run_portable_collect(
    job_dir: Path,
    portable_dir: Path,
    review60_dir: Path | None,
    python_bin: Path,
    collect_name: str,
    log_dir: Path,
) -> dict[str, Any]:
    """Package a finished launcher32 job via portable32/collect.py (with sibling-include fallback)."""

    def _invoke(collect_root: Path, label: str) -> tuple[int, Path, str]:
        script = collect_root / "collect.py"
        cmd = [str(python_bin), "-IB", str(script), str(job_dir), "--name", collect_name]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        (log_dir / f"collect_{label}.log").write_text(out_text, encoding="utf-8")
        result_dir = collect_root / "results" / collect_name
        return proc.returncode, result_dir, out_text

    packager = "portable32"
    rc, result_dir, out_text = _invoke(portable_dir, "portable32")
    status_file = result_dir / "status.json"
    status_obj = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}

    # Fallback only for the documented single-level sibling <include> case (review60/README.md)
    err_str = str(status_obj.get("error", "")) + "\n" + out_text
    if (
        rc != 0
        and not (result_dir / "package" / "relocated.xml").is_file()
        and "unsupported MJCF element" in err_str
        and review60_dir is not None
        and (review60_dir / "collect.py").is_file()
    ):
        packager = "review60_sibling_fallback"
        rc, result_dir, out_text = _invoke(review60_dir, "review60_fallback")
        status_file = result_dir / "status.json"
        status_obj = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}

    probe_file = result_dir / "probe.json"
    probe_obj = json.loads(probe_file.read_text(encoding="utf-8")) if probe_file.is_file() else {}
    relocated_xml = result_dir / "package" / "relocated.xml"
    if not relocated_xml.is_file():
        raise RuntimeError(
            f"Packaging via {packager} did not produce package/relocated.xml (rc={rc}): "
            f"{status_obj.get('error', out_text[-400:])}"
        )

    probe_family, recovered_single_arm_aloha = _recover_single_arm_aloha_probe_family(probe_obj, relocated_xml)
    pkg_info: dict[str, Any] = {
        "packager": packager,
        "rc": rc,
        "result_dir": str(result_dir),
        "package_dir": str(result_dir / "package"),
        "status": status_obj,
        "probe_passed": bool(probe_obj.get("passed", False)),
        "probe_checks": probe_obj.get("checks", {}),
        "probe_family": probe_family,
        "asset_count": int(status_obj.get("asset_count", 0)),
    }
    if recovered_single_arm_aloha:
        pkg_info["probe_family_recovered_single_arm_aloha"] = True
    return pkg_info


def render_sim_frame0_subprocess(
    scene_xml: Path,
    out_png: Path,
    keyframe: str,
    python_bin: Path,
) -> None:
    """Render frame 0 from the packaged scene XML in an isolated subprocess (osmesa)."""
    code = (
        "import sys, cv2\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from visual_refiner import render_main\n"
        "img = render_main(Path(sys.argv[1]), keyframe=sys.argv[3])\n"
        "Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)\n"
        "ok = cv2.imwrite(sys.argv[2], img)\n"
        "if not ok: raise RuntimeError('cv2.imwrite failed')\n"
    )
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [str(python_bin), "-c", code, str(scene_xml), str(out_png), keyframe],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not out_png.is_file():
        raise RuntimeError(f"Failed rendering sim frame 0: {proc.stderr or proc.stdout}")


def run_frame0_gate(
    video: Path,
    sim_frame0_png: Path,
    out_json: Path,
    python_bin: Path,
) -> dict[str, Any]:
    """Run v2_arch/perception/video_motion_tracker.py --sim-frame0 as a hard frame-0 gate."""
    tracker = V2_ROOT / "perception" / "video_motion_tracker.py"
    cmd = [
        str(python_bin),
        str(tracker),
        str(video),
        "--sim-frame0",
        str(sim_frame0_png),
        "--out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"video_motion_tracker failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    report = json.loads(out_json.read_text(encoding="utf-8"))
    align = report.get("sim_temporal_alignment")
    if not isinstance(align, dict):
        raise RuntimeError("video_motion_tracker did not emit sim_temporal_alignment")
    return {
        "passed": not bool(align.get("temporal_drift_to_end", True)),
        "sim_temporal_alignment": align,
        "homography_inlier_ratio": (report.get("motion") or {}).get("homography_inlier_ratio"),
        "num_change_regions": len((report.get("motion") or {}).get("change_regions") or []),
        "report_path": str(out_json),
    }


def run_visual_refiner(
    scene_xml: Path,
    video: Path,
    refine_dir: Path,
    keyframe: str,
    python_bin: Path,
) -> dict[str, Any]:
    """Run v2_arch/scene/visual_refiner.py for pre-freeze PBR + condim=6 + 2.0s gravity check."""
    refiner = HERE / "visual_refiner.py"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        str(python_bin),
        str(refiner),
        str(scene_xml),
        str(video),
        str(refine_dir),
        "--keyframe",
        keyframe,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    rep_path = refine_dir / "refine_report.json"
    if proc.returncode != 0 or not rep_path.is_file():
        raise RuntimeError(f"visual_refiner failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    return json.loads(rep_path.read_text(encoding="utf-8"))


def _recover_prefreeze_scene_in_process(
    in_xml: Path,
    step_a: Path,
    step_b: Path,
    out_xml: Path,
    kf: str,
    settle_seconds: float = 2.0,
) -> dict[str, Any]:
    """Generic, zero-hardcoding pre-freeze geometry & gravity settling recovery.

    Never relaxes the 5.0 mm idle gate, never changes gravity/masses/collision masks, and
    never hardcodes robot/joint/object names:
      1. Resolves initial articulated-robot keyframe penetrations (robot-self collisions such
         as shoulder-vs-torso or curled finger-vs-finger, non-foot robot-vs-static furniture
         overlaps, and floating-base foot-into-floor sinks > 2.0 mm) via analytical MuJoCo
         contact Jacobians (minimum-norm Damped Least Squares restricted strictly to kinematic
         chain joints between the colliding bodies, excluding ground-supporting leg chains),
         mapping `<keyframe>` `qpos` to exact position-servo `ctrl` via actuator gear/gain/bias
         and verifying absolute dynamic stability (drop, tilt, XY drift, velocity) over >= 1.0 s.
      2. Applies bounded Z de-penetration lift (<= 0.03 m) to non-robot free bodies penetrating
         world-fixed strictly-upward supports (normal_z > 0.30) by > 0.5 mm, runs native
         `[0, 0, -9.81]` gravity settling, checks full-window stability & bounded object motion,
         and bakes settled non-robot free-body poses back into XML & the active keyframe.
    """
    import mujoco as mj
    import numpy as np

    # Preserve all geom collision masks untouched (never disable visual colliders without proving coverage)
    cleaned_vis: list[str] = []
    work_xml = in_xml

    def _ancestors(model: Any, bi: int) -> list[int]:
        out: list[int] = []
        cur = int(bi)
        while cur > 0:
            out.append(cur)
            cur = int(model.body_parentid[cur])
        out.append(0)
        return out

    def _is_world_fixed(model: Any, bi: int) -> bool:
        cur = int(bi)
        while cur > 0:
            if int(model.body_jntnum[cur]) > 0:
                return False
            cur = int(model.body_parentid[cur])
        return True

    def _lca(model: Any, b1: int, b2: int) -> int:
        a1 = set(_ancestors(model, b1))
        for b in _ancestors(model, b2):
            if b in a1:
                return b
        return 0

    def _joints_on_path(model: Any, b: int, anc: int) -> list[int]:
        jids: list[int] = []
        cur = int(b)
        while cur != anc and cur > 0:
            j0 = int(model.body_jntadr[cur])
            jn = int(model.body_jntnum[cur])
            for j in range(j0, j0 + jn):
                jids.append(j)
            cur = int(model.body_parentid[cur])
        return jids

    def _position_servo_mapping(model: Any, aid: int) -> tuple[float, float] | None:
        """Return exact (scale, offset) s.t. static equilibrium ctrl_eq(q) = offset + scale * q, or None."""
        if (
            int(model.actuator_trntype[aid]) != int(mj.mjtTrn.mjTRN_JOINT)
            or int(model.actuator_gaintype[aid]) != int(mj.mjtGain.mjGAIN_FIXED)
            or int(model.actuator_biastype[aid]) != int(mj.mjtBias.mjBIAS_AFFINE)
            or int(model.actuator_dyntype[aid]) != int(mj.mjtDyn.mjDYN_NONE)
        ):
            return None
        gear0 = float(model.actuator_gear[aid, 0])
        if abs(gear0) <= 1e-6 or any(abs(float(model.actuator_gear[aid, k])) > 1e-9 for k in range(1, 6)):
            return None
        g0 = float(model.actuator_gainprm[aid, 0])
        b0 = float(model.actuator_biasprm[aid, 0])
        b1 = float(model.actuator_biasprm[aid, 1])
        # Restoring position servo requires g0 and b1 to have opposite non-zero signs (so f_q = gear^2 * b1 < 0)
        if abs(g0) <= 1e-6 or b1 >= -1e-6 or (g0 * b1) >= -1e-12:
            return None
        scale = -(b1 * gear0) / g0
        offset = -b0 / g0
        if not (math.isfinite(scale) and math.isfinite(offset) and abs(scale) > 1e-6):
            return None
        return float(scale), float(offset)

    m = mj.MjModel.from_xml_path(str(work_xml))
    if not np.allclose(m.opt.gravity, [0.0, 0.0, -9.81], atol=1e-3):
        return {"ok": False, "error": f"non_standard_gravity:{m.opt.gravity.tolist()}"}
    orig_qpos0 = m.qpos0.copy()

    d = mj.MjData(m)
    kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, kf) if kf else -1
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    # Partition bodies purely from kinematics: articulated robot subtrees vs non-robot free bodies
    nonfree_roots: set[int] = set()
    nonfree_bodies: set[int] = set()
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) != int(mj.mjtJoint.mjJNT_FREE):
            b = int(m.jnt_bodyid[jid])
            while b > 0:
                nonfree_bodies.add(b)
                pb = int(m.body_parentid[b])
                if pb == 0:
                    nonfree_roots.add(b)
                b = pb

    robot_bodies: set[int] = set()
    for bi in range(1, m.nbody):
        if any(a in nonfree_roots for a in _ancestors(m, bi)):
            robot_bodies.add(bi)

    free_robot_roots: dict[int, tuple[str, int]] = {}
    for rroot in nonfree_roots:
        j0, jn = int(m.body_jntadr[rroot]), int(m.body_jntnum[rroot])
        for j in range(j0, j0 + jn):
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE):
                rname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, rroot) or ""
                free_robot_roots[rroot] = (rname, int(m.jnt_qposadr[j]))
                break

    free_bodies: dict[int, tuple[str, int]] = {}
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
            bid = int(m.jnt_bodyid[jid])
            bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or ""
            if bname and bid not in nonfree_bodies and bid not in robot_bodies:
                free_bodies[bid] = (bname, int(m.jnt_qposadr[jid]))

    # 2a. Floating-base ground-foot Z calibration (only if ALL ground contacts sink > 2.0 mm)
    rob_min_z = min(
        (
            float(d.geom_xpos[g, 2])
            for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) in robot_bodies
            and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
        ),
        default=0.0,
    )
    support_foot_bodies: set[int] = set()
    foot_pen_by_root: dict[int, list[float]] = {}
    for ci in range(d.ncon):
        c = d.contact[ci]
        b1, b2 = int(m.geom_bodyid[int(c.geom1)]), int(m.geom_bodyid[int(c.geom2)])
        for br, bs in ((b1, b2), (b2, b1)):
            if br in robot_bodies and _is_world_fixed(m, bs):
                rroot = _ancestors(m, br)[-2]
                if (
                    rroot in free_robot_roots
                    and abs(float(c.frame[2])) > 0.70
                    and float(c.pos[2]) <= rob_min_z + 0.15
                ):
                    support_foot_bodies.add(br)
                    if abs(float(c.frame[2])) > 0.85:
                        foot_pen_by_root.setdefault(rroot, []).append(float(-c.dist))

    robot_root_lift_m: dict[str, float] = {}
    for rroot, pens in foot_pen_by_root.items():
        if pens and min(pens) > 0.002:
            rname, qadr = free_robot_roots[rroot]
            dz = float(min(max(pens) + 0.0005, 0.025))
            d.qpos[qadr + 2] += dz
            if rname:
                robot_root_lift_m[rname] = round(dz, 5)
    if robot_root_lift_m:
        mj.mj_forward(m, d)

    # Identify ground-supporting leg joints on floating-base robots (never altered during upper-body DLS)
    support_leg_joints: set[int] = set()
    for fb in support_foot_bodies:
        rroot = _ancestors(m, fb)[-2]
        if rroot in free_robot_roots:
            support_leg_joints.update(_joints_on_path(m, fb, rroot))

    # 2b. Generic analytical Jacobian DLS de-penetration for articulated robot keyframe joints
    robot_joints_modified: dict[str, float] = {}
    robot_depen_info: dict[str, Any] = {"attempted": False, "applied": False}
    q_rob_final = d.qpos.copy()
    ctrl_rob_final = d.ctrl.copy()

    jnt_acts: dict[int, list[int]] = {}
    for aid in range(m.nu):
        if int(m.actuator_trntype[aid]) == int(mj.mjtTrn.mjTRN_JOINT):
            jnt_acts.setdefault(int(m.actuator_trnid[aid, 0]), []).append(aid)

    movable: dict[int, tuple[int, int, float, float, list[tuple[int, float, float]]]] = {}
    for jid, aids in jnt_acts.items():
        if jid in support_leg_joints:
            continue
        jt = int(m.jnt_type[jid])
        if jt not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            continue
        act_maps: list[tuple[int, float, float]] = []
        valid_all = True
        for a in aids:
            mp = _position_servo_mapping(m, a)
            if mp is None:
                valid_all = False
                break
            act_maps.append((a, mp[0], mp[1]))
        if not valid_all or not act_maps:
            continue
        qadr = int(m.jnt_qposadr[jid])
        vadr = int(m.jnt_dofadr[jid])
        lo, hi = -1e6, 1e6
        if bool(m.jnt_limited[jid]):
            lo = max(lo, float(m.jnt_range[jid, 0]))
            hi = min(hi, float(m.jnt_range[jid, 1]))
        for a, scale, offset in act_maps:
            if bool(m.actuator_ctrllimited[a]):
                q_c1 = (float(m.actuator_ctrlrange[a, 0]) - offset) / scale
                q_c2 = (float(m.actuator_ctrlrange[a, 1]) - offset) / scale
                lo = max(lo, min(q_c1, q_c2))
                hi = min(hi, max(q_c1, q_c2))
        if hi - lo < 1e-4:
            continue
        margin = min(0.01, 0.05 * (hi - lo))
        movable[jid] = (qadr, vadr, lo + margin, hi - margin, act_maps)

    def _robot_chain_anc(bi: int) -> int:
        rroot = _ancestors(m, bi)[-2]
        # Floating-base robot: stop at rroot (never touch freejoint); fixed-base robot: include joints on rroot (anc=0)
        return rroot if rroot in free_robot_roots else 0

    def _collect_robot_offending(data_ref: Any, pen_thr: float = 0.0005, free_pen_thr: float = 0.0025) -> list[tuple[Any, ...]]:
        offs: list[tuple[Any, ...]] = []
        for ci in range(data_ref.ncon):
            c = data_ref.contact[ci]
            pen = float(-c.dist)
            if pen <= pen_thr:
                continue
            b1 = int(m.geom_bodyid[int(c.geom1)])
            b2 = int(m.geom_bodyid[int(c.geom2)])
            r1, r2 = (b1 in robot_bodies), (b2 in robot_bodies)
            if r1 and r2:
                lca = _lca(m, b1, b2)
                allowed = [j for j in (_joints_on_path(m, b1, lca) + _joints_on_path(m, b2, lca)) if j in movable]
                if allowed:
                    offs.append((pen, b1, b2, c.pos.copy(), c.frame[:3].copy(), allowed, "self"))
            elif r1 and _is_world_fixed(m, b2) and (b1 not in support_foot_bodies):
                allowed = [j for j in _joints_on_path(m, b1, _robot_chain_anc(b1)) if j in movable]
                if allowed:
                    offs.append((pen, b1, b2, c.pos.copy(), c.frame[:3].copy(), allowed, "static"))
            elif r2 and _is_world_fixed(m, b1) and (b2 not in support_foot_bodies):
                allowed = [j for j in _joints_on_path(m, b2, _robot_chain_anc(b2)) if j in movable]
                if allowed:
                    offs.append((pen, b1, b2, c.pos.copy(), c.frame[:3].copy(), allowed, "static"))
            elif pen > free_pen_thr:
                if r1 and (b2 in free_bodies) and (b1 not in support_foot_bodies):
                    allowed = [j for j in _joints_on_path(m, b1, _robot_chain_anc(b1)) if j in movable]
                    if allowed:
                        offs.append((pen, b1, b2, c.pos.copy(), c.frame[:3].copy(), allowed, "robot_free"))
                elif r2 and (b1 in free_bodies) and (b2 not in support_foot_bodies):
                    allowed = [j for j in _joints_on_path(m, b2, _robot_chain_anc(b2)) if j in movable]
                    if allowed:
                        offs.append((pen, b1, b2, c.pos.copy(), c.frame[:3].copy(), allowed, "robot_free"))
        return offs

    if kid >= 0 and movable:
        q0_rob = d.qpos.copy()
        ctrl0_rob = d.ctrl.copy()
        q_cur = q0_rob.copy()
        offs_init = _collect_robot_offending(d)
        if offs_init:
            robot_depen_info["attempted"] = True
            robot_depen_info["before_t0_robot_pen_mm"] = round(max(o[0] for o in offs_init) * 1000.0, 3)
            max_total_delta = 0.85
            jac1 = np.zeros((3, m.nv), dtype=np.float64)
            jac2 = np.zeros((3, m.nv), dtype=np.float64)

            def _eval_q(q_vec: Any) -> tuple[float, float, list[tuple[Any, ...]]]:
                d.qpos[:] = q_vec
                d.qvel[:] = 0.0
                mj.mj_forward(m, d)
                offs = _collect_robot_offending(d)
                if not offs:
                    return 0.0, 0.0, []
                return max(o[0] for o in offs), sum(o[0] * o[0] for o in offs), offs

            def _sync_ctrl(q_vec: Any) -> Any:
                c_out = ctrl0_rob.copy()
                for _jid, (qadr, _, _, _, act_maps) in movable.items():
                    dq = float(q_vec[qadr] - q0_rob[qadr])
                    if abs(dq) > 1e-7:
                        for a, scale, _offset in act_maps:
                            val = float(ctrl0_rob[a] + scale * dq)
                            if bool(m.actuator_ctrllimited[a]):
                                val = float(np.clip(val, float(m.actuator_ctrlrange[a, 0]), float(m.actuator_ctrlrange[a, 1])))
                            c_out[a] = val
                return c_out

            def _run_dls_pass(q_start: Any, target_clear: float, seed_offs: list[tuple[Any, ...]] | None = None) -> Any:
                q_loc = q_start.copy()
                for it in range(50):
                    max_p, sum_sq, offs = _eval_q(q_loc)
                    if it == 0 and seed_offs:
                        # Inject dynamic-sag contacts if t=0 was already clear
                        offs = list(offs) + list(seed_offs)
                        max_p = max(max_p, max(o[0] for o in seed_offs))
                        sum_sq = sum_sq + sum(o[0] * o[0] for o in seed_offs)
                    elif max_p <= 0.0005:
                        break
                    active_j = sorted({j for o in offs for j in o[5]})
                    if not active_j:
                        break
                    j2col = {j: idx for idx, j in enumerate(active_j)}
                    J_rows: list[Any] = []
                    rhs: list[float] = []
                    for pen, b1, b2, cpos, cnorm, allowed, _kind in offs:
                        mj.mj_jac(m, d, jac1, None, cpos, b1)
                        mj.mj_jac(m, d, jac2, None, cpos, b2)
                        # MuJoCo contact.frame[:3] points from geom1 -> geom2
                        grad_v = cnorm @ (jac2 - jac1)
                        row = np.zeros(len(active_j), dtype=np.float64)
                        for j in allowed:
                            _, vadr, _, _, _ = movable[j]
                            row[j2col[j]] = grad_v[vadr]
                        if float(np.linalg.norm(row)) > 1e-6:
                            J_rows.append(row)
                            rhs.append(min(pen + target_clear, 0.006))
                    improved = False
                    if J_rows:
                        J_mat = np.asarray(J_rows, dtype=np.float64)
                        rhs_v = np.asarray(rhs, dtype=np.float64)
                        lam = 0.04
                        A = J_mat @ J_mat.T + (lam * lam) * np.eye(len(J_rows))
                        dq_sub = J_mat.T @ np.linalg.solve(A, rhs_v)
                        for scale in (1.0, 0.5, 0.25):
                            q_try = q_loc.copy()
                            for j, idx in j2col.items():
                                qadr, _, lo, hi, _ = movable[j]
                                step = float(np.clip(scale * dq_sub[idx], -0.12, 0.12))
                                q_lo = max(lo, float(q0_rob[qadr]) - max_total_delta)
                                q_hi = min(hi, float(q0_rob[qadr]) + max_total_delta)
                                q_try[qadr] = float(np.clip(q_loc[qadr] + step, q_lo, q_hi))
                            mp2, ss2, _ = _eval_q(q_try)
                            if (it == 0 and seed_offs and mp2 <= 0.0005) or mp2 < max_p - 1e-5 or (mp2 <= max_p + 1e-5 and ss2 < sum_sq - 1e-10):
                                q_loc = q_try
                                improved = True
                                break
                    if not improved:
                        best_try = None
                        best_key = (max_p, sum_sq)
                        for j in active_j:
                            qadr, _, lo, hi, _ = movable[j]
                            q_lo = max(lo, float(q0_rob[qadr]) - max_total_delta)
                            q_hi = min(hi, float(q0_rob[qadr]) + max_total_delta)
                            for cand_q in (q_loc[qadr] + 0.12, q_loc[qadr] - 0.12, 0.5 * (lo + hi)):
                                q_try = q_loc.copy()
                                q_try[qadr] = float(np.clip(cand_q, q_lo, q_hi))
                                mp2, ss2, _ = _eval_q(q_try)
                                if (mp2, ss2) < best_key:
                                    best_key = (mp2, ss2)
                                    best_try = q_try
                        if best_try is not None and best_key[0] < max_p - 1e-5:
                            q_loc = best_try
                        else:
                            break
                return q_loc

            robot_dof_indices: list[int] = []
            for jid_r in range(m.njnt):
                if int(m.jnt_bodyid[jid_r]) in robot_bodies:
                    v0 = int(m.jnt_dofadr[jid_r])
                    nv_j = 6 if int(m.jnt_type[jid_r]) == int(mj.mjtJoint.mjJNT_FREE) else (3 if int(m.jnt_type[jid_r]) == int(mj.mjtJoint.mjJNT_BALL) else 1)
                    robot_dof_indices.extend(range(v0, v0 + nv_j))

            def _probe_dynamic_sag(q_vec: Any, c_vec: Any, probe_s: float = 1.0) -> dict[str, Any]:
                dp = mj.MjData(m)
                dp.qpos[:] = q_vec
                dp.qvel[:] = 0.0
                if m.nu > 0:
                    dp.ctrl[:] = c_vec
                mj.mj_forward(m, dp)
                p0_map = {rr: dp.xpos[rr].copy() for rr in free_robot_roots}
                R0_map = {rr: dp.xmat[rr].reshape(3, 3).copy() for rr in free_robot_roots}
                max_drop = 0.0
                max_xy = 0.0
                max_tilt_deg = 0.0
                worst_dyn_offs: list[tuple[Any, ...]] = []
                worst_dyn_pen = 0.0
                psteps = max(2, int(round(probe_s / float(m.opt.timestep))))
                for _ in range(psteps):
                    if m.nu > 0:
                        dp.ctrl[:] = c_vec
                    mj.mj_step(m, dp)
                    if not (np.all(np.isfinite(dp.qpos)) and np.all(np.isfinite(dp.qvel))):
                        return {
                            "ok": False, "drop_m": 999.0, "xy_drift_m": 999.0,
                            "tilt_deg": 180.0, "final_qvel": 999.0, "dyn_offs": [],
                        }
                    for rr, p0 in p0_map.items():
                        cur_p = dp.xpos[rr]
                        max_drop = max(max_drop, float(p0[2] - cur_p[2]))
                        max_xy = max(max_xy, float(np.hypot(cur_p[0] - p0[0], cur_p[1] - p0[1])))
                        R_cur = dp.xmat[rr].reshape(3, 3)
                        cos_t = float(np.clip(np.dot(R0_map[rr][:, 2], R_cur[:, 2]), -1.0, 1.0))
                        max_tilt_deg = max(max_tilt_deg, float(math.degrees(math.acos(cos_t))))
                    o_step = _collect_robot_offending(dp, pen_thr=0.002, free_pen_thr=0.004)
                    if o_step:
                        mp_s = max(o[0] for o in o_step)
                        if mp_s > worst_dyn_pen:
                            worst_dyn_pen = mp_s
                            worst_dyn_offs = o_step
                final_qvel = float(np.max(np.abs(dp.qvel[robot_dof_indices]))) if robot_dof_indices else 0.0
                return {
                    "ok": True,
                    "drop_m": max_drop,
                    "xy_drift_m": max_xy,
                    "tilt_deg": max_tilt_deg,
                    "final_qvel": final_qvel,
                    "dyn_offs": worst_dyn_offs,
                }

            probe_dur = max(1.0, min(1.5, float(settle_seconds)))
            q_cur = _run_dls_pass(q_cur, target_clear=0.0025)
            ctrl_cur = _sync_ctrl(q_cur)
            base_pr = _probe_dynamic_sag(q0_rob, ctrl0_rob, probe_s=probe_dur)
            pr = _probe_dynamic_sag(q_cur, ctrl_cur, probe_s=probe_dur)
            if pr["ok"] and pr["dyn_offs"] and max(o[0] for o in pr["dyn_offs"]) > 0.003:
                q_cur2 = _run_dls_pass(q_cur, target_clear=0.004, seed_offs=pr["dyn_offs"])
                ctrl_cur2 = _sync_ctrl(q_cur2)
                pr2 = _probe_dynamic_sag(q_cur2, ctrl_cur2, probe_s=probe_dur)
                if pr2["ok"] and (not pr2["dyn_offs"] or max(o[0] for o in pr2["dyn_offs"]) < max(o[0] for o in pr["dyn_offs"])):
                    q_cur, ctrl_cur, pr = q_cur2, ctrl_cur2, pr2

            after_t0_p, _, _ = _eval_q(q_cur)
            # Absolute dynamic stability ceilings + relative non-regression vs baseline
            drop_limit = min(0.030, max(0.014, (base_pr["drop_m"] + 0.006) if base_pr["ok"] else 0.014))
            tilt_limit = min(20.0, max(12.0, (base_pr["tilt_deg"] + 4.0) if base_pr["ok"] else 12.0))
            xy_limit = min(0.120, max(0.050, (base_pr["xy_drift_m"] + 0.015) if base_pr["ok"] else 0.050))
            stable_probe = bool(
                pr["ok"]
                and pr["drop_m"] <= drop_limit
                and pr["tilt_deg"] <= tilt_limit
                and pr["xy_drift_m"] <= xy_limit
                and pr["final_qvel"] <= 0.75
            )
            if stable_probe and after_t0_p < max(o[0] for o in offs_init) - 1e-4:
                q_rob_final = q_cur.copy()
                ctrl_rob_final = ctrl_cur.copy()
                for jid, (qadr, _, _, _, _) in movable.items():
                    dq = float(q_rob_final[qadr] - q0_rob[qadr])
                    if abs(dq) > 1e-5:
                        jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, jid) or f"j{jid}"
                        robot_joints_modified[jn] = round(dq, 4)
                robot_depen_info["applied"] = bool(robot_joints_modified)
                robot_depen_info["after_t0_robot_pen_mm"] = round(after_t0_p * 1000.0, 3)
                robot_depen_info["probe_duration_s"] = round(probe_dur, 2)
                robot_depen_info["probe_pelvis_drop_mm"] = round(pr["drop_m"] * 1000.0, 3)
                robot_depen_info["probe_pelvis_tilt_deg"] = round(pr["tilt_deg"], 3)
                robot_depen_info["probe_pelvis_xy_drift_mm"] = round(pr["xy_drift_m"] * 1000.0, 3)
                robot_depen_info["probe_final_robot_qvel"] = round(pr["final_qvel"], 4)
                robot_depen_info["modified_joints_rad"] = robot_joints_modified
            else:
                robot_depen_info["applied"] = False
                robot_depen_info["rollback_reason"] = (
                    f"probe_ok={pr['ok']},drop_mm={pr['drop_m']*1000:.2f},tilt_deg={pr['tilt_deg']:.2f},"
                    f"xy_mm={pr['xy_drift_m']*1000:.2f},qvel={pr['final_qvel']:.3f},after_t0_mm={after_t0_p*1000:.3f}"
                )

    # Refresh state with accepted robot pose before measuring non-robot free-body contacts
    d.qpos[:] = q_rob_final
    d.qvel[:] = 0.0
    if m.nu > 0:
        d.ctrl[:] = ctrl_rob_final
    mj.mj_forward(m, d)

    # 3. Generic t=0 non-robot free-body Z de-penetration lift (strictly upward static supports only, <= 0.03 m)
    lift_m: dict[str, float] = {}
    for ci in range(d.ncon):
        c = d.contact[ci]
        if c.dist >= -0.0005:
            continue
        pen_m = float(-c.dist)
        b1 = int(m.geom_bodyid[int(c.geom1)])
        b2 = int(m.geom_bodyid[int(c.geom2)])
        # contact.frame[:3] points geom1 -> geom2; strictly upward support normal pushing free body up has nz > 0.30
        if b1 in free_bodies and _is_world_fixed(m, b2):
            if float(-c.frame[2]) > 0.30:
                bname = free_bodies[b1][0]
                lift_m[bname] = max(lift_m.get(bname, 0.0), min(pen_m + 0.004, 0.03))
        elif b2 in free_bodies and _is_world_fixed(m, b1):
            if float(c.frame[2]) > 0.30:
                bname = free_bodies[b2][0]
                lift_m[bname] = max(lift_m.get(bname, 0.0), min(pen_m + 0.004, 0.03))

    tree = ET.parse(work_xml)
    root = tree.getroot()
    if robot_root_lift_m or lift_m:
        for b_el in root.findall(".//body"):
            bn = b_el.get("name") or ""
            dz_b = lift_m.get(bn, 0.0) + robot_root_lift_m.get(bn, 0.0)
            if dz_b > 0.0:
                pos_vals = [float(x) for x in (b_el.get("pos") or "0 0 0").split()]
                if len(pos_vals) == 3:
                    pos_vals[2] += dz_b
                    b_el.set("pos", " ".join(f"{v:.6f}" for v in pos_vals))
    for k_el in root.findall(".//keyframe/key"):
        kname = k_el.get("name") or ""
        is_target_kf = (kname == kf) if kf else (not kname)
        qtxt = k_el.get("qpos")
        if qtxt:
            qvals = [float(x) for x in qtxt.split()]
            if len(qvals) == m.nq and is_target_kf:
                for _bid, (bname, qadr) in free_bodies.items():
                    if bname in lift_m:
                        qvals[qadr + 2] += lift_m[bname]
                for _rroot, (rname, qadr) in free_robot_roots.items():
                    if rname in robot_root_lift_m:
                        qvals[qadr + 2] = float(q_rob_final[qadr + 2])
                if robot_joints_modified:
                    for _jid, (qadr, _, _, _, _) in movable.items():
                        qvals[qadr] = float(q_rob_final[qadr])
                k_el.set("qpos", " ".join(f"{v:.8g}" for v in qvals))
        elif is_target_kf and (robot_joints_modified or robot_root_lift_m or lift_m):
            # Explicitly materialize qpos if the target keyframe omitted it
            qvals = [float(v) for v in q_rob_final]
            for _bid, (bname, qadr) in free_bodies.items():
                if bname in lift_m:
                    qvals[qadr + 2] += lift_m[bname]
            k_el.set("qpos", " ".join(f"{v:.8g}" for v in qvals))
        elif (not is_target_kf) and (robot_root_lift_m or lift_m or free_bodies):
            # Isolate alternate keyframes that omitted qpos before mutating <body pos/quat> defaults
            k_el.set("qpos", " ".join(f"{float(v):.8g}" for v in orig_qpos0))
        if is_target_kf and robot_joints_modified and m.nu > 0:
            ctxt = k_el.get("ctrl")
            if ctxt:
                cvals = [float(x) for x in ctxt.split()]
                if len(cvals) == m.nu:
                    for _jid, (_, _, _, _, act_maps) in movable.items():
                        for a, _sc, _off in act_maps:
                            cvals[a] = float(ctrl_rob_final[a])
                    k_el.set("ctrl", " ".join(f"{v:.8g}" for v in cvals))
            else:
                k_el.set("ctrl", " ".join(f"{float(v):.8g}" for v in ctrl_rob_final))
    tree.write(step_b, encoding="utf-8")

    # 4. Native-gravity settle of pre-healed scene over full settle_seconds with stability & bounded-change checks
    ms = mj.MjModel.from_xml_path(str(step_b))
    ds = mj.MjData(ms)
    ks = mj.mj_name2id(ms, mj.mjtObj.mjOBJ_KEY, kf) if kf else -1
    if ks >= 0:
        mj.mj_resetDataKeyframe(ms, ds, ks)
    mj.mj_forward(ms, ds)
    u_hold = ds.ctrl.copy()
    n_steps = max(1, int(round(float(settle_seconds) / float(ms.opt.timestep))))

    p0_free = {bid: ds.xpos[bid].copy() for bid in free_bodies}
    for _ in range(n_steps):
        if ms.nu > 0:
            ds.ctrl[:] = u_hold
        mj.mj_step(ms, ds)
        if not (np.all(np.isfinite(ds.qpos)) and np.all(np.isfinite(ds.qvel))):
            return {"ok": False, "error": "nan_during_settle"}

    settle_free_disp_m = max(
        (float(np.linalg.norm(ds.xpos[bid] - p0)) for bid, p0 in p0_free.items()),
        default=0.0,
    )

    settled_poses: dict[str, tuple[list[float], list[float], int]] = {}
    for _bid, (bname, qadr) in free_bodies.items():
        p = ds.qpos[qadr:qadr + 3]
        q = ds.qpos[qadr + 3:qadr + 7]
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q = q / qn
        settled_poses[bname] = (p.tolist(), q.tolist(), qadr)

    tree2 = ET.parse(step_b)
    root2 = tree2.getroot()
    for b_el in root2.findall(".//body"):
        bn = b_el.get("name") or ""
        if bn in settled_poses:
            p, q, _ = settled_poses[bn]
            b_el.set("pos", " ".join(f"{v:.6f}" for v in p))
            b_el.set("quat", " ".join(f"{v:.6f}" for v in q))
            for alt in ("euler", "axisangle", "xyaxes", "zaxis"):
                if alt in b_el.attrib:
                    del b_el.attrib[alt]
    for k_el in root2.findall(".//keyframe/key"):
        kname = k_el.get("name") or ""
        is_target_kf = (kname == kf) if kf else (not kname)
        qtxt = k_el.get("qpos")
        if not is_target_kf:
            if (not qtxt) and settled_poses:
                k_el.set("qpos", " ".join(f"{float(v):.8g}" for v in orig_qpos0))
            continue
        if qtxt:
            qvals = [float(x) for x in qtxt.split()]
            if len(qvals) == ms.nq:
                for _bn, (p, q, qadr) in settled_poses.items():
                    qvals[qadr:qadr + 3] = p
                    qvals[qadr + 3:qadr + 7] = q
                k_el.set("qpos", " ".join(f"{v:.8g}" for v in qvals))
        elif settled_poses:
            qvals = [float(v) for v in orig_qpos0]
            for _bn, (p, q, qadr) in settled_poses.items():
                qvals[qadr:qadr + 3] = p
                qvals[qadr + 3:qadr + 7] = q
            k_el.set("qpos", " ".join(f"{v:.8g}" for v in qvals))
    tree2.write(out_xml, encoding="utf-8")

    # Step 5: Verify full-window stability directly on the FINAL baked out_xml over >= 1.0 s
    verify_seconds = max(1.0, float(settle_seconds))
    mv = mj.MjModel.from_xml_path(str(out_xml))
    dv = mj.MjData(mv)
    kv = mj.mj_name2id(mv, mj.mjtObj.mjOBJ_KEY, kf) if kf else -1
    if kv >= 0:
        mj.mj_resetDataKeyframe(mv, dv, kv)
    mj.mj_forward(mv, dv)
    uv_hold = dv.ctrl.copy()
    nv_steps = max(1, int(round(verify_seconds / float(mv.opt.timestep))))
    p0_roots_v = {rr: dv.xpos[rr].copy() for rr in free_robot_roots if rr < mv.nbody}
    R0_roots_v = {rr: dv.xmat[rr].reshape(3, 3).copy() for rr in free_robot_roots if rr < mv.nbody}
    p0_free_v = {bid: dv.xpos[bid].copy() for bid in free_bodies if bid < mv.nbody}
    frame0_pen_m = max((float(-dv.contact[ci].dist) for ci in range(dv.ncon) if dv.contact[ci].dist < 0.0), default=0.0)
    full_max_pen_m = frame0_pen_m
    full_max_drop_m = 0.0
    full_max_xy_m = 0.0
    full_max_tilt_deg = 0.0
    for _ in range(nv_steps):
        if mv.nu > 0:
            dv.ctrl[:] = uv_hold
        mj.mj_step(mv, dv)
        if not (np.all(np.isfinite(dv.qpos)) and np.all(np.isfinite(dv.qvel))):
            return {"ok": False, "error": "nan_during_post_bake_verify"}
        for ci in range(dv.ncon):
            if dv.contact[ci].dist < 0.0 and -float(dv.contact[ci].dist) > full_max_pen_m:
                full_max_pen_m = -float(dv.contact[ci].dist)
        for rr, p0 in p0_roots_v.items():
            cur_p = dv.xpos[rr]
            full_max_drop_m = max(full_max_drop_m, float(p0[2] - cur_p[2]))
            full_max_xy_m = max(full_max_xy_m, float(np.hypot(cur_p[0] - p0[0], cur_p[1] - p0[1])))
            R_cur = dv.xmat[rr].reshape(3, 3)
            cos_t = float(np.clip(np.dot(R0_roots_v[rr][:, 2], R_cur[:, 2]), -1.0, 1.0))
            full_max_tilt_deg = max(full_max_tilt_deg, float(math.degrees(math.acos(cos_t))))

    post_bake_free_disp_m = max(
        (float(np.linalg.norm(dv.xpos[bid] - p0)) for bid, p0 in p0_free_v.items()),
        default=0.0,
    )
    max_free_disp_m = max(settle_free_disp_m, post_bake_free_disp_m)
    rob_dofs_v: list[int] = []
    for jid_r in range(mv.njnt):
        if int(mv.jnt_bodyid[jid_r]) in robot_bodies:
            v0 = int(mv.jnt_dofadr[jid_r])
            nv_j = 6 if int(mv.jnt_type[jid_r]) == int(mj.mjtJoint.mjJNT_FREE) else (3 if int(mv.jnt_type[jid_r]) == int(mj.mjtJoint.mjJNT_BALL) else 1)
            rob_dofs_v.extend(range(v0, v0 + nv_j))
    full_final_qvel = float(np.max(np.abs(dv.qvel[rob_dofs_v]))) if rob_dofs_v else 0.0

    full_stability = {
        "settle_seconds": round(float(verify_seconds), 2),
        "frame0_pen_mm": round(frame0_pen_m * 1000.0, 3),
        "max_pen_mm": round(full_max_pen_m * 1000.0, 3),
        "pelvis_max_drop_mm": round(full_max_drop_m * 1000.0, 3),
        "pelvis_max_tilt_deg": round(full_max_tilt_deg, 3),
        "pelvis_max_xy_drift_mm": round(full_max_xy_m * 1000.0, 3),
        "final_robot_max_qvel": round(full_final_qvel, 4),
        "settle_free_body_disp_mm": round(settle_free_disp_m * 1000.0, 3),
        "post_bake_free_body_disp_mm": round(post_bake_free_disp_m * 1000.0, 3),
        "max_free_body_disp_mm": round(max_free_disp_m * 1000.0, 3),
        "stable_full_window": bool(
            frame0_pen_m <= 0.005
            and full_max_pen_m <= 0.005
            and full_max_drop_m <= 0.035
            and full_max_tilt_deg <= 20.0
            and full_max_xy_m <= 0.120
            and full_final_qvel <= 0.75
            and max_free_disp_m <= 0.150
        ),
    }

    return {
        "ok": True,
        "settled_xml": str(out_xml),
        "cleaned_visual_collisions": cleaned_vis,
        "robot_root_lift_m": robot_root_lift_m,
        "robot_keyframe_depen": robot_depen_info,
        "lifted_free_bodies_m": {k: round(v, 5) for k, v in lift_m.items()},
        "baked_free_bodies": sorted(settled_poses.keys()),
        "full_window_stability": full_stability,
    }


def run_prefreeze_settle_recovery_subprocess(
    src_xml: Path,
    assets_dir: Path,
    work_dir: Path,
    keyframe: str,
    python_bin: Path,
    settle_seconds: float = 2.0,
) -> dict[str, Any]:
    """Generic zero-hardcoding pre-freeze settle recovery when static idle penetration > 5.0 mm.

    Preserves all geom collision masks, masses, and gravity untouched:
    1. Resolves initial articulated-robot keyframe penetrations (robot-self, non-foot robot-static,
       and floating-base foot-sink > 2 mm) via analytical MuJoCo contact-Jacobian DLS restricted
       strictly to kinematic path joints, mapping `<keyframe>` `qpos` & `ctrl` using exact
       actuator gear/gain/bias with >= 1.0 s absolute dynamic stability rollback checks.
    2. Gently lifts non-robot free bodies penetrating strictly-upward static supports (normal_z > 0.30)
       by > 0.5 mm (<= 0.03 m), runs native `[0,0,-9.81]` gravity settling over the full window with
       bounded motion & balance verification, and bakes settled free-body poses into
       `work_dir/settled_scene.xml` (active keyframe only).
    """
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if assets_dir.is_dir():
        shutil.copytree(assets_dir, work_dir / "assets", symlinks=False)
    for sib in src_xml.parent.iterdir():
        if sib.is_file() and sib.suffix.lower() in (".png", ".jpg", ".jpeg", ".stl", ".obj", ".msh", ".webp"):
            dst_s = work_dir / sib.name
            if not dst_s.exists():
                shutil.copy2(sib, dst_s)
    men_src = src_xml.parent / "menagerie"
    if men_src.is_dir():
        shutil.copytree(men_src, work_dir / "menagerie", symlinks=False)

    staged_in = work_dir / "input_scene.xml"
    shutil.copy2(src_xml, staged_in)
    step_a = work_dir / "step_a_clean.xml"
    step_b = work_dir / "step_b_lifted.xml"
    out_xml = work_dir / "settled_scene.xml"

    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "scene_dir, in_s, a_s, b_s, out_s, kf, set_s = sys.argv[1:8]\n"
        "sys.path.insert(0, scene_dir)\n"
        "import from_scratch_builder as fsb\n"
        "res = fsb._recover_prefreeze_scene_in_process("
        "Path(in_s), Path(a_s), Path(b_s), Path(out_s), kf, float(set_s))\n"
        "print(json.dumps(res))\n"
    )
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
    try:
        proc = subprocess.run(
            [str(python_bin), "-IBc", code, str(HERE), str(staged_in), str(step_a), str(step_b), str(out_xml), keyframe, str(settle_seconds)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout)[-800:]}
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_idle_gravity_check_subprocess(
    scene_xml: Path,
    keyframe: str,
    seconds: float,
    python_bin: Path,
) -> dict[str, Any]:
    """Independent 2.0s gravity settle check on the final frozen scene.xml."""
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from visual_refiner import idle_gravity_check\n"
        "res = idle_gravity_check(Path(sys.argv[1]), keyframe=sys.argv[2], seconds=float(sys.argv[3]))\n"
        "print(json.dumps(res))\n"
    )
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [str(python_bin), "-c", code, str(scene_xml), keyframe, str(seconds)],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"idle_gravity_check failed: {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _parse_mj_memory_bytes(raw: str | None) -> int:
    """Strictly parse MJCF integer <size memory="..."/> string (K/M/G/T suffix or raw bytes)."""
    if not raw:
        return 0
    m_obj = re.fullmatch(r"\s*(\d+)\s*([KMGT]?)\s*", str(raw).upper())
    if not m_obj:
        return 0
    val = int(m_obj.group(1))
    if val <= 0:
        return 0
    mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[m_obj.group(2)]
    return val * mult


def ensure_min_mj_memory_xml(xml_path: Path, min_bytes: int = 64 * 1024 * 1024) -> bool:
    """Ensure MJCF <size memory="..."/> >= min_bytes (default 64M), migrating legacy nstack/njmax/nconmax."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_el = root.find("size")
    cur_bytes = _parse_mj_memory_bytes(size_el.get("memory") if size_el is not None else None)
    has_legacy = size_el is not None and any(k in size_el.attrib for k in ("nstack", "njmax", "nconmax"))
    if cur_bytes >= min_bytes and not has_legacy:
        return False
    mb = max(1, (int(min_bytes) + (1024 * 1024 - 1)) // (1024 * 1024))
    if size_el is None:
        size_el = ET.Element("size", {"memory": f"{mb}M"})
        root.insert(0, size_el)
    else:
        for legacy_k in ("nstack", "njmax", "nconmax"):
            size_el.attrib.pop(legacy_k, None)
        if cur_bytes < min_bytes:
            size_el.set("memory", f"{mb}M")
    tree.write(xml_path, encoding="utf-8")
    return True


def freeze_bundle(src_xml: Path, assets_src: Path, frozen_dir: Path) -> dict[str, Any]:
    """Create a clean, self-contained, symlink-free frozen bundle with SHA256SUMS."""
    if frozen_dir.exists():
        shutil.rmtree(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = frozen_dir / "scene.xml"
    shutil.copy2(src_xml, dst_xml)
    ensure_min_mj_memory_xml(dst_xml, min_bytes=64 * 1024 * 1024)

    dst_assets = frozen_dir / "assets"
    if assets_src.is_dir():
        shutil.copytree(assets_src, dst_assets, symlinks=False)
    else:
        dst_assets.mkdir(exist_ok=True)

    lines: list[str] = []
    for p in sorted(frozen_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(frozen_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    sums_path = frozen_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "frozen_dir": str(frozen_dir),
        "scene_xml": str(dst_xml),
        "scene_sha256": sha256_file(dst_xml),
        "sha256sums": str(sums_path),
        "manifest_sha256": sha256_file(sums_path),
        "file_count": len(lines),
    }


def _maybe_recover_and_promote_frozen_bundle(
    *,
    out_dir: Path,
    video: Path,
    kf: str,
    python_bin: Path,
    frozen_info: dict[str, Any],
    frozen_idle: dict[str, Any],
    gate_info: dict[str, Any],
    strict_frame0_gate: bool,
    settle_seconds: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool, dict[str, Any]]:
    """Run pre-freeze recovery, re-verify idle + full-window stability + frame-0 gate, and promote if clean."""
    prefreeze_applied = False
    prefreeze_rec: dict[str, Any] = {"attempted": False}
    pen_before = frozen_idle.get("max_penetration_mm")
    if (not frozen_idle.get("ok", False)) and isinstance(pen_before, (int, float)) and pen_before > 5.0:
        pfs_work = out_dir / "prefreeze_settle_work"
        pfs_res = run_prefreeze_settle_recovery_subprocess(
            Path(frozen_info["scene_xml"]),
            Path(frozen_info["scene_xml"]).parent / "assets",
            pfs_work,
            kf,
            python_bin,
            settle_seconds=settle_seconds,
        )
        prefreeze_rec = {"attempted": True, "before_pen_mm": pen_before, "recovery": pfs_res}
        if pfs_res.get("ok") and pfs_res.get("settled_xml") and Path(pfs_res["settled_xml"]).is_file():
            settled_frozen = freeze_bundle(
                Path(pfs_res["settled_xml"]),
                pfs_work / "assets",
                out_dir / "frozen_settled",
            )
            settled_idle = run_idle_gravity_check_subprocess(
                Path(settled_frozen["scene_xml"]), kf, settle_seconds, python_bin
            )
            prefreeze_rec["after_pen_mm"] = settled_idle.get("max_penetration_mm")
            prefreeze_rec["settled_idle_check"] = settled_idle
            full_stab = pfs_res.get("full_window_stability") or {}
            stable_ok = bool(full_stab.get("stable_full_window", False))
            # Render recovered frame-0 PNG and re-verify frame-0 temporal gate via canonical 4-arg interfaces
            settled_gate_ok = True
            if settled_idle.get("ok", False) and stable_ok:
                try:
                    settled_frame0_png = pfs_work / "settled_sim_frame0.png"
                    render_sim_frame0_subprocess(
                        Path(settled_frozen["scene_xml"]), settled_frame0_png, kf, python_bin
                    )
                    settled_gate = run_frame0_gate(
                        video, settled_frame0_png, pfs_work / "settled_frame0_gate.json", python_bin
                    )
                    prefreeze_rec["settled_frame0_gate"] = settled_gate
                    if strict_frame0_gate and not settled_gate.get("passed", False):
                        settled_gate_ok = False
                except Exception as exc:
                    prefreeze_rec["settled_frame0_gate_error"] = f"{type(exc).__name__}: {exc}"
                    if strict_frame0_gate:
                        settled_gate_ok = False
            if settled_idle.get("ok", False) and stable_ok and settled_gate_ok:
                # Promote settled bundle into canonical out_dir/frozen (preserve presettled backup)
                backup_dir = out_dir / "frozen_presettled"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                (out_dir / "frozen").rename(backup_dir)
                (out_dir / "frozen_settled").rename(out_dir / "frozen")
                frozen_info = {
                    **settled_frozen,
                    "frozen_dir": str(out_dir / "frozen"),
                    "scene_xml": str(out_dir / "frozen" / "scene.xml"),
                    "sha256sums": str(out_dir / "frozen" / "SHA256SUMS"),
                }
                frozen_idle = settled_idle
                if isinstance(prefreeze_rec.get("settled_frame0_gate"), dict):
                    gate_info = prefreeze_rec["settled_frame0_gate"]
                prefreeze_applied = True
                prefreeze_rec["accepted"] = True
            else:
                prefreeze_rec["accepted"] = False
                prefreeze_rec["reject_reason"] = (
                    f"idle_ok={settled_idle.get('ok')},stable_full_window={stable_ok},frame0_gate_ok={settled_gate_ok}"
                )
    return frozen_info, frozen_idle, gate_info, prefreeze_applied, prefreeze_rec


def _strict_idle_passed(frozen_idle: dict[str, Any], max_pen_mm: float = 5.0) -> bool:
    """Enforce strict idle gravity penetration gate (<= 5.0 mm; never relaxed)."""
    if not isinstance(frozen_idle, dict) or not bool(frozen_idle.get("ok", False)):
        return False
    pen = frozen_idle.get("max_penetration_mm")
    if pen is None:
        return False
    if not isinstance(pen, (int, float)) or isinstance(pen, bool) or not math.isfinite(float(pen)):
        return False
    return float(pen) <= float(max_pen_mm)


def _read_hardware_topk_candidates(
    job_dir: Path | None,
    job_tag: str | None,
    top_k: int = 3,
) -> tuple[str | None, list[str]]:
    """Read hardware.json route and sanitized ranked Top-K candidate routes (padded to top_k)."""
    k_eff = max(1, min(int(top_k), len(_rh.SUPPORTED_ROUTES)))
    hw_route: str | None = None
    cands: list[str] = []
    if job_dir is not None and job_tag:
        hw_path = Path(job_dir) / "runs" / str(job_tag) / "hardware.json"
        hw_obj: dict[str, Any] = {}
        try:
            if hw_path.is_file():
                loaded = json.loads(hw_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    hw_obj = loaded
        except Exception:
            hw_obj = {}
        if hw_obj:
            raw_route = hw_obj.get("route")
            if isinstance(raw_route, str) and raw_route.strip():
                r_norm = _rh.normalize_robot_hint(raw_route)
                hw_route = r_norm["route"] if r_norm["matched"] else "unknown"
            raw_topk = hw_obj.get("top_k_candidates")
            if isinstance(raw_topk, list):
                for item in raw_topk:
                    norm = _rh.normalize_robot_hint(item)
                    if norm["matched"] and norm["route"] not in cands:
                        cands.append(norm["route"])
    if hw_route and hw_route != "unknown" and hw_route not in cands:
        cands.insert(0, hw_route)
    for fallback_r in _rh.DEFAULT_TOPK_ROUTES:
        if len(cands) >= k_eff:
            break
        if fallback_r not in cands:
            cands.append(fallback_r)
    return hw_route, cands[:k_eff]


def _write_stage1_reports(out_dir: Path, report: dict[str, Any]) -> None:
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (out_dir / "build_report.json").write_text(payload, encoding="utf-8")
    (out_dir / "stage1_report.json").write_text(payload, encoding="utf-8")


def _summarize_attempt(
    attempt_index: int,
    mode: str,
    candidate: str | None,
    rep: dict[str, Any],
    attempt_dir: Path,
) -> dict[str, Any]:
    gen = rep.get("generation") or {}
    fg = rep.get("robot_family_gate") or {}
    fi = rep.get("frozen_idle_check") or {}
    f0 = rep.get("frame0_gate") or {}
    return {
        "attempt_index": int(attempt_index),
        "mode": mode,
        "candidate": candidate,
        "attempt_dir": str(attempt_dir),
        "job_tag": gen.get("job_tag"),
        "launcher_rc": gen.get("rc"),
        "hardware_route": fg.get("hardware_route"),
        "probe_family": fg.get("probe_family"),
        "robot_family_match": fg.get("robot_family_match"),
        "frame0_passed": f0.get("passed"),
        "max_penetration_mm": fi.get("max_penetration_mm"),
        "frozen_idle_ok": _strict_idle_passed(fi),
        "overall_passed": bool(rep.get("overall_passed", False)),
        "failure_reason": rep.get("failure_reason"),
    }


def _relocate_internal_symlinks(
    root_dir: Path,
    old_bases: tuple[Path, ...],
    new_base: Path,
    *,
    skip_top_names: set[str] | None = None,
) -> None:
    """Repoint every file/directory symlink inside root_dir whose target points inside old_bases."""
    root_abs = Path(os.path.abspath(str(root_dir)))
    new_abs = Path(os.path.abspath(str(new_base)))
    norm_old: list[Path] = []
    for ob in old_bases:
        cand = Path(os.path.abspath(str(ob)))
        if cand not in norm_old:
            norm_old.append(cand)
        res = ob.resolve(strict=False)
        if res not in norm_old:
            norm_old.append(res)

    def _repoint_if_internal(link_path: Path) -> None:
        if not os.path.islink(link_path):
            return
        raw_target = os.readlink(link_path)
        if not os.path.isabs(raw_target):
            # Relative internal symlinks move intact with their subtree; only repoint if they point back into old_bases outside new_abs.
            resolved_rel = Path(os.path.normpath(str(link_path.parent / raw_target)))
            # If the relative target already resolves inside new_abs (and not inside an old_base subdir of new_abs), keep untouched.
            in_old_subdir = any(
                ob != new_abs and ob.is_relative_to(new_abs) and (resolved_rel == ob or resolved_rel.is_relative_to(ob))
                for ob in norm_old
            )
            if (resolved_rel == new_abs or resolved_rel.is_relative_to(new_abs)) and not in_old_subdir:
                return
            abs_target = resolved_rel
        else:
            abs_target = Path(os.path.normpath(raw_target))
        for ob in norm_old:
            if abs_target == ob or abs_target.is_relative_to(ob):
                # When archiving out_dir -> out_dir/topk_attempts/attempt_00_initial, skip targets already inside new_abs.
                if new_abs != ob and new_abs.is_relative_to(ob) and (abs_target == new_abs or abs_target.is_relative_to(new_abs)):
                    return
                rel = abs_target.relative_to(ob)
                new_target = new_abs / rel
                os.unlink(link_path)
                os.symlink(str(new_target), link_path)
                return

    for cur_root, dirnames, filenames in os.walk(root_abs, topdown=True, followlinks=False):
        cur_p = Path(cur_root)
        if cur_p == root_abs and skip_top_names:
            dirnames[:] = [d for d in dirnames if d not in skip_top_names]
            filenames = [f for f in filenames if f not in skip_top_names]
        for dname in list(dirnames):
            dp = cur_p / dname
            if os.path.islink(dp):
                _repoint_if_internal(dp)
                dirnames.remove(dname)
        for fname in filenames:
            fp = cur_p / fname
            if os.path.islink(fp):
                _repoint_if_internal(fp)


def _rewrite_paths_prefix(obj: Any, old_bases: tuple[Path, ...], new_base: Path) -> Any:
    """Recursively rewrite string paths under old_bases to new_base."""
    pairs: list[tuple[str, str]] = []
    new_s = str(new_base)
    for ob in old_bases:
        for cand in (str(ob), str(ob.resolve(strict=False))):
            if cand and cand != new_s and all(p[0] != cand for p in pairs):
                pairs.append((cand, new_s))
    # Longest prefix first so more specific paths match before shorter prefixes
    pairs.sort(key=lambda item: -len(item[0]))

    def _walk(val: Any) -> Any:
        if isinstance(val, str):
            for old_s, dst_s in pairs:
                if val == old_s:
                    return dst_s
                if val.startswith(old_s + os.sep):
                    return dst_s + val[len(old_s):]
            return val
        if isinstance(val, dict):
            return {k: _walk(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(v) for v in val]
        if isinstance(val, tuple):
            return tuple(_walk(v) for v in val)
        return val

    return _walk(obj)


def _rewrite_json_files_prefix(
    root_dir: Path,
    old_bases: tuple[Path, ...],
    new_base: Path,
    *,
    skip_top_names: set[str] | None = None,
) -> None:
    """Rewrite relocated path references inside non-frozen JSON files under root_dir."""
    root_abs = Path(os.path.abspath(str(root_dir)))
    skip_set = set(skip_top_names or ()) | {"frozen"}
    for cur_root, dirnames, filenames in os.walk(root_abs, topdown=True, followlinks=False):
        cur_p = Path(cur_root)
        if cur_p == root_abs:
            dirnames[:] = [d for d in dirnames if d not in skip_set]
        for fname in filenames:
            if not fname.endswith(".json"):
                continue
            fp = cur_p / fname
            if os.path.islink(fp):
                continue
            try:
                parsed = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            updated = _rewrite_paths_prefix(parsed, old_bases, new_base)
            if updated != parsed:
                fp.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _resolve_mjcf_joint_types(root: ET.Element) -> dict[str, str]:
    """Resolve effective joint types for all worldbody <joint> elements honoring MJCF <default> & childclass."""
    class_joint_type: dict[str, str] = {}
    root_default_type = "hinge"

    def _walk_default(elem: ET.Element, inherited_type: str) -> None:
        nonlocal root_default_type
        cur_type = inherited_type
        for child in elem:
            if child.tag == "joint":
                jt = (child.get("type") or "").strip().lower()
                if jt:
                    cur_type = jt
        cls_name = (elem.get("class") or "").strip()
        if cls_name:
            class_joint_type[cls_name] = cur_type
        else:
            root_default_type = cur_type
        for child in elem:
            if child.tag == "default":
                _walk_default(child, cur_type)

    for top_def in root.findall("default"):
        _walk_default(top_def, root_default_type)

    j_info: dict[str, str] = {}

    def _walk_body(elem: ET.Element, inherited_childclass: str) -> None:
        active_cls = (elem.get("childclass") or "").strip() or inherited_childclass
        for child in elem:
            if child.tag == "joint":
                jn = (child.get("name") or "").strip().lower()
                if jn:
                    explicit_t = (child.get("type") or "").strip().lower()
                    if explicit_t:
                        j_info[jn] = explicit_t
                    else:
                        j_cls = (child.get("class") or "").strip() or active_cls
                        j_info[jn] = class_joint_type.get(j_cls, root_default_type)
            elif child.tag in ("body", "frame"):
                _walk_body(child, active_cls)

    for wb in root.findall("worldbody"):
        _walk_body(wb, "")
    return j_info


def _count_piper_arm_chains(root: ET.Element) -> int:
    """Count distinct articulated AgileX Piper arm chains in an MJCF tree, ignoring unrelated object hinges."""
    j_info = _resolve_mjcf_joint_types(root)
    bnames: set[str] = set()
    for b in root.findall(".//body"):
        bn = (b.get("name") or "").strip().lower()
        if bn:
            bnames.add(bn)

    # Group Piper-style numbered joints by their prefix (e.g. '', 'arm_', 'l_', 'r_')
    hinges_by_prefix: dict[str, set[int]] = {}
    slides_by_prefix: dict[str, set[int]] = {}
    for jn, jtype in j_info.items():
        m_j = re.fullmatch(r"(.*?)joint([1-8])", jn)
        if not m_j:
            continue
        pref, idx = m_j.group(1), int(m_j.group(2))
        if pref and not pref.endswith(("_", "/")):
            continue
        if idx <= 6 and jtype == "hinge":
            hinges_by_prefix.setdefault(pref, set()).add(idx)
        elif idx in (7, 8) and jtype == "slide":
            slides_by_prefix.setdefault(pref, set()).add(idx)

    # A Piper arm chain has 6 hinge arm joints (joint1..joint6) without Panda's 7th hinge or finger_joint1/2
    piper_prefixes: set[str] = set()
    for pref, h_set in hinges_by_prefix.items():
        has_panda_7 = (
            f"{pref}joint7" in j_info and j_info[f"{pref}joint7"] == "hinge"
        ) or (
            f"{pref}finger_joint1" in j_info and f"{pref}finger_joint2" in j_info
        )
        if has_panda_7:
            continue
        has_piper_grip = bool(slides_by_prefix.get(pref))
        has_piper_links = (f"{pref}link6" in bnames) or any(
            bn.startswith(f"{pref}piper") or (pref == "" and "piper" in bn) for bn in bnames
        )
        if len(h_set) >= 5 and (has_piper_grip or has_piper_links):
            piper_prefixes.add(pref)

    return len(piper_prefixes)


def _infer_installed_route(
    probe_family: str | None,
    scene_xml: Path | None,
) -> tuple[str | None, str]:
    """Infer actual installed route & embodiment purely from packaged/XML artifact evidence.

    Never fabricates an installed route from a requested hint default when no artifact evidence exists,
    and counts distinct Piper arm chains rather than scene-wide hinge joints.
    """
    pf_str = str(probe_family or "").strip()
    pf_low = pf_str.lower()
    pf_norm = _rh.normalize_robot_hint(pf_str)

    def _parse_xml_root() -> ET.Element | None:
        if scene_xml is None:
            return None
        try:
            if not scene_xml.is_file():
                return None
            return ET.parse(scene_xml).getroot()
        except Exception:
            return None

    if pf_norm["canonical"] == "agilex_piper":
        if "dual" in pf_low or "bimanual" in pf_low:
            return "piper_dual", "agilex_piper_dual"
        if "single" in pf_low:
            return "piper_single", "agilex_piper_single"
        root = _parse_xml_root()
        if root is None:
            return None, "unknown"
        chains = _count_piper_arm_chains(root)
        if chains >= 2:
            return "piper_dual", "agilex_piper_dual"
        if chains == 1:
            return "piper_single", "agilex_piper_single"
        return None, "unknown"
    if pf_norm["matched"]:
        return pf_norm["route"], pf_norm["embodiment"]

    # Fallback strictly to concrete XML kinematic signatures (when probe_family is unavailable, e.g. reuse preflight)
    root = _parse_xml_root()
    if root is None:
        return None, "unknown"
    bnames = {(b.get("name") or "").strip().lower() for b in root.findall(".//body")}
    jnames = {(j.get("name") or "").strip().lower() for j in root.findall(".//joint")}
    if not bnames and not jnames:
        return None, "unknown"
    if "pelvis" in bnames and any("ankle_roll_link" in n for n in bnames):
        return "unitree_g1", "unitree_g1"
    if any(re.search(r"(?:^|_)left/", n) for n in jnames) and any(re.search(r"(?:^|_)right/", n) for n in jnames):
        return "aloha", "aloha"
    if any("panda" in n for n in bnames) or (
        any(n.endswith("finger_joint1") for n in jnames) and any(n.endswith("finger_joint2") for n in jnames)
    ):
        return "franka", "franka_panda"
    if any("so101" in n for n in bnames) or (
        any(n.endswith("shoulder_pan") for n in jnames) and any(n.endswith("elbow_flex") for n in jnames)
    ):
        return "so_arm101", "so_arm101"
    piper_chains = _count_piper_arm_chains(root)
    if piper_chains >= 2:
        return "piper_dual", "agilex_piper_dual"
    if piper_chains == 1:
        return "piper_single", "agilex_piper_single"
    return None, "unknown"


def _validate_existing_job_reuse(
    launcher_dir: Path,
    existing_job_tag: str,
    video_sha: str,
    hint_spec: dict[str, Any],
    strict_blind: bool,
) -> dict[str, Any]:
    """Validate existing_job_tag against video identity, strict_blind, and requested hint, preserving true provenance."""
    if strict_blind:
        raise ValueError("existing_job_tag is prohibited in strict_blind mode")
    job_dir = launcher_dir / "jobs" / existing_job_tag
    status_path = job_dir / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"existing_job_tag status.json not found: {status_path}")
    status_obj = json.loads(status_path.read_text(encoding="utf-8"))
    if not isinstance(status_obj, dict):
        raise ValueError(f"existing_job_tag status.json is not a JSON object: {status_path}")
    job_sha = status_obj.get("sha256")
    if not isinstance(job_sha, str) or job_sha != video_sha:
        raise ValueError(
            f"existing_job_tag {existing_job_tag} video sha256 mismatch: "
            f"job={job_sha!r} vs input={video_sha!r}"
        )

    hw_path = job_dir / "runs" / existing_job_tag / "hardware.json"
    hw_obj: dict[str, Any] = {}
    try:
        if hw_path.is_file():
            loaded_hw = json.loads(hw_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hw, dict):
                hw_obj = loaded_hw
    except Exception:
        hw_obj = {}
    orig_source = str(hw_obj.get("robot_id_source") or status_obj.get("robot_id_source") or "vision")
    orig_route_raw = hw_obj.get("route") or status_obj.get("robot_hint_route")
    orig_norm = _rh.normalize_robot_hint(orig_route_raw)
    orig_route = orig_norm["route"] if orig_norm["matched"] else "unknown"
    orig_canonical = orig_norm["canonical"] if orig_norm["matched"] else "unknown"
    orig_arm_mode = str(hw_obj.get("robot_hint_arm_mode") or status_obj.get("robot_hint_arm_mode") or "exact")

    # Resolve actual installed route for generic piper_any reused jobs BEFORE creating output directories
    orig_effective_route = orig_route
    if orig_canonical == "agilex_piper" and orig_arm_mode == "piper_any":
        model_xml = job_dir / "runs" / existing_job_tag / "model.xml"
        inferred_r, _ = _infer_installed_route(None, model_xml)
        orig_effective_route = inferred_r if inferred_r in ("piper_single", "piper_dual") else "unknown"

    if hint_spec["matched"]:
        if hint_spec["arm_mode"] == "piper_any" and hint_spec["canonical"] == "agilex_piper":
            compatible = orig_canonical == "agilex_piper"
        else:
            compatible = orig_effective_route == hint_spec["route"]
        if not compatible:
            raise ValueError(
                f"existing_job_tag {existing_job_tag} (route={orig_route}, effective_route={orig_effective_route}, "
                f"arm_mode={orig_arm_mode}, canonical={orig_canonical}) "
                f"is incompatible with requested robot hint (route={hint_spec['route']}, "
                f"arm_mode={hint_spec['arm_mode']}, canonical={hint_spec['canonical']})"
            )

    # Preserve original status.json hint fields separately from hardware.json visual routing
    st_hint_canonical = status_obj.get("robot_hint_canonical")
    st_hint_route = status_obj.get("robot_hint_route")
    st_hint_arm_mode = status_obj.get("robot_hint_arm_mode")
    if st_hint_canonical is None and orig_source == "metadata_hint":
        st_hint_canonical = orig_canonical
    if st_hint_route is None and orig_source == "metadata_hint":
        st_hint_route = orig_route
    if st_hint_arm_mode is None:
        st_hint_arm_mode = orig_arm_mode

    return {
        "job_dir": job_dir,
        "status_obj": status_obj,
        "hw_obj": hw_obj,
        "orig_source": orig_source,
        "orig_route": orig_route,
        "orig_effective_route": orig_effective_route,
        "orig_canonical": orig_canonical,
        "orig_arm_mode": orig_arm_mode,
        "orig_hint_raw": status_obj.get("robot_hint_raw"),
        "orig_status_hint_canonical": st_hint_canonical if st_hint_canonical is not None else "unknown",
        "orig_status_hint_route": st_hint_route if st_hint_route is not None else "unknown",
        "orig_status_hint_arm_mode": st_hint_arm_mode,
        "orig_from_metadata_json": bool(status_obj.get("robot_hint_from_metadata_json", False)),
        "orig_metadata_key": status_obj.get("robot_hint_metadata_key"),
        "orig_hint_unrecognized": bool(status_obj.get("robot_hint_unrecognized", False)),
    }


def _promote_winning_attempt(
    out_dir: Path,
    winner_dir: Path,
    winner_report: dict[str, Any],
) -> dict[str, Any]:
    """Archive Attempt 0's top-level artifacts (relocating internal symlinks/JSONs) and promote winner into out_dir."""
    archive_root = out_dir / "topk_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive_0 = archive_root / "attempt_00_initial"
    if archive_0.exists():
        shutil.rmtree(archive_0)
    archive_0.mkdir(parents=True, exist_ok=True)

    out_bases = (out_dir, out_dir.resolve())
    win_bases = (winner_dir, winner_dir.resolve())

    for entry in list(out_dir.iterdir()):
        if entry.name == "topk_attempts":
            continue
        shutil.move(str(entry), str(archive_0 / entry.name))
    _relocate_internal_symlinks(archive_0, out_bases, archive_0.resolve())
    _rewrite_json_files_prefix(archive_0, out_bases, archive_0)

    for entry in list(winner_dir.iterdir()):
        dst = out_dir / entry.name
        if dst.exists() or os.path.islink(dst):
            if dst.is_dir() and not os.path.islink(dst):
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(entry), str(dst))
    try:
        if winner_dir.is_dir() and not any(winner_dir.iterdir()):
            winner_dir.rmdir()
    except OSError:
        pass
    _relocate_internal_symlinks(out_dir, win_bases, out_dir.resolve(), skip_top_names={"topk_attempts"})
    _rewrite_json_files_prefix(out_dir, win_bases, out_dir, skip_top_names={"topk_attempts"})

    promoted = _rewrite_paths_prefix(winner_report, win_bases, out_dir)
    promoted["out_dir"] = str(out_dir)
    return promoted


def _run_single_stage1_attempt(
    video: Path,
    video_sha: str,
    attempt_dir: Path,
    *,
    launcher_dir: Path,
    portable_dir: Path,
    review60_dir: Path | None,
    token_file: Path,
    python_bin: Path,
    keyframe: str = "auto",
    existing_job_tag: str | None = None,
    timeout_s: int = 7200,
    strict_frame0_gate: bool = True,
    strict_robot_family_gate: bool = True,
    robot_hint_route: str | None = None,
    robot_hint_source: str | None = None,
    robot_hint_arm_mode: str | None = None,
    top_k: int = 3,
    catch_attempt_errors: bool = False,
) -> dict[str, Any]:
    t_att0 = time.monotonic()
    attempt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = attempt_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "input_video": str(video),
        "input_sha256": video_sha,
        "out_dir": str(attempt_dir),
        "strict_frame0_gate": strict_frame0_gate,
        "strict_robot_family_gate": strict_robot_family_gate,
    }

    # 1. From-scratch isolated generation via launcher32/private.py run
    try:
        if existing_job_tag:
            job_dir = launcher_dir / "jobs" / existing_job_tag
            status_obj = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
            gen_info = {
                "job_tag": existing_job_tag,
                "job_dir": str(job_dir),
                "rc": int(status_obj.get("rc", -1)),
                "generation_seconds": round(
                    float(status_obj.get("end", 0.0)) - float(status_obj.get("start", 0.0)), 2
                ),
                "status": status_obj,
                "reused_existing_job": True,
            }
        else:
            launcher_kwargs: dict[str, Any] = {}
            if robot_hint_route:
                launcher_kwargs["robot_hint"] = robot_hint_route
                launcher_kwargs["robot_hint_source"] = robot_hint_source
                launcher_kwargs["robot_hint_arm_mode"] = robot_hint_arm_mode
            if int(top_k) != 3:
                launcher_kwargs["top_k"] = int(top_k)
            gen_info = run_launcher32(
                video=video,
                video_sha=video_sha,
                launcher_dir=launcher_dir,
                token_file=token_file,
                python_bin=python_bin,
                log_path=logs_dir / "launcher32.log",
                timeout_s=timeout_s,
                **launcher_kwargs,
            )
            gen_info["reused_existing_job"] = False
    except FileNotFoundError:
        if not existing_job_tag and not token_file.is_file():
            raise
        if not catch_attempt_errors:
            raise
        report["generation"] = {"rc": -1, "error": "FileNotFoundError"}
        report["overall_passed"] = False
        report["failure_reason"] = "launcher32_error:FileNotFoundError"
        report["total_seconds"] = round(time.monotonic() - t_att0, 2)
        return report
    except (RuntimeError, OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        if not catch_attempt_errors:
            raise
        report["generation"] = {"rc": -1, "error": f"{type(exc).__name__}: {exc}"}
        report["overall_passed"] = False
        report["failure_reason"] = f"launcher32_error:{type(exc).__name__}:{exc}"
        report["total_seconds"] = round(time.monotonic() - t_att0, 2)
        return report

    report["generation"] = gen_info

    if gen_info["rc"] != 0:
        report["overall_passed"] = False
        report["failure_reason"] = f"launcher32_rc_{gen_info['rc']}"
        report["total_seconds"] = round(time.monotonic() - t_att0, 2)
        return report

    try:
        # 2. Standalone packaging via portable32/collect.py (+ review60 sibling-include fallback)
        collect_name = f"v2fs_{gen_info['job_tag']}_{secrets.token_hex(3)}"
        pkg_info = run_portable_collect(
            job_dir=Path(gen_info["job_dir"]),
            portable_dir=portable_dir,
            review60_dir=review60_dir,
            python_bin=python_bin,
            collect_name=collect_name,
            log_dir=logs_dir,
        )
        report["packaging"] = pkg_info

        # 2b. Robot family consistency gate (hardware.json vote + humanoid torso cues vs packaged probe_family)
        family_gate = check_robot_family_consistency(
            job_dir=Path(gen_info["job_dir"]),
            job_tag=str(gen_info["job_tag"]),
            probe_family=pkg_info.get("probe_family"),
            scene_xml=Path(pkg_info["package_dir"]) / "relocated.xml",
        )
        report["robot_family_gate"] = family_gate
        report["robot_family_match"] = family_gate["robot_family_match"]
        report["robot_family_mismatch"] = family_gate["robot_family_mismatch"]
        report["suspected_humanoid_misclass"] = family_gate["suspected_humanoid_misclass"]

        # Stage unpacked scene.xml + assets into attempt_dir/staged
        staged_dir = attempt_dir / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        pkg_dir = Path(pkg_info["package_dir"])
        staged_xml = staged_dir / "scene.xml"
        shutil.copy2(pkg_dir / "relocated.xml", staged_xml)
        shutil.copytree(pkg_dir / "assets", staged_dir / "assets", symlinks=False)

        robot_family, detected_kf = detect_robot_family_and_keyframe(staged_xml)
        kf = detected_kf if keyframe == "auto" else keyframe
        report["robot_family"] = robot_family
        report["keyframe"] = kf

        # 3. Frame-0 temporal drift hard gate (video_motion_tracker.py --sim-frame0)
        sim_frame0_png = attempt_dir / "sim_frame0.png"
        render_sim_frame0_subprocess(staged_xml, sim_frame0_png, kf, python_bin)
        gate_info = run_frame0_gate(video, sim_frame0_png, attempt_dir / "frame0_gate.json", python_bin)
        report["frame0_gate"] = gate_info

        # 4. Pre-freeze PBR lighting fit + condim=6 rolling-friction refiner + 2.0s settle check
        refine_dir = attempt_dir / "refine_work"
        refine_info = run_visual_refiner(staged_xml, video, refine_dir, kf, python_bin)
        report["visual_refiner"] = refine_info

        chosen_xml = Path(refine_info["candidate_xml"]) if refine_info.get("accepted") else staged_xml
        report["selected_xml_source"] = "visual_refiner_candidate" if refine_info.get("accepted") else "staged_base"

        # 5. Freeze bundle (scene.xml + assets + SHA256SUMS) and run independent 2.0s settle check on frozen XML
        frozen_info = freeze_bundle(chosen_xml, staged_dir / "assets", attempt_dir / "frozen")
        frozen_idle = run_idle_gravity_check_subprocess(
            Path(frozen_info["scene_xml"]), kf, 2.0, python_bin
        )
        frozen_info, frozen_idle, gate_info, prefreeze_applied, prefreeze_rec = _maybe_recover_and_promote_frozen_bundle(
            out_dir=attempt_dir,
            video=video,
            kf=kf,
            python_bin=python_bin,
            frozen_info=frozen_info,
            frozen_idle=frozen_idle,
            gate_info=gate_info,
            strict_frame0_gate=strict_frame0_gate,
            settle_seconds=2.0,
        )
    except (RuntimeError, OSError, json.JSONDecodeError, ET.ParseError, ValueError, KeyError) as exc:
        if not catch_attempt_errors:
            raise
        report["overall_passed"] = False
        report["failure_reason"] = f"stage1_attempt_error:{type(exc).__name__}:{exc}"
        report["total_seconds"] = round(time.monotonic() - t_att0, 2)
        return report

    report["frame0_gate"] = gate_info
    report["prefreeze_settle_applied"] = prefreeze_applied
    report["prefreeze_settle"] = prefreeze_rec
    report["frozen"] = frozen_info
    report["frozen_idle_check"] = frozen_idle

    installed_route, installed_emb = _infer_installed_route(
        family_gate.get("probe_family"),
        staged_xml,
    )
    report["installed_route"] = installed_route
    report["installed_embodiment"] = installed_emb

    exact_route_mismatch = False
    if robot_hint_route:
        eff_arm_mode = robot_hint_arm_mode if robot_hint_arm_mode in ("exact", "piper_any") else "exact"
        if eff_arm_mode == "piper_any" and robot_hint_route in ("piper_single", "piper_dual"):
            exact_route_mismatch = installed_route not in ("piper_single", "piper_dual")
        else:
            exact_route_mismatch = installed_route != robot_hint_route

    idle_strict_ok = _strict_idle_passed(frozen_idle, max_pen_mm=5.0)
    gate_ok = gate_info["passed"] or (not strict_frame0_gate)
    probe_valid = bool(
        family_gate.get("probe_family_norm", "unknown") != "unknown"
        or robot_family != "unknown"
    )
    compiled_probe_ok = bool(
        pkg_info.get("probe_passed", False)
        or (prefreeze_applied and idle_strict_ok)
    )
    if family_gate["robot_family_match"]:
        family_ok = True
        family_gate["arbitration"] = "verified_family_match"
    elif family_gate["robot_family_mismatch"]:
        if strict_robot_family_gate:
            family_ok = False
            family_gate["arbitration"] = "blocked_family_mismatch"
        elif (
            probe_valid
            and compiled_probe_ok
            and idle_strict_ok
            and not family_gate.get("suspected_humanoid_misclass", False)
            and not family_gate.get("suspected_gripper_misclass", False)
        ):
            family_ok = True
            family_gate["arbitration"] = "non_strict_trust_compiled_probe"
            report["hardware_mismatch_warning"] = (
                f"hardware={family_gate['hardware_route_norm']} vs "
                f"probe={family_gate['probe_family_norm']} (non-strict compiled kinematics trusted; idle_pen={frozen_idle.get('max_penetration_mm')}mm)"
            )
        else:
            family_ok = True
            family_gate["arbitration"] = "non_strict_bypassed_mismatch"
    elif family_gate.get("identity_status") in ("unverified_hardware_unknown", "both_unknown"):
        family_ok = not strict_robot_family_gate
        family_gate["arbitration"] = (
            "blocked_unverified_hardware_unknown"
            if strict_robot_family_gate
            else "non_strict_unverified_hardware_unknown_warning"
        )
        report["hardware_mismatch_warning"] = (
            f"hardware=unknown({family_gate.get('hardware_confidence')}) vs "
            f"probe={family_gate['probe_family_norm']} (identity_unverified; robot_family_match=False)"
        )
    else:
        family_ok = not strict_robot_family_gate
        family_gate["arbitration"] = "blocked_unverified_identity" if strict_robot_family_gate else "non_strict_unverified_identity"

    if exact_route_mismatch:
        family_ok = False
        family_gate["arbitration"] = "blocked_exact_route_mismatch"
        family_gate["exact_route_requested"] = robot_hint_route
        family_gate["exact_route_installed"] = installed_route

    report["overall_passed"] = bool(
        gen_info["rc"] == 0 and gate_ok and family_ok and (not exact_route_mismatch) and idle_strict_ok
    )
    if not report["overall_passed"]:
        reasons: list[str] = []
        if not gate_info["passed"]:
            reasons.append("frame0_temporal_drift_to_end")
        if exact_route_mismatch:
            reasons.append(
                f"exact_route_mismatch(requested={robot_hint_route},installed={installed_route})"
            )
        elif not family_ok:
            if family_gate.get("suspected_humanoid_misclass"):
                reasons.append(
                    f"suspected_humanoid_misclass(probe={family_gate['probe_family']},"
                    f"reasons={','.join(family_gate.get('humanoid_misclass_reasons') or [])})"
                )
            elif family_gate.get("suspected_gripper_misclass"):
                reasons.append(
                    f"suspected_gripper_misclass(probe={family_gate['probe_family']},"
                    f"reasons={','.join(family_gate.get('gripper_misclass_reasons') or [])})"
                )
            elif family_gate.get("identity_status") in ("unverified_hardware_unknown", "both_unknown"):
                reasons.append(
                    f"{family_gate['identity_status']}(hardware={family_gate['hardware_route']},"
                    f"confidence={family_gate['hardware_confidence']},probe={family_gate['probe_family']})"
                )
            else:
                reasons.append(
                    f"robot_family_mismatch(hardware={family_gate['hardware_route_norm']},"
                    f"probe={family_gate['probe_family_norm']})"
                )
        if not idle_strict_ok:
            reasons.append(f"frozen_idle_check_failed({frozen_idle.get('max_penetration_mm')}mm)")
        report["failure_reason"] = ";".join(reasons) or "unknown"

    report["total_seconds"] = round(time.monotonic() - t_att0, 2)
    return report


def build_from_scratch(
    video: Path,
    out_dir: Path,
    *,
    launcher_dir: Path,
    portable_dir: Path,
    review60_dir: Path | None,
    token_file: Path,
    python_bin: Path,
    keyframe: str = "auto",
    existing_job_tag: str | None = None,
    timeout_s: int = 7200,
    strict_frame0_gate: bool = True,
    strict_robot_family_gate: bool = True,
    robot_hint: str | None = None,
    metadata_json: Path | None = None,
    top_k_candidates: int = 3,
    strict_blind: bool = False,
) -> dict[str, Any]:
    t_total0 = time.monotonic()
    video = video.resolve(strict=True)
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be fresh/empty: {out_dir}")

    video_sha = sha256_file(video)
    if (
        isinstance(top_k_candidates, bool)
        or not isinstance(top_k_candidates, int)
        or not (1 <= top_k_candidates <= len(_rh.SUPPORTED_ROUTES))
    ):
        raise ValueError(
            f"top_k_candidates must be int in [1, {len(_rh.SUPPORTED_ROUTES)}], got {top_k_candidates!r}"
        )
    k_eff = int(top_k_candidates)
    hint_spec = _rh.resolve_robot_hint(robot_hint=robot_hint, metadata_json=metadata_json)

    reuse_info: dict[str, Any] | None = None
    if existing_job_tag:
        reuse_info = _validate_existing_job_reuse(
            launcher_dir=launcher_dir,
            existing_job_tag=existing_job_tag,
            video_sha=video_sha,
            hint_spec=hint_spec,
            strict_blind=strict_blind,
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    hint_audit: dict[str, Any] = {
        "strict_blind": bool(strict_blind),
        "robot_hint_raw": hint_spec["raw"],
        "robot_hint_canonical": hint_spec["canonical"],
        "robot_hint_route": hint_spec["route"],
        "robot_hint_arm_mode": hint_spec["arm_mode"],
        "robot_hint_from_metadata_json": bool(hint_spec["from_metadata_json"]),
        "robot_hint_metadata_key": hint_spec["metadata_key"],
        "robot_hint_metadata_error": hint_spec["metadata_error"],
        "robot_hint_unrecognized": bool(hint_spec["unrecognized"]),
        "top_k_candidates_limit": k_eff,
    }
    if reuse_info is not None:
        # Always preserve the reused job's true original status.json provenance; record validation-only hint separately.
        hint_audit.update(
            robot_hint_raw=reuse_info["orig_hint_raw"],
            robot_hint_canonical=reuse_info["orig_status_hint_canonical"],
            robot_hint_route=reuse_info["orig_status_hint_route"],
            robot_hint_arm_mode=reuse_info["orig_status_hint_arm_mode"],
            robot_hint_from_metadata_json=reuse_info["orig_from_metadata_json"],
            robot_hint_metadata_key=reuse_info["orig_metadata_key"],
            robot_hint_metadata_error=None,
            robot_hint_unrecognized=reuse_info["orig_hint_unrecognized"],
        )
        if hint_spec["provided"]:
            hint_audit["reuse_validation_hint"] = {
                "raw": hint_spec["raw"],
                "canonical": hint_spec["canonical"],
                "route": hint_spec["route"],
                "arm_mode": hint_spec["arm_mode"],
                "from_metadata_json": bool(hint_spec["from_metadata_json"]),
                "metadata_key": hint_spec["metadata_key"],
            }

    # Path A: Valid metadata hint -> bind directly, skip brittle blind guessing, no cross-family switching
    if hint_spec["matched"]:
        top_list = (
            ["piper_single", "piper_dual"]
            if hint_spec["arm_mode"] == "piper_any" and hint_spec["canonical"] == "agilex_piper"
            else [hint_spec["route"]]
        )
        # Never let a broader validation hint (e.g. piper_any) relax a stricter original reuse constraint
        eff_hint_route = hint_spec["route"]
        eff_hint_arm_mode = hint_spec["arm_mode"]
        if (
            reuse_info is not None
            and reuse_info["orig_route"] != "unknown"
            and reuse_info["orig_arm_mode"] == "exact"
            and eff_hint_arm_mode == "piper_any"
        ):
            eff_hint_route = reuse_info["orig_route"]
            eff_hint_arm_mode = "exact"
        report = _run_single_stage1_attempt(
            video=video,
            video_sha=video_sha,
            attempt_dir=out_dir,
            launcher_dir=launcher_dir,
            portable_dir=portable_dir,
            review60_dir=review60_dir,
            token_file=token_file,
            python_bin=python_bin,
            keyframe=keyframe,
            existing_job_tag=existing_job_tag,
            timeout_s=timeout_s,
            strict_frame0_gate=strict_frame0_gate,
            strict_robot_family_gate=strict_robot_family_gate,
            robot_hint_route=eff_hint_route,
            robot_hint_source=(reuse_info["orig_source"] if reuse_info is not None else "metadata_hint"),
            robot_hint_arm_mode=eff_hint_arm_mode,
            top_k=k_eff,
            catch_attempt_errors=True,
        )
        installed_route = report.get("installed_route")
        installed_emb = report.get("installed_embodiment", "unknown")
        eff_source = reuse_info["orig_source"] if reuse_info is not None else "metadata_hint"
        selected_cand = installed_route if report.get("overall_passed") else None
        attempt_summary = _summarize_attempt(0, eff_source, selected_cand or hint_spec["route"], report, out_dir)
        report.update(
            hint_audit,
            robot_id_source=eff_source,
            pure_vision_robot_id=(eff_source != "metadata_hint"),
            installed_route=installed_route,
            installed_embodiment=installed_emb,
            top_k_candidates=top_list,
            selected_candidate=selected_cand,
            topk_backtrack_used=False,
            topk_attempts=[attempt_summary],
            total_seconds=round(time.monotonic() - t_total0, 2),
        )
        _write_stage1_reports(out_dir, report)
        return report

    # Path B: No valid metadata hint (absent or unrecognized) -> Vision + Top-K auto-backtracking
    can_backtrack = not bool(existing_job_tag)
    enforce_reuse_route = bool(
        reuse_info is not None
        and reuse_info["orig_route"] != "unknown"
        and (
            strict_robot_family_gate
            or reuse_info["orig_source"] in ("metadata_hint", "vision_topk_backtrack")
        )
    )
    reuse_route_constraint = reuse_info["orig_route"] if enforce_reuse_route else None
    reuse_arm_mode_constraint = reuse_info["orig_arm_mode"] if enforce_reuse_route else None
    attempt0_report = _run_single_stage1_attempt(
        video=video,
        video_sha=video_sha,
        attempt_dir=out_dir,
        launcher_dir=launcher_dir,
        portable_dir=portable_dir,
        review60_dir=review60_dir,
        token_file=token_file,
        python_bin=python_bin,
        keyframe=keyframe,
        existing_job_tag=existing_job_tag,
        timeout_s=timeout_s,
        strict_frame0_gate=strict_frame0_gate,
        strict_robot_family_gate=strict_robot_family_gate,
        robot_hint_route=reuse_route_constraint,
        robot_hint_source=(reuse_info["orig_source"] if reuse_route_constraint else None),
        robot_hint_arm_mode=reuse_arm_mode_constraint,
        top_k=k_eff,
        catch_attempt_errors=True,
    )

    gen0 = attempt0_report.get("generation") or {}
    fg0 = attempt0_report.get("robot_family_gate") or {}
    job_dir0 = Path(gen0["job_dir"]) if gen0.get("job_dir") else None
    job_tag0 = str(gen0["job_tag"]) if gen0.get("job_tag") else None
    hw_route0, top_k_list = _read_hardware_topk_candidates(job_dir0, job_tag0, top_k=k_eff)
    orig_source0 = reuse_info["orig_source"] if reuse_info is not None else "vision"
    installed_route0 = attempt0_report.get("installed_route")
    installed_emb0 = attempt0_report.get("installed_embodiment", "unknown")
    attempts_log: list[dict[str, Any]] = [
        _summarize_attempt(0, orig_source0, hw_route0 or "unknown", attempt0_report, out_dir)
    ]

    if attempt0_report.get("overall_passed") or not can_backtrack:
        attempt0_report.update(
            hint_audit,
            robot_id_source=orig_source0,
            pure_vision_robot_id=(orig_source0 != "metadata_hint"),
            installed_route=installed_route0,
            installed_embodiment=installed_emb0,
            top_k_candidates=top_k_list,
            selected_candidate=(installed_route0 if attempt0_report.get("overall_passed") else None),
            topk_backtrack_used=False,
            topk_attempts=attempts_log,
            total_seconds=round(time.monotonic() - t_total0, 2),
        )
        _write_stage1_reports(out_dir, attempt0_report)
        return attempt0_report

    # Skip a candidate only if Attempt 0 actually constructed and evaluated that matching embodiment.
    constructed_route = (
        installed_route0
        if (
            hw_route0
            and hw_route0 != "unknown"
            and installed_route0 is not None
            and fg0.get("probe_family_norm") not in (None, "unknown")
            and fg0.get("probe_family_norm") == _rh.normalize_robot_family(hw_route0)
        )
        else None
    )
    fallback_queue = [cand for cand in top_k_list if cand != constructed_route]

    final_report = attempt0_report
    selected_candidate: str | None = None
    final_installed_route: str | None = installed_route0
    final_installed_emb: str = installed_emb0
    backtrack_used = False

    for idx, cand in enumerate(fallback_queue, start=1):
        backtrack_used = True
        cand_dir = out_dir / "topk_attempts" / f"attempt_{idx:02d}_{cand}"
        print(
            f"[from_scratch] Top-K backtrack attempt {idx}/{len(fallback_queue)}: trying candidate={cand}",
            flush=True,
        )
        cand_report = _run_single_stage1_attempt(
            video=video,
            video_sha=video_sha,
            attempt_dir=cand_dir,
            launcher_dir=launcher_dir,
            portable_dir=portable_dir,
            review60_dir=review60_dir,
            token_file=token_file,
            python_bin=python_bin,
            keyframe=keyframe,
            existing_job_tag=None,
            timeout_s=timeout_s,
            strict_frame0_gate=strict_frame0_gate,
            strict_robot_family_gate=strict_robot_family_gate,
            robot_hint_route=cand,
            robot_hint_source="vision_topk_backtrack",
            robot_hint_arm_mode="exact",
            top_k=k_eff,
            catch_attempt_errors=True,
        )
        attempts_log.append(
            _summarize_attempt(idx, "vision_topk_backtrack", cand, cand_report, cand_dir)
        )
        if cand_report.get("overall_passed"):
            final_report = _promote_winning_attempt(out_dir, cand_dir, cand_report)
            attempts_log[0]["attempt_dir"] = str(out_dir / "topk_attempts" / "attempt_00_initial")
            attempts_log[-1]["attempt_dir"] = str(out_dir)
            selected_candidate = cand
            final_installed_route = final_report.get("installed_route")
            final_installed_emb = final_report.get("installed_embodiment", "unknown")
            break

    if not final_report.get("overall_passed") and backtrack_used:
        prev_reason = final_report.get("failure_reason") or "unknown"
        final_report["failure_reason"] = f"{prev_reason};topk_backtrack_exhausted"

    final_report.update(
        hint_audit,
        robot_id_source="vision_topk_backtrack" if backtrack_used else "vision",
        pure_vision_robot_id=True,
        installed_route=final_installed_route,
        installed_embodiment=final_installed_emb,
        top_k_candidates=top_k_list,
        selected_candidate=selected_candidate,
        topk_backtrack_used=backtrack_used,
        topk_backtrack_exhausted=bool(backtrack_used and not final_report.get("overall_passed")),
        topk_attempts=attempts_log,
        total_seconds=round(time.monotonic() - t_total0, 2),
    )
    _write_stage1_reports(out_dir, final_report)
    return final_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, help="Anonymous input MP4 path")
    ap.add_argument("out_dir", type=Path, help="Fresh output directory for frozen scene & reports")
    ap.add_argument("--launcher-dir", type=Path, default=REG_ROOT / "launcher32")
    ap.add_argument("--portable-dir", type=Path, default=REG_ROOT / "portable32")
    ap.add_argument("--review60-dir", type=Path, default=REG_ROOT / "review60_1")
    ap.add_argument("--token-file", type=Path, default=Path.home() / ".dsh_fwd_18597_token")
    ap.add_argument("--python-bin", type=Path, default=None)
    ap.add_argument("--keyframe", default="auto")
    ap.add_argument("--existing-job-tag", default=None)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--robot-hint", type=str, default=None, help="Optional dataset robot_type metadata hint")
    ap.add_argument("--metadata-json", type=Path, default=None, help="Optional metadata JSON with robot_type/robot_expected")
    ap.add_argument("--top-k-candidates", type=int, default=3, help="Max ranked candidates for no-metadata Stage 1 backtracking (default 3)")
    ap.add_argument("--strict-blind", action="store_true", help="Record strict-blind audit context faithfully in reports")
    ap.add_argument("--no-strict-frame0-gate", action="store_true")
    ap.add_argument("--no-strict-robot-family-gate", action="store_true")
    args = ap.parse_args()
    if not (1 <= args.top_k_candidates <= len(_rh.SUPPORTED_ROUTES)):
        ap.error(f"--top-k-candidates must be between 1 and {len(_rh.SUPPORTED_ROUTES)}")

    python_bin = resolve_python_bin(args.launcher_dir, args.python_bin)
    review60_dir = args.review60_dir if args.review60_dir.is_dir() else None
    rep = build_from_scratch(
        video=args.video,
        out_dir=args.out_dir,
        launcher_dir=args.launcher_dir,
        portable_dir=args.portable_dir,
        review60_dir=review60_dir,
        token_file=args.token_file,
        python_bin=python_bin,
        keyframe=args.keyframe,
        existing_job_tag=args.existing_job_tag,
        timeout_s=args.timeout,
        strict_frame0_gate=not args.no_strict_frame0_gate,
        strict_robot_family_gate=not args.no_strict_robot_family_gate,
        robot_hint=args.robot_hint,
        metadata_json=args.metadata_json,
        top_k_candidates=args.top_k_candidates,
        strict_blind=args.strict_blind,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("overall_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
