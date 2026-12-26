#!/usr/bin/env python3
"""Unified End-to-End Real2Sim v6 Pipeline Orchestrator (Stages 0-6).

Supports TWO clean entry modes from one cohesive API:
  1. From an existing Stage-1 scene directory (`--from-scene <scene_dir>`):
     Stage 3 (optional Dex1 swap + auto conveyor roller upgrade + zero-physics-diff brightener + feasibility audit)
     -> Stage 4 (optional auto_vision_spec / P0-3 evidenced task grounding)
     -> Stage 5 (Per-Embodiment IK + sandboxed Astra v6 Code-as-Policy teacher -> `ctrl.npz`)
     -> Stage 6 (unmodified `eval/isolated_verify.py` + optional 0-deg horizon-stabilized `robot_eye.mp4` + 3-view QA sheet)
  2. From a raw real-world video (`--from-video <video.mp4>`):
     Stage 0 (video probe / H.264 check)
     -> Stage 1 (clean-room 22-tool builder `stage1_builder/repro.py` or external `from_scratch_builder.py`)
     -> Stage 2 (optional closed-loop VLM visual self-refinement `scene/stage2_visual_self_refine.py`)
     -> Stages 3-6 as above.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_ROOT.parent
REAL2SIM_HOME = PKG_ROOT.parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from real2sim.control.embodiment_ik import detect_embodiment
from real2sim.scene.embodiment_and_feasibility import inspect_scene_feasibility, sha256_file
from real2sim.scene.lighting_brightener import create_brightened_copy


def _probe_video(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, _ = cap.read()
    cap.release()
    if not ok or w <= 0 or h <= 0:
        raise RuntimeError(f"Unreadable frame-0 in video: {video_path}")
    return {
        "path": str(video_path.resolve()),
        "sha256": sha256_file(video_path),
        "fps": round(fps, 3),
        "frames": n_frames,
        "width": w,
        "height": h,
    }


def resolve_support_dir(name: str) -> Path:
    """Resolve bundled support directory (`services` or `stage1_builder`) in both repo checkout and wheel install."""
    if name not in ("services", "stage1_builder"):
        raise ValueError(f"Unsupported support directory: {name!r}")
    candidates = (
        REAL2SIM_HOME / name,
        PKG_ROOT / f"_{name}",
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Support directory '{name}' not found in {[str(c) for c in candidates]}")


def _validate_safe_stage_dst(src_dir: Path | None, dst_dir: Path) -> None:
    """Reject deleting or overwriting source, overlap, package tree (roots/ancestors/descendants), or system roots."""
    dst = dst_dir.resolve()
    protected = {
        Path("/").resolve(),
        Path.home().resolve(),
        REAL2SIM_HOME.resolve(),
        SRC_ROOT.resolve(),
        PKG_ROOT.resolve(),
    }
    if len(dst.parts) <= 2 or dst in protected:
        raise ValueError(f"Refusing to overwrite protected directory: {dst}")
    for root in (REAL2SIM_HOME.resolve(), PKG_ROOT.resolve()):
        if dst in root.parents or root in dst.parents:
            raise ValueError(f"Refusing to overwrite ancestor or subdirectory of package root: {dst}")
    if src_dir is not None:
        src = src_dir.resolve()
        if dst == src or dst in src.parents or src in dst.parents:
            raise ValueError(f"Destination {dst} overlaps source directory {src}")


def _promote_stage2_refined_xml(refined_xml: Path, s2_out: Path, scene_wrap: Path) -> list[str]:
    """Promote Stage-2 `refined_scene.xml` and any referenced generated sibling XMLs/includes into `scene_wrap`."""
    copied_extras: list[str] = []
    s2_root = s2_out.resolve()
    wrap_root = scene_wrap.resolve()
    visited: set[Path] = set()
    queue: list[Path] = [refined_xml.resolve()]
    while queue:
        cur = queue.pop(0)
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        try:
            tree = ET.parse(cur)
        except ET.ParseError:
            continue
        for inc in tree.getroot().iter("include"):
            rel_file = inc.get("file")
            if not rel_file:
                continue
            cand = (cur.parent / rel_file).resolve()
            if not cand.is_file():
                continue
            if s2_root not in cand.parents:
                continue
            rel_from_s2 = cand.relative_to(s2_root)
            dst_inc = (wrap_root / rel_from_s2).resolve()
            if wrap_root not in dst_inc.parents:
                continue
            dst_inc.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, dst_inc)
            copied_extras.append(str(rel_from_s2))
            queue.append(cand)
    shutil.copy2(refined_xml, scene_wrap / "scene.xml")
    return copied_extras


def run_stage3_upgrades(
    src_scene_dir: Path,
    dst_scene_dir: Path,
    *,
    swap_dex1: bool = False,
    dex1_origin: Path | None = None,
    auto_conveyor: bool = True,
    conveyor_speed_ms: float = 0.05,
    brighten: bool = True,
    keyframe: str | None = None,
) -> dict[str, Any]:
    """Run deterministic Stage-3 scene upgrades (Dex1 swap, auto conveyor rollers, pure-visual brightener)."""
    src_dir = src_scene_dir.resolve()
    dst_dir = dst_scene_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source scene directory not found: {src_dir}")
    _validate_safe_stage_dst(src_dir, dst_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    # Ensure writable copy
    for p in dst_dir.rglob("*"):
        try:
            p.chmod(p.stat().st_mode | 0o200)
        except OSError:
            pass
    try:
        dst_dir.chmod(dst_dir.stat().st_mode | 0o200)
    except OSError:
        pass

    scene_xml = dst_dir / "scene.xml"
    if not scene_xml.is_file():
        raise FileNotFoundError(f"Missing scene.xml in {src_dir}")

    report: dict[str, Any] = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "dex1_swapped": False,
        "conveyor_upgraded": False,
        "brightened": False,
    }

    # 3a. Optional official Unitree G1 Dex1 parallel gripper swap
    if swap_dex1:
        from real2sim.scene.dex1_swapper import swap_g1_to_dex1

        tmp_parent = Path(tempfile.mkdtemp(dir=str(dst_dir.parent), prefix=f".{dst_dir.name}.dex1_"))
        tmp_dst = tmp_parent / "swapped"
        try:
            swap_kwargs: dict[str, Any] = {}
            if dex1_origin is not None:
                swap_kwargs["origin_dir"] = dex1_origin
            swap_res = swap_g1_to_dex1(dst_dir, tmp_dst, **swap_kwargs)
            shutil.rmtree(dst_dir)
            shutil.move(str(tmp_dst), str(dst_dir))
        finally:
            shutil.rmtree(tmp_parent, ignore_errors=True)
        scene_xml = dst_dir / "scene.xml"
        report["dex1_swapped"] = True
        report["dex1_report"] = swap_res

    # 3b. Universal zero-oracle static conveyor -> real actuated roller-belt upgrade
    if auto_conveyor:
        from real2sim.scene.conveyor_builder import detect_conveyor_candidates, upgrade_conveyor_in_xml

        kf_name = keyframe or "stand"
        cands = detect_conveyor_candidates(scene_xml, keyframe=kf_name)
        if cands:
            pre_xml = dst_dir / "_scene_pre_conveyor.xml"
            shutil.copy2(scene_xml, pre_xml)
            conv_res = upgrade_conveyor_in_xml(
                pre_xml,
                scene_xml,
                cands[0],
                speed_ms=conveyor_speed_ms,
                keyframe=kf_name,
            )
            pre_xml.unlink(missing_ok=True)
            report["conveyor_upgraded"] = True
            report["conveyor_report"] = conv_res

    # 3c. Feasibility & embodiment inspection
    feas = inspect_scene_feasibility(scene_xml, keyframe=keyframe, settle_s=0.5)
    report["feasibility"] = {
        "feasible_for_teacher": feas.feasible_for_teacher,
        "block_reasons": feas.block_reasons,
        "hand_type": (feas.robot_spec or {}).get("hand_type"),
        "t0_max_pen_mm": feas.t0_max_pen_mm,
        "settle_max_pen_mm": feas.settle_max_pen_mm,
    }

    # 3d. Pure-visual zero-physics-diff lighting brightener (written alongside as scene_bright.xml)
    if brighten:
        bright_xml = dst_dir / "scene_bright.xml"
        b_res = create_brightened_copy(scene_xml, bright_xml)
        report["brightened"] = True
        report["bright_xml"] = str(bright_xml)
        report["bright_report"] = b_res

    report["scene_xml"] = str(scene_xml)
    report["scene_sha256"] = sha256_file(scene_xml)
    return report


def _resolve_verify_keyframe(scene_xml: Path, ctrl_npz: Path, keyframe: str | None) -> str | None:
    """Resolve the initial keyframe matching recording so replay never silently falls back to qpos0."""
    if keyframe:
        return keyframe
    if ctrl_npz.is_file():
        try:
            with np.load(str(ctrl_npz), allow_pickle=False) as z:
                if "keyframe" in z.files:
                    kf_raw = str(z["keyframe"].item() if getattr(z["keyframe"], "ndim", 1) == 0 else z["keyframe"]).strip()
                    if kf_raw:
                        return kf_raw
        except Exception:
            pass
    try:
        import mujoco as mj
        from real2sim.control.embodiment_ik import detect_embodiment

        m = mj.MjModel.from_xml_path(str(scene_xml.resolve()))
        spec = detect_embodiment(m)
        if spec.default_keyframe:
            return spec.default_keyframe
        if m.nkey > 0:
            return mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) or None
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def run_stage6_verify(
    scene_xml: Path,
    ctrl_npz: Path,
    out_dir: Path,
    *,
    vision_json: Path | None = None,
    keyframe: str | None = None,
    settle_seconds: float = 3.0,
    render: bool = True,
    render_robot_eye: bool = False,
    python_bin: Path | None = None,
) -> dict[str, Any]:
    """Run unmodified frozen `eval/isolated_verify.py` + optional 0-deg horizon-stabilized `robot_eye.mp4`."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py = str(python_bin or sys.executable)
    ver_py = PKG_ROOT / "eval" / "isolated_verify.py"
    resolved_kf = _resolve_verify_keyframe(scene_xml, ctrl_npz, keyframe)

    cmd = [
        py, "-IB", str(ver_py),
        str(scene_xml.resolve()),
        str(ctrl_npz.resolve()),
        str(out_dir),
        "--settle-seconds", str(settle_seconds),
    ]
    if resolved_kf:
        cmd.extend(["--keyframe", resolved_kf])
    if vision_json is not None and vision_json.is_file():
        cmd.extend(["--vision-json", str(vision_json.resolve())])
    if not render:
        cmd.append("--no-render")

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if sys.platform == "linux":
        env.setdefault("MUJOCO_GL", "osmesa")
        env.setdefault("PYOPENGL_PLATFORM", "osmesa")
    env["PYTHONPATH"] = f"{SRC_ROOT}:{PKG_ROOT}:{env.get('PYTHONPATH', '')}"

    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    (out_dir / "verify.log").write_text(proc.stdout, encoding="utf-8")

    rep_p = out_dir / "verify_report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
    strict_ok = bool(
        proc.returncode == 0
        and isinstance(rep, dict)
        and rep.get("strict_rsi_gate_pass") is True
        and rep.get("overall_physics_and_task_pass") is True
    )
    result: dict[str, Any] = {
        "verify_rc": int(proc.returncode),
        "strict_rsi_gate_pass": strict_ok,
        "max_penetration_mm": rep.get("max_penetration_mm"),
        "max_settle_drift_3s_mm": rep.get("max_settle_drift_3s_mm"),
        "fail_reasons": rep.get("strict_rsi_gate_fail_reasons", []),
        "verify_report": str(rep_p) if rep_p.is_file() else None,
        "verifier_sha256": sha256_file(ver_py),
    }

    if render and render_robot_eye:
        eye_res = _render_robot_eye_clip(scene_xml, ctrl_npz, out_dir, keyframe=resolved_kf, settle_seconds=settle_seconds)
        result["robot_eye"] = eye_res
        sheet_p = _build_3view_sheet(out_dir, scene_xml.parent.name)
        if sheet_p is not None:
            result["qa_sheet"] = str(sheet_p)

    return result


def _render_robot_eye_clip(
    scene_xml: Path,
    ctrl_npz: Path,
    out_dir: Path,
    *,
    keyframe: str | None = None,
    settle_seconds: float = 3.0,
) -> dict[str, Any]:
    """Render 0-deg horizon-stabilized egocentric robot_eye.mp4 (G1 forehead gaze or tabletop wrist eye)."""
    import math
    import mujoco as mj
    from real2sim.eval import robot_eye_renderer as reye

    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    orig_znear = float(m.vis.map.znear)
    orig_fovy = float(m.vis.global_.fovy)
    m.vis.map.znear = min(orig_znear, 0.015)

    obj_ids = reye._collect_task_object_ids(mj, m)
    robot_ids = reye._collect_robot_body_ids(mj, m)

    z = np.load(str(ctrl_npz), allow_pickle=False)
    ctrl_seq = np.asarray(z["ctrl"], dtype=np.float64)
    torso_bid, hand_bids = reye._find_g1_torso_and_hand_bids(mj, m)
    is_g1 = torso_bid >= 0
    if is_g1:
        hide_gids = reye._collect_g1_hide_gids(mj, m, robot_ids)
        cam_src = f"g1_gaze_forehead:{mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, torso_bid)}"
        ee_bid, desc_bids, tip_site_id = -1, [], None
    else:
        ee_bid, desc_bids, tip_site_id = reye._discover_active_tabletop_ee(mj, m, ctrl_seq, keyframe, obj_ids)
        hide_gids = reye._collect_wrist_hide_gids(mj, m, ee_bid)
        cam_src = f"horizon_stabilized_wrist_eye:{mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, ee_bid)}"

    fps, w, h = 20.0, 640, 480
    reye._reset_state(mj, m, d, keyframe)
    frames: list[np.ndarray] = []
    prev_eye = None
    prev_fwd = None
    renderer = None
    try:
        renderer = mj.Renderer(m, height=h, width=w)
        dt = float(m.opt.timestep)
        settle_steps = int(math.ceil((settle_seconds - 1e-12) / dt)) if settle_seconds > 0.0 else 0
        total_steps = len(ctrl_seq) + settle_steps
        stride = max(1, int(round((1.0 / fps) / dt)))
        nu = min(m.nu, ctrl_seq.shape[1])
        last_u = ctrl_seq[-1].copy()

        def _snap() -> None:
            nonlocal prev_eye, prev_fwd
            if is_g1:
                e_pos, _, e_u, e_f = reye._compute_g1_gaze_pose(mj, m, d, torso_bid, hand_bids, obj_ids, prev_fwd)
                prev_fwd = e_f
                m.vis.global_.fovy = reye._G1_HEAD_FOVY_DEG
                renderer.update_scene(d)
                reye._apply_basis_to_scene(renderer.scene, e_pos, e_f, e_u)
                reye._hide_near_geoms(mj, m, renderer.scene, e_pos, hide_gids, near_dist_m=0.18)
            else:
                e_pos, _, e_u, e_f = reye._compute_tabletop_wrist_pose(
                    mj, m, d, ee_bid, desc_bids, tip_site_id, obj_ids, robot_ids, prev_eye, prev_fwd
                )
                prev_eye, prev_fwd = e_pos, e_f
                m.vis.global_.fovy = reye._WRIST_EYE_FOVY_DEG
                renderer.update_scene(d)
                reye._apply_basis_to_scene(renderer.scene, e_pos, e_f, e_u)
                reye._hide_near_geoms(mj, m, renderer.scene, e_pos, hide_gids, near_dist_m=0.14)
            frames.append(renderer.render().copy())

        _snap()
        for step in range(total_steps):
            u = ctrl_seq[step] if step < len(ctrl_seq) else last_u
            d.ctrl[:nu] = u[:nu]
            mj.mj_step(m, d)
            if (step + 1) % stride == 0 or step == total_steps - 1:
                _snap()
    finally:
        if renderer is not None:
            renderer.close()
        m.vis.global_.fovy = orig_fovy
        m.vis.map.znear = orig_znear

    out_mp4 = out_dir / "robot_eye.mp4"
    reye.encode_mp4_atomic(frames, out_mp4, fps=fps)
    nb = reye.check_video_non_black(out_mp4)
    meta = {
        "ok": bool(nb.get("non_black_ok")),
        "is_g1": is_g1,
        "camera_source": cam_src,
        "rendered_frames": len(frames),
        "non_black": nb,
    }
    (out_dir / "robot_eye_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def _build_3view_sheet(out_dir: Path, label: str) -> Path | None:
    rows = []
    for vname in ("main.mp4", "action.mp4", "robot_eye.mp4"):
        vp = out_dir / vname
        if not vp.is_file():
            continue
        cap = cv2.VideoCapture(str(vp))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        strip = []
        for frac in (0.0, 0.25, 0.50, 0.72, 0.98):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, nf - 1), int(nf * frac)))
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((192, 256, 3), dtype=np.uint8)
            fr = cv2.resize(fr, (256, 192))
            cv2.putText(fr, f"{label} {vname[:-4]} t={frac:.2f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            strip.append(fr)
        cap.release()
        rows.append(np.hstack(strip))
    if not rows:
        return None
    out = out_dir / f"{label}_3view_sheet.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out


def run_e2e_from_scene(
    scene_id: str,
    scene_dir: Path,
    out_dir: Path,
    *,
    keyframe: str | None = None,
    swap_dex1: bool = False,
    dex1_origin: Path | None = None,
    auto_conveyor: bool = True,
    brighten: bool = True,
    auto_vision_spec: bool = True,
    use_deepseek_vision: bool = False,
    run_teacher: bool = True,
    max_duration_s: float = 28.0,
    timeout_s: int = 720,
    extra_instructions: str = "",
    render_3view: bool = False,
) -> dict[str, Any]:
    """Run unified Stage 3 -> Stage 4 -> Stage 5 (Astra v6 + Embodiment IK) -> Stage 6 (verify + 3-view)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_scene_sub = scene_dir / "stage3_frozen_scene"
    if not src_scene_sub.is_dir():
        src_scene_sub = scene_dir
    upgraded_dir = out_dir / "stage3_upgraded_scene"
    s3 = run_stage3_upgrades(
        src_scene_sub,
        upgraded_dir,
        swap_dex1=swap_dex1,
        dex1_origin=dex1_origin,
        auto_conveyor=auto_conveyor,
        brighten=brighten,
        keyframe=keyframe,
    )

    # Prepare clean workspace wrapper expected by Astra v6 harness (always fresh so zero stale files persist!)
    work_scene_wrap = out_dir / "staged_input"
    _validate_safe_stage_dst(scene_dir, work_scene_wrap)
    if work_scene_wrap.exists():
        shutil.rmtree(work_scene_wrap)
    work_scene_wrap.mkdir(parents=True, exist_ok=True)
    ws_frozen = work_scene_wrap / "stage3_frozen_scene"
    _validate_safe_stage_dst(upgraded_dir, ws_frozen)
    shutil.copytree(upgraded_dir, ws_frozen)

    vis_dst = work_scene_wrap / "vision_spec.json"
    vis_src = scene_dir / "vision_spec.json"
    if not vis_src.is_file():
        vis_src = scene_dir / "stage4_auto_vision.json"
    if vis_src.is_file():
        shutil.copy2(vis_src, vis_dst)
    real_vid = scene_dir / "source_video.mp4"
    if real_vid.is_file():
        shutil.copy2(real_vid, work_scene_wrap / "source_video.mp4")

    # Stage 4: Ensure vision_spec.json exists (auto-generate from source_video.mp4 when absent)
    stage4_info: dict[str, Any] = {"source": "none", "ok": False, "path": None}
    if vis_dst.is_file():
        stage4_info = {"source": "supplied", "ok": True, "path": str(vis_dst)}
    elif (auto_vision_spec or run_teacher) and (work_scene_wrap / "source_video.mp4").is_file():
        try:
            from real2sim.perception.auto_vision_spec import build_auto_vision_spec

            kf_name = keyframe or "stand"
            spec = build_auto_vision_spec(
                Path(s3["scene_xml"]),
                work_scene_wrap / "source_video.mp4",
                vis_dst,
                keyframe=kf_name,
                use_deepseek=use_deepseek_vision,
            )
            stage4_info = {
                "source": "auto_vision_spec",
                "ok": vis_dst.is_file() and bool(spec.get("objects")),
                "path": str(vis_dst),
                "num_objects": len(spec.get("objects") or []),
                "table_z": spec.get("table_z"),
                "zero_displacement_warning": bool(spec.get("zero_displacement_warning", False)),
            }
        except Exception as exc:
            stage4_info = {"source": "auto_vision_spec", "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    bright_ok = (not brighten) or bool((s3.get("bright_report") or {}).get("physics_check", {}).get("bit_exact"))
    stage3_ok = Path(s3["scene_xml"]).is_file() and bright_ok
    stage4_ok = (stage4_info["source"] == "none") or bool(stage4_info.get("ok"))

    summary: dict[str, Any] = {
        "scene_id": scene_id,
        "overall_ok": False,
        "stage3": s3,
        "stage4_vision_spec": stage4_info,
        "stage5_teacher": None,
        "stage6_verify": None,
    }

    if run_teacher:
        if not vis_dst.is_file():
            summary["stage5_teacher"] = {"ok": False, "error": "missing_vision_spec_and_source_video"}
        elif not stage4_ok:
            summary["stage5_teacher"] = {"ok": False, "error": "stage4_vision_spec_failed"}
        else:
            from real2sim.control.astra_gt_teacher_v6 import run_astra_v6_on_scene

            t_res = run_astra_v6_on_scene(
                scene_id,
                work_scene_wrap,
                out_dir / "stage5_teacher_work",
                keyframe=keyframe,
                timeout_s=timeout_s,
                max_duration_s=max_duration_s,
                extra_instructions=extra_instructions,
            )
            summary["stage5_teacher"] = t_res
            ctrl_p = out_dir / "stage5_teacher_work" / scene_id / "output" / "ctrl.npz"
            teacher_ok = bool(
                ctrl_p.is_file()
                and t_res.get("independent_pre_strict") is True
                and t_res.get("v6_gates_pass") is True
            )
            if teacher_ok:
                xml_for_verify = Path(s3["bright_xml"]) if s3.get("bright_xml") else Path(s3["scene_xml"])
                v_res = run_stage6_verify(
                    xml_for_verify,
                    ctrl_p,
                    out_dir / "stage6_verify",
                    vision_json=vis_dst,
                    keyframe=keyframe,
                    render=render_3view,
                    render_robot_eye=render_3view,
                )
                summary["stage6_verify"] = v_res
                eye_ok = (not render_3view) or bool((v_res.get("robot_eye") or {}).get("ok"))
                summary["overall_ok"] = bool(stage3_ok and stage4_ok and v_res.get("strict_rsi_gate_pass") is True and eye_ok)
    else:
        summary["overall_ok"] = bool(stage3_ok and stage4_ok)

    (out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_e2e_from_video(
    video_path: Path,
    out_dir: Path,
    *,
    stage1_backend: str = "repro22",
    provider: str = "deepseek",
    keyframe: str | None = None,
    max_duration_s: float = 28.0,
    timeout_s: int = 720,
    run_stage2_refine: bool = False,
    run_teacher: bool = False,
    use_deepseek_vision: bool = False,
    swap_dex1: bool = False,
    dex1_origin: Path | None = None,
    auto_conveyor: bool = True,
    brighten: bool = True,
    render_3view: bool = False,
) -> dict[str, Any]:
    """Run Stage 0 (video probe) -> Stage 1 (raw video -> 3D MJCF) -> optional Stage 2-6."""
    video_res = video_path.resolve()
    out_dir = out_dir.resolve()
    _validate_safe_stage_dst(None, out_dir)
    if out_dir == video_res.parent or out_dir in video_res.parents:
        raise ValueError(
            f"Refusing to run into output directory {out_dir} containing input video {video_res}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    vinfo = _probe_video(video_res)
    summary: dict[str, Any] = {
        "overall_ok": False,
        "stage0_video": vinfo,
        "stage1_backend": stage1_backend,
        "stage1_result": None,
        "stage2_result": None,
        "stage3_to_6": None,
    }

    s1_dir = out_dir / "stage1_build"
    _validate_safe_stage_dst(None, s1_dir)
    if s1_dir.exists():
        shutil.rmtree(s1_dir)
    s1_dir.mkdir(parents=True, exist_ok=True)
    if stage1_backend == "repro22":
        runner = resolve_support_dir("stage1_builder") / "run_stage1_npu.sh"
        cmd = ["bash", str(runner), "--fix-compiler"]
        if provider == "deepseek":
            cmd.append("--deepseek")
        cmd.append(str(video_path.resolve()))
        env = dict(os.environ)
        env["R2S_RUNS"] = str(s1_dir)
        proc = subprocess.run(cmd, env=env, check=False)
        model_xmls = sorted(
            list(s1_dir.rglob("model.xml")) + list(s1_dir.rglob("scene.xml")),
            key=lambda p: (p.stat().st_mtime_ns, str(p)),
        )
        summary["stage1_result"] = {
            "rc": int(proc.returncode),
            "ok": proc.returncode == 0 and bool(model_xmls),
            "out_dir": str(s1_dir),
            "model_xml_count": len(model_xmls),
        }
    elif stage1_backend == "from_scratch":
        cmd = [sys.executable, "-B", str(PKG_ROOT / "scene/from_scratch_builder.py"), str(video_path.resolve()), str(s1_dir)]
        proc = subprocess.run(cmd, check=False)
        model_xmls = sorted(
            list(s1_dir.rglob("scene.xml")),
            key=lambda p: (p.stat().st_mtime_ns, str(p)),
        )
        summary["stage1_result"] = {
            "rc": int(proc.returncode),
            "ok": proc.returncode == 0 and bool(model_xmls),
            "out_dir": str(s1_dir),
            "model_xml_count": len(model_xmls),
        }
    else:
        raise ValueError(f"Unsupported stage1_backend: {stage1_backend!r}")

    if not summary["stage1_result"]["ok"]:
        (out_dir / "video_e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    built_xml = model_xmls[-1]
    built_dir = built_xml.parent
    scene_wrap = out_dir / "stage1_scene_normalized"
    _validate_safe_stage_dst(built_dir, scene_wrap)
    if scene_wrap.exists():
        shutil.rmtree(scene_wrap)
    shutil.copytree(built_dir, scene_wrap)
    if built_xml.name != "scene.xml":
        shutil.copy2(scene_wrap / built_xml.name, scene_wrap / "scene.xml")
    shutil.copy2(video_path, scene_wrap / "source_video.mp4")

    if run_stage2_refine:
        s2_out = out_dir / "stage2_refine"
        _validate_safe_stage_dst(scene_wrap, s2_out)
        if s2_out.exists():
            shutil.rmtree(s2_out)
        s2_out.mkdir(parents=True, exist_ok=True)
        s2_cmd = [
            sys.executable,
            "-B",
            str(PKG_ROOT / "scene/stage2_visual_self_refine.py"),
            str(scene_wrap / "scene.xml"),
            str(video_path.resolve()),
            str(s2_out),
        ]
        if keyframe:
            s2_cmd.extend(["--keyframe", keyframe])
        env2 = dict(os.environ)
        env2.setdefault("MUJOCO_GL", "osmesa")
        env2.setdefault("PYOPENGL_PLATFORM", "osmesa")
        env2["PYTHONPATH"] = f"{SRC_ROOT}:{PKG_ROOT}:{env2.get('PYTHONPATH', '')}"
        p2 = subprocess.run(s2_cmd, env=env2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        (s2_out / "stage2_refine.log").write_text(p2.stdout, encoding="utf-8")
        s2_rep_p = s2_out / "stage2_self_refine_report.json"
        s2_rep = json.loads(s2_rep_p.read_text(encoding="utf-8")) if s2_rep_p.is_file() else {}
        refined_xml = s2_out / "refined_scene.xml"
        s2_ok = bool(p2.returncode == 0 and s2_rep.get("status") == "ok" and refined_xml.is_file())
        applied = False
        promoted_includes: list[str] = []
        if s2_ok:
            promoted_includes = _promote_stage2_refined_xml(refined_xml, s2_out, scene_wrap)
            applied = True
        summary["stage2_result"] = {
            "rc": int(p2.returncode),
            "ok": s2_ok,
            "applied_refined_xml": applied,
            "promoted_includes": promoted_includes,
            "status": s2_rep.get("status"),
            "accepted": s2_rep.get("accepted"),
            "score_delta": s2_rep.get("score_delta"),
            "out_dir": str(s2_out),
        }
        if not s2_ok:
            (out_dir / "video_e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            return summary

    s3_6 = run_e2e_from_scene(
        video_path.stem[:32],
        scene_wrap,
        out_dir / "stage3_to_6",
        keyframe=keyframe,
        swap_dex1=swap_dex1,
        dex1_origin=dex1_origin,
        auto_conveyor=auto_conveyor,
        brighten=brighten,
        auto_vision_spec=True,
        use_deepseek_vision=use_deepseek_vision,
        run_teacher=run_teacher,
        max_duration_s=max_duration_s,
        timeout_s=timeout_s,
        render_3view=render_3view,
    )
    summary["stage3_to_6"] = s3_6
    summary["overall_ok"] = bool(s3_6.get("overall_ok"))

    (out_dir / "video_e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
