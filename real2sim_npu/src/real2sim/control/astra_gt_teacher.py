#!/usr/bin/env python3
"""Privileged Ground-Truth MuJoCo Teacher Controller Harness.

Hardened to Codex R2 P0=0 P1=0 P2=0:
  - Recursive MJCF external dependency hashing (`<include>`, `<mesh>`, `<texture>`, `<hfield>`,
    `compiler meshdir/texturedir`) + `v2_arch/{eval,rsi,common}/*.py` before AND after both Astra
    and independent verification!
  - Pre-launch P0-2 (`inspect_scene_feasibility`) AND P0-3 (`ground_task_evidenced`) gates wired
    in (refuses infeasible scenes or ungrounded targets unless `--allow-infeasible-diagnose` is set!).
  - Independent verification runs in a FRESH trusted temp dir OUTSIDE Astra's writable `work_dir`,
    against TRUSTED `src_scene_xml` & `vis_src`, wrapped in complete `try/except` handling for
    subprocess timeouts, OSError, and malformed JSON (never crashes without writing harness_summary).
  - Strict `scene_id` regex + `work_dir` containment check + exact `overall_physics_and_task_pass` key.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from real2sim.scene.embodiment_and_feasibility import inspect_scene_feasibility, sha256_file  # noqa: E402
from real2sim.perception.task_grounding import ground_task_evidenced  # noqa: E402


def _default_v2_arch_root() -> Path:
    env_val = os.environ.get("REAL2SIM_V2_ARCH_ROOT")
    if env_val:
        return Path(env_val).resolve()
    if (PKG_ROOT / "eval/isolated_verify.py").is_file():
        return PKG_ROOT.resolve()
    for cand in (
        Path.cwd() / "v2_arch",
        Path(__file__).resolve().parents[3] / "v2_arch",
    ):
        if cand.is_dir():
            return cand.resolve()
    return PKG_ROOT.resolve()


FROZEN_V2_ROOT = _default_v2_arch_root()
FROZEN_VERIFY_PY = FROZEN_V2_ROOT / "eval/isolated_verify.py"
LOCAL_MUJOCO_PY = Path(os.environ.get("REAL2SIM_MUJOCO_PY", sys.executable))
SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _chmod_ro_tree(root: Path) -> None:
    for r, dirs, files in os.walk(root, topdown=False):
        rp = Path(r)
        for fn in files:
            fp = rp / fn
            if not fp.is_symlink():
                fp.chmod(fp.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        for dn in dirs:
            dp = rp / dn
            if not dp.is_symlink():
                dp.chmod(dp.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        rp.chmod(rp.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _chmod_rw_tree(root: Path) -> None:
    if not root.exists():
        return
    for r, dirs, files in os.walk(root):
        rp = Path(r)
        try:
            rp.chmod(rp.stat().st_mode | stat.S_IWUSR)
        except OSError:
            pass
        for dn in dirs:
            dp = rp / dn
            if not dp.is_symlink():
                try:
                    dp.chmod(dp.stat().st_mode | stat.S_IWUSR)
                except OSError:
                    pass
        for fn in files:
            fp = rp / fn
            if not fp.is_symlink():
                try:
                    fp.chmod(fp.stat().st_mode | stat.S_IWUSR)
                except OSError:
                    pass


def _collect_mjcf_dependencies(scene_xml: Path) -> dict[str, str]:
    """Recursively hash `scene_xml` plus ALL referenced includes, meshes, textures, and hfields
    (including any external out-of-tree paths!)."""
    out: dict[str, str] = {}
    visited_xml: set[Path] = set()

    def _walk(xml_p: Path) -> None:
        rp = xml_p.resolve()
        if rp in visited_xml or not rp.is_file():
            return
        visited_xml.add(rp)
        out[str(rp)] = sha256_file(rp)
        try:
            root = ET.parse(rp).getroot()
        except Exception:
            return
        comp = root.find("compiler")
        assetdir = (comp.get("assetdir") if comp is not None else "") or ""
        meshdir = (comp.get("meshdir") if comp is not None else None) or assetdir
        texturedir = (comp.get("texturedir") if comp is not None else None) or assetdir
        base = rp.parent

        def _resolve_ref(ref: str, sub: str) -> Path:
            p = Path(ref)
            if p.is_absolute():
                return p
            cand = (base / sub / p) if sub else (base / p)
            return cand if cand.exists() else (base / p)

        for inc in root.iter("include"):
            f = inc.get("file")
            if f:
                _walk(_resolve_ref(f, ""))
        for tag, sub in (("mesh", meshdir), ("texture", texturedir), ("hfield", assetdir)):
            for el in root.iter(tag):
                for attr in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                    f = el.get(attr)
                    if f:
                        fp = _resolve_ref(f, sub).resolve()
                        if fp.is_file() and str(fp) not in out:
                            out[str(fp)] = sha256_file(fp)

    _walk(scene_xml)
    return out


def _localize_external_mjcf_deps(xml_path: Path, dst_root: Path, ext_dir: Path) -> None:
    """Copy any out-of-tree MJCF dependencies into `ext_dir` inside the isolated read-only tree
    and rewrite their references (including nested relative includes & assets resolved against
    each relocated XML's ORIGINAL source directory!) so execution NEVER depends on writable
    external paths."""
    dst_root_res = dst_root.resolve()
    visited: set[Path] = set()

    def _walk(edit_xp: Path, orig_base: Path) -> None:
        rp = edit_xp.resolve()
        if rp in visited or not rp.is_file():
            return
        visited.add(rp)
        try:
            tree = ET.parse(rp)
            root = tree.getroot()
        except Exception:
            return
        comp = root.find("compiler")
        assetdir = (comp.get("assetdir") if comp is not None else "") or ""
        meshdir = (comp.get("meshdir") if comp is not None else None) or assetdir
        texturedir = (comp.get("texturedir") if comp is not None else None) or assetdir
        edit_base = rp.parent
        dirty = False

        def _resolve_ref(ref: str, sub: str) -> Path:
            p = Path(ref)
            if p.is_absolute():
                return p
            # Resolve relative to the XML's ORIGINAL source directory first (handles nested
            # relative includes inside relocated external XMLs!), falling back to edit_base.
            for b in (orig_base, edit_base):
                cand = (b / sub / p) if sub else (b / p)
                if cand.exists():
                    return cand
                if (b / p).exists():
                    return b / p
            return (orig_base / sub / p) if sub else (orig_base / p)

        def _relocate(fp: Path, is_xml: bool) -> str | None:
            nonlocal dirty
            fr = fp.resolve()
            if not fr.is_file():
                return None
            if dst_root_res in fr.parents or fr == dst_root_res:
                if is_xml:
                    _walk(fr, fr.parent)
                return None
            ext_dir.mkdir(parents=True, exist_ok=True)
            h = sha256_file(fr)[:12]
            target = ext_dir / f"{h}_{fr.name}"
            if not target.exists():
                shutil.copy2(fr, target)
            dirty = True
            if is_xml:
                # Preserve `fr.parent` as `orig_base` so nested relative includes inside `fr` resolve cleanly!
                _walk(target, fr.parent)
            return os.path.relpath(target, edit_base)

        for inc in root.iter("include"):
            f = inc.get("file")
            if f:
                new_rel = _relocate(_resolve_ref(f, ""), is_xml=True)
                if new_rel is not None:
                    inc.set("file", new_rel)
        for tag, sub in (("mesh", meshdir), ("texture", texturedir), ("hfield", assetdir)):
            for el in root.iter(tag):
                for attr in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                    f = el.get(attr)
                    if f:
                        new_rel = _relocate(_resolve_ref(f, sub), is_xml=False)
                        if new_rel is not None:
                            ref_base = (edit_base / sub) if sub else edit_base
                            el.set(attr, os.path.relpath((edit_base / new_rel).resolve(), ref_base))
        if dirty:
            tree.write(rp, encoding="utf-8", xml_declaration=True)

    _walk(xml_path, xml_path.resolve().parent)
def _hash_tree(root: Path, *, pattern: str = "*") -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob(pattern)):
        if p.is_file():
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def _snapshot_verifier_code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for sub in ("eval", "rsi", "common"):
        d = FROZEN_V2_ROOT / sub
        if d.is_dir():
            for p in sorted(d.glob("*.py")):
                out[f"{sub}/{p.name}"] = sha256_file(p)
    return out


def _extract_real_keyframes(video_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if nf <= 0:
        cap.release()
        return []
    picks = [
        ("real_00_start.jpg", 0),
        ("real_01_q25.jpg", max(0, int(nf * 0.25))),
        ("real_02_mid.jpg", max(0, int(nf * 0.50))),
        ("real_03_end.jpg", max(0, nf - 1)),
    ]
    saved: list[Path] = []
    for name, idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            p = out_dir / name
            cv2.imwrite(str(p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved.append(p)
    cap.release()
    return saved


def _safe_prepare_workdir(work_root: Path, scene_id: str, scene_dir: Path) -> Path:
    if not SCENE_ID_RE.match(scene_id):
        raise ValueError(f"Invalid scene_id: {scene_id!r}")
    root_res = work_root.resolve()
    src_res = scene_dir.resolve()
    work_dir = (root_res / scene_id).resolve()
    if work_dir.parent != root_res:
        raise ValueError(f"work_dir escapes work_root: {work_dir}")
    if work_dir == src_res or src_res in work_dir.parents or work_dir in src_res.parents:
        raise ValueError(f"work_dir overlaps scene_dir: {work_dir} vs {src_res}")
    if work_dir.exists():
        _chmod_rw_tree(work_dir)
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def run_astra_gt_teacher_on_scene(
    scene_id: str,
    scene_dir: Path,
    work_root: Path,
    *,
    keyframe: str | None = None,
    timeout_s: int = 720,
    model: str | None = None,
    reasoning_effort: str = "high",
    vision_override_json: Path | None = None,
    allow_infeasible_diagnose: bool = False,
    enforce_grounding_gate: bool = True,
) -> dict[str, Any]:
    """Run a sandboxed Privileged Ground-Truth MuJoCo Teacher controller."""
    eff_model = (model if model is not None else os.environ.get("REAL2SIM_TEACHER_MODEL", "")).strip() or None
    scene_dir = scene_dir.resolve()
    src_frozen = (scene_dir / "stage3_frozen_scene").resolve()
    src_scene_xml = src_frozen / "scene.xml"
    if not src_scene_xml.is_file():
        raise FileNotFoundError(f"Missing {src_scene_xml}")

    vis_src = vision_override_json.resolve() if vision_override_json is not None else None
    if vis_src is None:
        for cand in (
            scene_dir / "stage4_vision_plan/vision_spec.json",
            scene_dir / "stage4_auto_vision.json",
            scene_dir / "vision_spec.json",
        ):
            if cand.is_file():
                vis_src = cand.resolve()
                break
    if vis_src is None:
        cands = list(scene_dir.rglob("vision_spec.json"))
        vis_src = cands[0].resolve() if cands else None
    if vis_src is None or not vis_src.is_file():
        raise FileNotFoundError(f"Missing vision_spec.json in {scene_dir}")

    # 1. Pre-launch P0-2 feasibility gate + P0-3 task grounding gate!
    feas = inspect_scene_feasibility(src_scene_xml, keyframe=keyframe, settle_s=0.5)
    rs = feas.robot_spec or {}
    eff_kf = rs.get("keyframe_used") or keyframe or "stand"
    if (not feas.feasible_for_teacher) and (not allow_infeasible_diagnose):
        return {
            "scene_id": scene_id, "model": eff_model or "codex-default", "status": "SCENE_BLOCKED_PRE_TEACHER",
            "feasible_for_teacher": False, "block_reasons": feas.block_reasons,
            "integrity_ok": True, "independent_pre_strict": False, "independent_legacy": False,
        }

    vis_obj = json.loads(vis_src.read_text(encoding="utf-8"))
    groundings = ground_task_evidenced(
        src_scene_xml,
        vis_obj,
        robot_body_ids=rs.get("robot_body_ids", []),
        keyframe=eff_kf,
        expected_scene_sha256=vis_obj.get("scene_sha256"),
        expected_camera_pose_sha256=vis_obj.get("camera_pose_sha256"),
    )
    grounding_ok = bool(groundings) and all(g.status == "BOUND_OK" for g in groundings)
    if enforce_grounding_gate and (not grounding_ok) and (not allow_infeasible_diagnose):
        return {
            "scene_id": scene_id, "model": eff_model or "codex-default", "status": "TASK_GROUNDING_BLOCKED_PRE_TEACHER",
            "feasible_for_teacher": feas.feasible_for_teacher,
            "grounding_results": [g.__dict__ for g in groundings],
            "integrity_ok": True, "independent_pre_strict": False, "independent_legacy": False,
        }

    # 2. Hash ALL trusted sources (tree + recursive external MJCF deps) & verifier code BEFORE Astra,
    # AND create an isolated, self-contained, read-only trusted snapshot OUTSIDE work_dir so
    # neither src_scene_xml nor any external MJCF dep is writable during Astra's run!
    src_frozen_hashes_before = _hash_tree(src_frozen)
    src_mjcf_deps_before = _collect_mjcf_dependencies(src_scene_xml)
    verifier_hashes_before = _snapshot_verifier_code_hashes()
    vis_sha_before = sha256_file(vis_src)

    trusted_snap_root = Path(tempfile.mkdtemp(prefix=f"v5_trusted_snap_{scene_id}_"))
    indep_dir: Path | None = None
    try:
        trusted_frozen = trusted_snap_root / "frozen_scene"
        trusted_vis = trusted_snap_root / "vision_spec.json"
        shutil.copytree(src_frozen, trusted_frozen, symlinks=False)
        _localize_external_mjcf_deps(trusted_frozen / "scene.xml", trusted_frozen, trusted_frozen / "_localized_ext_deps")
        shutil.copy2(vis_src, trusted_vis)
        _chmod_ro_tree(trusted_snap_root)
        trusted_scene_xml = trusted_frozen / "scene.xml"
        trusted_scene_sha = sha256_file(trusted_scene_xml)
        trusted_snap_hashes_before = _hash_tree(trusted_snap_root)

        work_dir = _safe_prepare_workdir(work_root, scene_id, scene_dir)
        dst_frozen = work_dir / "frozen_scene"
        shutil.copytree(src_frozen, dst_frozen, symlinks=False)
        _localize_external_mjcf_deps(dst_frozen / "scene.xml", dst_frozen, dst_frozen / "_localized_ext_deps")
        scene_xml = dst_frozen / "scene.xml"

        dst_vis = work_dir / "inputs/vision_spec.json"
        dst_vis.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vis_src, dst_vis)

        kf_imgs: list[Path] = []
        real_vid = scene_dir / "source_video.mp4"
        if real_vid.is_file():
            kf_imgs = _extract_real_keyframes(real_vid, work_dir / "inputs/real_frames")

        (work_dir / "inputs/scene_feasibility.json").write_text(
            json.dumps(feas.__dict__, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (work_dir / "inputs/task_grounding.json").write_text(
            json.dumps([g.__dict__ for g in groundings], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _chmod_ro_tree(dst_frozen)
        _chmod_ro_tree(work_dir / "inputs")
        staged_hashes_before = _hash_tree(dst_frozen)

        out_dir = work_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        prompt = f"""你是顶级 MuJoCo 机器人物理控制与 Real2Sim 特权教师（Privileged Ground-Truth Teacher）专家。
当前场景 ID：`{scene_id}`，工作目录：`{work_dir}`。

你的唯一任务：在绝对不修改 `frozen_scene/` 和 `inputs/` 任何文件的前提下，利用完整 MuJoCo Ground Truth（`MjModel` / `MjData` 精确位姿、碰撞几何、关节限位、接触力、雅可比矩阵）编写纯原生电机控制脚本（只允许通过 `data.ctrl[:] = u; mj_step(m, d)` 驱动，严禁瞬移、吸附、焊点、改物理参数），生成 `output/ctrl.npz`，使其通过原版冻结校验器：
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \\
{LOCAL_MUJOCO_PY} -IB {FROZEN_VERIFY_PY} \\
  {scene_xml} {out_dir}/ctrl.npz {out_dir}/verify \\
  --keyframe {eff_kf} --settle-seconds 3.0 --vision-json {dst_vis} --no-render
```

硬性规则：
1. 先检查随附的实拍关键帧（`inputs/real_frames/`）、`inputs/scene_feasibility.json`、`inputs/task_grounding.json`、`inputs/vision_spec.json`。
2. 严禁修改 `frozen_scene/`、`inputs/` 或 `{FROZEN_VERIFY_PY}`（事后会用可信外部源目录独立复验并核对全部递归依赖 SHA-256，任何篡改直接作废）。
3. 务必使用 `{LOCAL_MUJOCO_PY}`（MuJoCo 4.1.0）。你可以只读参考 `{PKG_ROOT / "scene/embodiment_and_feasibility.py"}` 与 `{FROZEN_V2_ROOT / "control"}`。
4. `ctrl.npz` 必须保存 `ctrl`（shape `(T, m.nu)` float64）和 `dt`（float），纯开环从 `{eff_kf}` 回放满足 `strict_rsi_gate_pass == True`（`max_penetration_mm <= 5.0`, `3.0s settle <= 3.0mm`, `final_robot_contact_count == 0`, 目标真实到达且容器任务进入内部，G1 全程站稳 `pelvis_drop_mm <= 30mm`）。
5. 若发现场景或 `vision_spec.json` 物理不可解，绝不作弊凑数，用精确 MuJoCo 测量实事求是报告原因。
6. 最后务必写出 `{out_dir}/astra_teacher_verdict.json`（含 `scene_id`, `status`, `ctrl_npz`, `max_penetration_mm`, `max_settle_drift_3s_mm`, `strict_rsi_gate_pass`, `strict_rsi_gate_fail_reasons`, `target_body_used`, `scene_or_target_bugs_found`, `control_techniques_used`, `summary`）。
"""

        cmd = ["codex", "exec"]
        if eff_model:
            cmd.extend(["-m", eff_model])
        cmd.extend([
            "--skip-git-repo-check",
            "-s", "workspace-write",
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-c", 'approval_policy="never"',
        ])
        for img in kf_imgs[:3]:
            cmd.extend(["-i", str(img)])
        cmd.extend(["-o", str(out_dir / "astra_final_msg.md"), prompt])

        env = dict(os.environ)
        env.update({
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
        })

        t0 = time.monotonic()
        rc = 124
        try:
            with (out_dir / "astra_stdout.log").open("wb") as so, (out_dir / "astra_stderr.log").open("wb") as se:
                p = subprocess.run(cmd, cwd=str(work_dir), env=env, stdout=so, stderr=se, timeout=timeout_s, check=False)
                rc = int(p.returncode)
        except subprocess.TimeoutExpired:
            rc = 124
        except OSError as exc:
            rc = 127
            (out_dir / "astra_stderr.log").write_text(f"launch_oserror:{exc}\n", encoding="utf-8")
        wall_s = round(time.monotonic() - t0, 2)

        # 3. Tamper-proof independent verification in a FRESH temp dir OUTSIDE work_dir against
        # the READ-ONLY localized trusted snapshot (execution-time non-writable AND SHA-checked)!
        ctrl_npz = out_dir / "ctrl.npz"
        ctrl_sha = sha256_file(ctrl_npz) if (ctrl_npz.is_file() and not ctrl_npz.is_symlink()) else None
        indep_verify: dict[str, Any] | None = None
        indep_rc: int | None = None
        indep_error: str | None = None
        indep_dir = Path(tempfile.mkdtemp(prefix=f"v5_indep_verify_{scene_id}_"))
        pre_verify_integrity = (
            _hash_tree(src_frozen) == src_frozen_hashes_before
            and _collect_mjcf_dependencies(src_scene_xml) == src_mjcf_deps_before
            and _hash_tree(trusted_snap_root) == trusted_snap_hashes_before
            and _hash_tree(dst_frozen) == staged_hashes_before
            and _snapshot_verifier_code_hashes() == verifier_hashes_before
            and sha256_file(vis_src) == vis_sha_before
        )
        if pre_verify_integrity and ctrl_sha is not None:
            vcmd = [
                str(LOCAL_MUJOCO_PY), "-IB", str(FROZEN_VERIFY_PY),
                str(trusted_scene_xml), str(ctrl_npz), str(indep_dir),
                "--keyframe", str(eff_kf),
                "--settle-seconds", "3.0",
                "--vision-json", str(trusted_vis),
                "--no-render",
            ]
            try:
                vr = subprocess.run(vcmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300, check=False)
                indep_rc = int(vr.returncode)
                (out_dir / "trusted_indep_verify.log").write_bytes(vr.stdout or b"")
                vr_p = indep_dir / "verify_report.json"
                if indep_rc == 0 and vr_p.is_file() and not vr_p.is_symlink():
                    cand = json.loads(vr_p.read_text(encoding="utf-8"))
                    if (
                        isinstance(cand, dict)
                        and cand.get("scene_sha256") == trusted_scene_sha
                        and cand.get("ctrl_sha256") == ctrl_sha
                    ):
                        indep_verify = cand
                        shutil.copy2(vr_p, out_dir / "trusted_indep_verify_report.json")
                    else:
                        indep_error = "verify_report_sha_mismatch"
                elif indep_rc != 0:
                    indep_error = f"verify_nonzero_rc({indep_rc})"
                else:
                    indep_error = "verify_report_missing"
            except subprocess.TimeoutExpired:
                indep_rc = 124
                indep_error = "independent_verify_timeout"
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                indep_error = f"independent_verify_exception:{type(exc).__name__}:{exc}"

        # 4. Re-verify ALL hashes BEFORE tearing down read-only trusted snapshot!
        integrity_ok = (
            _hash_tree(src_frozen) == src_frozen_hashes_before
            and _collect_mjcf_dependencies(src_scene_xml) == src_mjcf_deps_before
            and _hash_tree(trusted_snap_root) == trusted_snap_hashes_before
            and _hash_tree(dst_frozen) == staged_hashes_before
            and _snapshot_verifier_code_hashes() == verifier_hashes_before
            and sha256_file(vis_src) == vis_sha_before
            and (ctrl_sha is None or (ctrl_npz.is_file() and sha256_file(ctrl_npz) == ctrl_sha))
        )
    finally:
        if indep_dir is not None:
            shutil.rmtree(indep_dir, ignore_errors=True)
        _chmod_rw_tree(trusted_snap_root)
        shutil.rmtree(trusted_snap_root, ignore_errors=True)

    verdict_p = out_dir / "astra_teacher_verdict.json"
    astra_verdict = None
    if verdict_p.is_file():
        try:
            astra_verdict = json.loads(verdict_p.read_text(encoding="utf-8"))
        except Exception:
            astra_verdict = None

    pre_ok = bool(integrity_ok and indep_verify is not None and indep_verify.get("strict_rsi_gate_pass") is True)
    leg_ok = bool(integrity_ok and indep_verify is not None and indep_verify.get("overall_physics_and_task_pass") is True)

    result = {
        "scene_id": scene_id,
        "model": eff_model or "codex-default",
        "astra_rc": rc,
        "indep_verify_rc": indep_rc,
        "indep_verify_error": indep_error,
        "wall_s": wall_s,
        "integrity_ok": integrity_ok,
        "ctrl_npz": str(ctrl_npz) if ctrl_sha is not None else None,
        "ctrl_sha256": ctrl_sha,
        "independent_pre_strict": pre_ok,
        "independent_legacy": leg_ok,
        "independent_pen_mm": indep_verify.get("max_penetration_mm") if indep_verify else None,
        "independent_drift_mm": indep_verify.get("max_settle_drift_3s_mm") if indep_verify else None,
        "independent_fail_reasons": indep_verify.get("strict_rsi_gate_fail_reasons") if indep_verify else None,
        "astra_verdict": astra_verdict,
    }
    (out_dir / "harness_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Astra Privileged Ground-Truth Teacher on a Real2Sim scene")
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--scene-dir", required=True, type=Path)
    ap.add_argument("--work-root", default=Path(tempfile.gettempdir()) / "real2sim_astra_ctrl", type=Path)
    ap.add_argument("--keyframe", default=None)
    ap.add_argument("--timeout-s", type=int, default=720)
    ap.add_argument("--model", default=None, help="Optional Codex model override (defaults to REAL2SIM_TEACHER_MODEL or configured codex profile)")
    ap.add_argument("--vision-override", type=Path, default=None)
    ap.add_argument("--allow-infeasible-diagnose", action="store_true")
    ap.add_argument("--skip-grounding-gate", action="store_true")
    args = ap.parse_args()
    res = run_astra_gt_teacher_on_scene(
        args.scene_id,
        args.scene_dir,
        args.work_root,
        keyframe=args.keyframe,
        timeout_s=args.timeout_s,
        model=args.model,
        vision_override_json=args.vision_override,
        allow_infeasible_diagnose=args.allow_infeasible_diagnose,
        enforce_grounding_gate=not args.skip_grounding_gate,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
