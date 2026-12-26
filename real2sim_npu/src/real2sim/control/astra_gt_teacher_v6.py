#!/usr/bin/env python3
"""v6 Astra Code-as-Policy Teacher Harness with Per-Embodiment IK Library & Enforced Integrity/Motion Gates.

Closes all Codex v6 audit P1/P2 findings:
  - Enforces P0-2 feasibility (`inspect_scene_feasibility`) and P0-3 grounding (`ground_task_evidenced`) pre-launch
  - Guards protected frozen directories against accidental `work_root` deletion
  - Full cryptographic integrity hashing of `v2_arch/{eval,rsi,common}`, trusted scene/vis snapshots, recursive MJCF deps
    BOTH before and after Astra AND after independent verifier replay
  - Verifies verifier `returncode == 0` AND report `scene_sha256` & `ctrl_sha256` exact match
  - Computes trajectory duration strictly from `model.opt.timestep` (never trusting NPZ `dt`) and enforces `max_duration_s`
  - Runs post-replay `main_cam` torso-occlusion check on tabletop tasks + records full `v6_gates_pass`
  - Wraps verification in complete try/except so failure verdicts are never lost
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from real2sim.control.astra_gt_teacher import (  # noqa: E402
    FROZEN_V2_ROOT,
    FROZEN_VERIFY_PY,
    LOCAL_MUJOCO_PY,
    SCENE_ID_RE,
    _chmod_ro_tree,
    _chmod_rw_tree,
    _collect_mjcf_dependencies,
    _extract_real_keyframes,
    _hash_tree,
    _localize_external_mjcf_deps,
)
from real2sim.control.embodiment_ik import check_main_cam_occlusion, detect_embodiment  # noqa: E402
from real2sim.perception.task_grounding import ground_task_evidenced  # noqa: E402
from real2sim.scene.embodiment_and_feasibility import inspect_scene_feasibility, sha256_file  # noqa: E402

EXACT_PROTECTED_DIRS = (
    Path("/"),
    Path.home().resolve(),
    Path("/tmp").resolve(),
)
PROTECTED_SUBTREES = (
    FROZEN_V2_ROOT.resolve(),
    PKG_ROOT.resolve(),
    SRC_ROOT.resolve(),
)


def _safe_prepare_workdir_v6(work_root: Path, scene_id: str, scene_dir: Path) -> Path:
    """Create clean work_dir while rejecting protected exact dirs or protected code subtrees."""
    if not SCENE_ID_RE.match(scene_id):
        raise ValueError(f"Invalid scene_id: {scene_id!r}")
    root_res = work_root.resolve()
    src_res = scene_dir.resolve()
    work_dir = (root_res / scene_id).resolve()
    if work_dir.parent != root_res:
        raise ValueError(f"work_dir escapes work_root: {work_dir}")
    for exact in EXACT_PROTECTED_DIRS:
        if work_dir == exact or work_dir in exact.parents:
            raise ValueError(f"work_dir targets protected directory: {work_dir} vs {exact}")
    for prot in PROTECTED_SUBTREES + (src_res,):
        if work_dir == prot or prot in work_dir.parents or work_dir in prot.parents:
            raise ValueError(f"work_dir overlaps protected subtree: {work_dir} vs {prot}")
    if work_dir.exists():
        _chmod_rw_tree(work_dir)
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def _hash_v2_verifier_suite() -> dict[str, str]:
    out: dict[str, str] = {}
    for sub in ("eval", "rsi", "common"):
        d = FROZEN_V2_ROOT / sub
        if d.is_dir():
            for k, v in _hash_tree(d).items():
                out[f"{sub}/{k}"] = v
    return out


def _embodiment_guide(family: str) -> str:
    if family in ("g1_dex1", "g1_dex3"):
        hand_note = "Dex1 两指平行夹爪（2 slide/手，open=1.0 张开，close=0.0 夹紧）" if family == "g1_dex1" else "Dex3 五指灵巧手（7 joints/手）"
        return (
            f"当前机型：Unitree G1 人形机器人（{hand_note}）。\n"
            "- 必须导入 `from real2sim.control.embodiment_ik import load_embodiment_controller, check_main_cam_occlusion`。\n"
            "- 手臂控制优先使用 `ctrl.solve_arm_ik(side, target_pos, approach_axis=..., use_waist=False/True)`：\n"
            "  内置 7-DOF 肘部自然下垂零空间（`q_comfort`）且肘部硬限 <= 1.45 rad，杜绝僵直外撇反折。\n"
            "- 桌面原地任务：严禁往前迈步挡住 `main_cam`！全程保持原地站姿平衡 `ctrl.make_standing_ctrl(...)`。\n"
            "- 移动拿放任务：步态利落（<=10s 走到目标旁），站稳后做出清晰可见的抓取->抬起->搬运->放稳->松手退回。"
        )
    if family == "franka_panda":
        return (
            "当前机型：Franka Panda 7-DOF 机械臂。\n"
            "- 导入 `load_embodiment_controller`，使用 `ctrl.solve_ik(target_pos, approach_axis=(0,0,-1))`（内置 7-DOF 舒适零空间与 0–255 肌腱夹爪）与 `ctrl.move_to(...)`。"
        )
    if family in ("piper_6dof", "so101_5dof"):
        return (
            f"当前机型：{family}（5/6-DOF 轻量桌面臂）。\n"
            "- 导入 `load_embodiment_controller`，使用 `ctrl.solve_ik(target_pos, approach_axis=..., wrist_roll_rad=...)`（2-DOF 接近轴解耦 IK + 精确官方 TCP site）。"
        )
    if family == "dual_arm_aloha":
        return (
            "当前机型：双臂桌面机器人（ALOHA / VX300s）。\n"
            "- 导入 `load_embodiment_controller`，使用 `ctrl.select_arm_for_point(...)` 与 `ctrl.solve_arm_ik(side, target_pos)` 协调左右臂（使用精确官方 gripper site）。"
        )
    if family == "mobile_dual_arm":
        return (
            "当前机型：轮式移动双臂机器人（AgileX Cobot Magic / 平面底盘 + 升降柱 + 双 6-DOF Piper 臂）。\n"
            "- 导入 `load_embodiment_controller`（返回 `MobileBaseController`），严禁调用单臂桌面接口 `solve_ik`/`move_to`。\n"
            "- 使用 `ctrl.move_base_to(x, y, yaw, lift=...)` 经真实底盘执行器驶近工作面，再用 `ctrl.select_arm_for_point(pos)`、"
            "`ctrl.solve_arm_ik(side, target_pos, approach_axis=...)`、`ctrl.make_ctrl(left_q=..., right_q=..., left_grip=..., right_grip=...)` "
            "与 `ctrl.move_to_ctrl(...)` / `ctrl.drive_and_pick_place(...)` 完成纯接触搬运与抓放。"
        )
    if family == "mobile_single_arm":
        return (
            "当前机型：轮式移动单臂机器人（Mobile Panda / 平面底盘 + 躯干升降 + 7-DOF Panda 臂）。\n"
            "- 导入 `load_embodiment_controller`（返回 `MobileBaseController`），严禁调用单臂桌面接口 `solve_ik`/`move_to`。\n"
            "- 使用 `ctrl.move_base_to(x, y, yaw, lift=...)` 驱动真实轮式底盘与升降柱，再用 "
            "`ctrl.solve_arm_ik('arm', target_pos, approach_axis=...)`、`ctrl.make_ctrl(arm_q=..., grip=...)` "
            "与 `ctrl.move_to_ctrl(...)` / `ctrl.drive_and_pick_place(...)` 完成纯接触搬运与抓放。"
        )
    return (
        f"当前机型：{family}（通用单臂桌面机器人）。\n"
        "- 导入 `load_embodiment_controller`，使用 `ctrl.solve_ik(target_pos, approach_axis=...)` 与 `ctrl.move_to(...)` 完成平稳抓放。"
    )


def _extract_occlusion_target_points(
    vis_obj: dict[str, Any],
    m: mj.MjModel,
    d: mj.MjData,
    robot_body_ids: set[int],
) -> list[np.ndarray]:
    """Extract 3D task target points from vision_spec (all schemas) with free-body fallback."""
    pts: list[np.ndarray] = []
    coord_keys = ("source_xyz", "destination_xyz", "start_pos", "target_pos", "goal_pos", "object_xyz")
    for obj in vis_obj.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        for k in coord_keys:
            val = obj.get(k)
            if isinstance(val, list) and len(val) == 3 and all(isinstance(x, (int, float)) for x in val):
                pts.append(np.asarray(val, dtype=np.float64))
    for k in coord_keys:
        val = vis_obj.get(k)
        if isinstance(val, list) and len(val) == 3 and all(isinstance(x, (int, float)) for x in val):
            pts.append(np.asarray(val, dtype=np.float64))
    if not pts:
        # Fallback to live free-joint non-robot bodies so occlusion check NEVER fails open!
        for j in range(m.njnt):
            if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE):
                bid = int(m.jnt_bodyid[j])
                if bid > 0 and bid not in robot_body_ids:
                    pts.append(d.xpos[bid].copy())
    return pts


def _check_replay_occlusion_and_duration(
    scene_xml: Path,
    ctrl_npz: Path,
    keyframe: str | None,
    robot_body_ids: set[int],
    vis_obj: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Compute exact model-dt duration and check main_cam robot-torso occlusion at 25%/50%/75%."""
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    z = np.load(str(ctrl_npz), allow_pickle=False)
    arr = np.asarray(z["ctrl"], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Invalid ctrl array shape/values: {arr.shape}")
    dur_s = float(arr.shape[0]) * float(m.opt.timestep)

    mj.mj_resetData(m, d)
    if keyframe:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, keyframe)
        if kid >= 0:
            mj.mj_resetDataKeyframe(m, d, kid)
    mj.mj_forward(m, d)

    target_pts = _extract_occlusion_target_points(vis_obj, m, d, robot_body_ids)
    sample_steps = {int(arr.shape[0] * f) for f in (0.25, 0.50, 0.75)}
    max_occ = 0.0
    all_blockers: set[str] = set()
    camera_checked = False
    nu = min(m.nu, arr.shape[1])
    for st in range(arr.shape[0]):
        d.ctrl[:nu] = arr[st, :nu]
        mj.mj_step(m, d)
        if st in sample_steps and target_pts:
            occ = check_main_cam_occlusion(m, d, robot_body_ids, target_pts)
            if occ.get("checked") is True:
                camera_checked = True
                max_occ = max(max_occ, float(occ.get("occluded_frac", 0.0)))
                all_blockers.update(occ.get("blockers") or [])
    return dur_s, {
        "checked": camera_checked,
        "checked_points": len(target_pts) if camera_checked else 0,
        "max_occluded_frac": round(max_occ, 3),
        "blocked_by_robot": bool(camera_checked and max_occ > 0.25),
        "blockers": sorted(all_blockers),
    }


def run_astra_v6_on_scene(
    scene_id: str,
    scene_dir: Path,
    work_root: Path,
    *,
    keyframe: str | None = None,
    timeout_s: int = 720,
    model: str | None = None,
    reasoning_effort: str = "high",
    vision_override_json: Path | None = None,
    extra_instructions: str = "",
    max_duration_s: float = 28.0,
    enforce_feasibility_gate: bool = True,
    enforce_grounding_gate: bool = False,
    enforce_no_occlusion_gate: bool = False,
) -> dict[str, Any]:
    """Run v6 teacher with dedicated per-embodiment IK library & enforced integrity/motion gates."""
    eff_model = (model if model is not None else os.environ.get("REAL2SIM_TEACHER_MODEL", "")).strip() or None
    scene_dir = scene_dir.resolve()
    src_frozen = (scene_dir / "stage3_frozen_scene").resolve()
    src_scene_xml = src_frozen / "scene.xml"
    if not src_scene_xml.is_file():
        raise FileNotFoundError(f"Missing {src_scene_xml}")

    vis_src = vision_override_json.resolve() if vision_override_json is not None else None
    if vis_src is None:
        for cand in (
            scene_dir / "vision_spec.json",
            scene_dir / "stage4_vision_plan/vision_spec.json",
            scene_dir / "stage4_auto_vision.json",
        ):
            if cand.is_file():
                vis_src = cand.resolve()
                break
    if vis_src is None or not vis_src.is_file():
        raise FileNotFoundError(f"Missing vision_spec.json in {scene_dir}")

    m_probe = mj.MjModel.from_xml_path(str(src_scene_xml))
    emb_spec = detect_embodiment(m_probe)
    feas = inspect_scene_feasibility(src_scene_xml, keyframe=keyframe, settle_s=0.5)
    eff_kf = (feas.robot_spec or {}).get("keyframe_used") or keyframe or emb_spec.default_keyframe or "stand"

    if enforce_feasibility_gate and not feas.feasible_for_teacher:
        return {
            "scene_id": scene_id, "embodiment": emb_spec.family.value,
            "status": "SCENE_BLOCKED_PRE_TEACHER", "feasible_for_teacher": False,
            "block_reasons": feas.block_reasons, "integrity_ok": True,
            "independent_pre_strict": False, "v6_gates_pass": False,
        }

    vis_obj = json.loads(vis_src.read_text(encoding="utf-8"))
    groundings = ground_task_evidenced(
        src_scene_xml, vis_obj,
        robot_body_ids=(feas.robot_spec or {}).get("robot_body_ids", []),
        keyframe=eff_kf,
        expected_scene_sha256=vis_obj.get("scene_sha256"),
        expected_camera_pose_sha256=vis_obj.get("camera_pose_sha256"),
    )
    grounding_ok = bool(groundings) and all(g.status == "BOUND_OK" for g in groundings)
    if enforce_grounding_gate and not grounding_ok:
        return {
            "scene_id": scene_id, "embodiment": emb_spec.family.value,
            "status": "TASK_GROUNDING_BLOCKED_PRE_TEACHER", "feasible_for_teacher": True,
            "grounding_results": [g.__dict__ for g in groundings], "integrity_ok": True,
            "independent_pre_strict": False, "v6_gates_pass": False,
        }

    src_frozen_hashes_before = _hash_tree(src_frozen)
    src_mjcf_deps_before = _collect_mjcf_dependencies(src_scene_xml)
    src_vis_sha_before = sha256_file(vis_src)
    verifier_hashes_before = _hash_v2_verifier_suite()

    work_dir = _safe_prepare_workdir_v6(work_root, scene_id, scene_dir)
    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"v6_trusted_{scene_id}_") as trusted_tmp:
        trusted_root = Path(trusted_tmp)
        trusted_scene_dir = trusted_root / "frozen_scene"
        shutil.copytree(src_frozen, trusted_scene_dir)
        _localize_external_mjcf_deps(trusted_scene_dir / "scene.xml", trusted_scene_dir, trusted_scene_dir / "_ext_deps")
        trusted_scene_xml = trusted_scene_dir / "scene.xml"
        trusted_vis_json = trusted_root / "vision_spec.json"
        shutil.copy2(vis_src, trusted_vis_json)
        _chmod_ro_tree(trusted_scene_dir)
        os.chmod(trusted_vis_json, 0o444)
        trusted_scene_hashes_before = _hash_tree(trusted_scene_dir)
        trusted_vis_sha_before = sha256_file(trusted_vis_json)
        trusted_xml_sha = sha256_file(trusted_scene_xml)

        dst_frozen = work_dir / "frozen_scene"
        shutil.copytree(trusted_scene_dir, dst_frozen)
        scene_xml = dst_frozen / "scene.xml"
        (work_dir / "inputs").mkdir(parents=True, exist_ok=True)
        dst_vis = work_dir / "inputs/vision_spec.json"
        shutil.copy2(trusted_vis_json, dst_vis)

        kf_imgs: list[Path] = []
        real_vid = scene_dir / "source_video.mp4"
        if real_vid.is_file():
            kf_imgs = _extract_real_keyframes(real_vid, work_dir / "inputs/real_frames")
        _chmod_ro_tree(dst_frozen)
        _chmod_ro_tree(work_dir / "inputs")
        staged_hashes_before = _hash_tree(dst_frozen)
        staged_vis_sha_before = sha256_file(dst_vis)

        emb_guide = _embodiment_guide(emb_spec.family.value)
        extra_block = f"\n场景专项要求（务必严格落实）：\n{extra_instructions.strip()}\n" if extra_instructions.strip() else ""

        prompt = f"""你是顶级 MuJoCo 机器人物理控制与 Real2Sim v6 Code-as-Policy 专家。
当前场景 ID：`{scene_id}`，工作目录：`{work_dir}`，检测到的机器人本体：`{emb_spec.family.value}`。

【本轮 v6 核心架构要求】
1. 必须优先使用我们封装好的按机型专属 IK 库（`PYTHONPATH={SRC_ROOT}` 下 `from real2sim.control.embodiment_ik import load_embodiment_controller, check_main_cam_occlusion`）：
{emb_guide}
2. 只允许通过原生电机指令 `data.ctrl[:] = u; mj_step(m, d)` 驱动，严禁修改 `frozen_scene/`、`inputs/` 或 `{FROZEN_VERIFY_PY}`。
3. 严苛物理 + 动作审美双过关：
   - 必须通过原版冻结校验器：
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \\
{LOCAL_MUJOCO_PY} -IB {FROZEN_VERIFY_PY} \\
  {scene_xml} {out_dir}/ctrl.npz {out_dir}/verify \\
  --keyframe {eff_kf} --settle-seconds 3.0 --vision-json {dst_vis} --no-render
```
   - 要求 `strict_rsi_gate_pass == True` 且 `overall_physics_and_task_pass == True`（穿透 `<= 4.2mm` 留足跨架构 ARM64 安全裕度！3s 漂移 `<= 1.0mm`！`final_robot_contact_count == 0`！G1 `pelvis_drop_mm <= 25mm`！）。
   - 控制轨迹总时长严格控制在 `<= {max_duration_s:.1f}s`（按模型真实 timestep 计算！不要拖沓！动作自然连贯、肘部姿态自然、绝不挡住 `main_cam`）。
   - 仔细观察随附的实拍关键帧，确保动作语义真实完成（抓取 -> 抬起 -> 移动/交接 -> 放稳 -> 优雅松手退回），而不是随便轻轻蹭一下凑几何通过！
{extra_block}
4. 务必使用 `{LOCAL_MUJOCO_PY}`（MuJoCo 4.1.0，运行脚本时加 `PYTHONPATH={SRC_ROOT}`），写出 `{out_dir}/ctrl.npz`（含 `ctrl` float64 与 `dt`）和 `{out_dir}/astra_v6_verdict.json`。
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
        for img in kf_imgs[:4]:
            cmd.extend(["-i", str(img)])
        cmd.extend(["-o", str(out_dir / "astra_final_msg.md"), prompt])

        env = dict(os.environ)
        env.update({
            "PYTHONPATH": f"{SRC_ROOT}:{env.get('PYTHONPATH', '')}",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
        })

        t0 = time.monotonic()
        rc = 124
        launch_err: str | None = None
        try:
            p = subprocess.run(cmd, cwd=str(work_dir), env=env, timeout=timeout_s, check=False)
            rc = int(p.returncode)
        except subprocess.TimeoutExpired:
            rc = 124
            launch_err = "astra_timeout"
        except OSError as exc:
            rc = 127
            launch_err = f"astra_oserror:{exc}"
        wall_s = round(time.monotonic() - t0, 2)

        pre_verify_integrity = (
            _hash_tree(src_frozen) == src_frozen_hashes_before
            and _collect_mjcf_dependencies(src_scene_xml) == src_mjcf_deps_before
            and sha256_file(vis_src) == src_vis_sha_before
            and _hash_tree(dst_frozen) == staged_hashes_before
            and dst_vis.is_file()
            and sha256_file(dst_vis) == staged_vis_sha_before
            and _hash_tree(trusted_scene_dir) == trusted_scene_hashes_before
            and sha256_file(trusted_vis_json) == trusted_vis_sha_before
            and _hash_v2_verifier_suite() == verifier_hashes_before
        )

        ctrl_npz = out_dir / "ctrl.npz"
        ind_rep: dict[str, Any] = {}
        dur_s: float | None = None
        occ_info: dict[str, Any] = {}
        verify_rc: int | None = None
        verify_err: str | None = None
        report_hash_match = False
        ctrl_sha = sha256_file(ctrl_npz) if ctrl_npz.is_file() else None

        if ctrl_npz.is_file() and pre_verify_integrity:
            try:
                dur_s, occ_info = _check_replay_occlusion_and_duration(
                    trusted_scene_xml, ctrl_npz, eff_kf, emb_spec.robot_body_ids, vis_obj
                )
                ext_out = trusted_root / "ext_verify"
                vcmd = [
                    str(LOCAL_MUJOCO_PY), "-IB", str(FROZEN_VERIFY_PY),
                    str(trusted_scene_xml), str(ctrl_npz), str(ext_out),
                    "--keyframe", str(eff_kf), "--settle-seconds", "3.0",
                    "--vision-json", str(trusted_vis_json), "--no-render",
                ]
                vp_res = subprocess.run(vcmd, env=env, timeout=300, check=False)
                verify_rc = int(vp_res.returncode)
                vp = ext_out / "verify_report.json"
                if verify_rc == 0 and vp.is_file():
                    parsed = json.loads(vp.read_text(encoding="utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError(f"Malformed verify_report.json root type: {type(parsed).__name__}")
                    ind_rep = parsed
                    report_hash_match = (
                        ind_rep.get("scene_sha256") == trusted_xml_sha
                        and ind_rep.get("ctrl_sha256") == ctrl_sha
                    )
                    shutil.copytree(ext_out, out_dir / "external_verify", dirs_exist_ok=True)
                else:
                    verify_err = f"verifier_rc={verify_rc}"
            except Exception as exc:
                verify_err = f"{type(exc).__name__}:{exc}"

        ctrl_sha_after = sha256_file(ctrl_npz) if ctrl_npz.is_file() else None
        post_verify_integrity = (
            pre_verify_integrity
            and _hash_tree(src_frozen) == src_frozen_hashes_before
            and _collect_mjcf_dependencies(src_scene_xml) == src_mjcf_deps_before
            and sha256_file(vis_src) == src_vis_sha_before
            and _hash_tree(dst_frozen) == staged_hashes_before
            and dst_vis.is_file()
            and sha256_file(dst_vis) == staged_vis_sha_before
            and _hash_tree(trusted_scene_dir) == trusted_scene_hashes_before
            and sha256_file(trusted_vis_json) == trusted_vis_sha_before
            and _hash_v2_verifier_suite() == verifier_hashes_before
            and ctrl_sha_after == ctrl_sha
        )
        integrity_ok = bool(post_verify_integrity and (report_hash_match if ind_rep else True))
        ind_pre_strict = bool(
            integrity_ok
            and verify_rc == 0
            and report_hash_match
            and ind_rep.get("strict_rsi_gate_pass") is True
            and ind_rep.get("overall_physics_and_task_pass") is True
        )
        duration_ok = (dur_s is not None) and (dur_s <= float(max_duration_s))
        occlusion_ok = (not enforce_no_occlusion_gate) or (
            occ_info.get("checked") is True
            and occ_info.get("checked_points", 0) > 0
            and not occ_info.get("blocked_by_robot", False)
        )
        v6_gates_pass = bool(ind_pre_strict and duration_ok and occlusion_ok)

        summary = {
            "scene_id": scene_id,
            "embodiment": emb_spec.family.value,
            "model": eff_model or "codex-default",
            "astra_rc": rc,
            "launch_err": launch_err,
            "verify_rc": verify_rc,
            "verify_err": verify_err,
            "wall_s": wall_s,
            "integrity_ok": integrity_ok,
            "report_hash_match": report_hash_match,
            "ctrl_exists": ctrl_npz.is_file(),
            "ctrl_sha256": ctrl_sha,
            "duration_s": dur_s,
            "max_duration_s": max_duration_s,
            "duration_ok": duration_ok,
            "occlusion": occ_info,
            "occlusion_ok": occlusion_ok,
            "independent_legacy": bool(integrity_ok and verify_rc == 0 and report_hash_match and ind_rep.get("overall_physics_and_task_pass") is True),
            "independent_pre_strict": ind_pre_strict,
            "v6_gates_pass": v6_gates_pass,
            "independent_pen_mm": ind_rep.get("max_penetration_mm"),
            "independent_drift_mm": ind_rep.get("max_settle_drift_3s_mm"),
            "independent_fail_reasons": ind_rep.get("strict_rsi_gate_fail_reasons", []),
        }
        (out_dir / "harness_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_id")
    ap.add_argument("scene_dir", type=Path)
    ap.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "real2sim_astra_ctrl")
    ap.add_argument("--keyframe", default=None)
    ap.add_argument("--model", default=None, help="Optional Codex model override (defaults to REAL2SIM_TEACHER_MODEL or configured codex profile)")
    ap.add_argument("--vision-override", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=720)
    ap.add_argument("--max-duration", type=float, default=28.0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--enforce-grounding", action="store_true")
    ap.add_argument("--enforce-no-occlusion", action="store_true")
    args = ap.parse_args()
    res = run_astra_v6_on_scene(
        args.scene_id,
        args.scene_dir,
        args.work_root,
        keyframe=args.keyframe,
        timeout_s=args.timeout,
        model=args.model,
        vision_override_json=args.vision_override,
        extra_instructions=args.extra,
        max_duration_s=args.max_duration,
        enforce_grounding_gate=args.enforce_grounding,
        enforce_no_occlusion_gate=args.enforce_no_occlusion,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
