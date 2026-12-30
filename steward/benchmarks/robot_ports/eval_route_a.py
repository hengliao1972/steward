"""Unified spec-driven Route-A visual skill evaluator across all simulator ports.

All simulator-specific details (port script, Python executable, env vars, CLI flags, camera names,
default resolution, task descriptions, semantic spatial frame, and VLM prompt hints) are loaded
from ``steward/ego/specs/simulators/*.json`` and ``steward/ego/specs/embodiments/*.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
STEWARD_ROOT = HERE.parents[1]
SRC_DIR = STEWARD_ROOT / "src"
for _p in (str(HERE), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_libero_route_a import (  # noqa: E402
    DEFAULT_CANN_ROOT,
    DEFAULT_GY_ENV,
    DEFAULT_SAM3_URL,
    DEFAULT_SIDE_PY,
    DEFAULT_SPLITS_JSON,
    _archive_prior_attempt,
    _atomic_write_json,
    _call_deepseek_vision_json,
    _compute_eval_summary_counts,
    _extract_core_tokens,
    _free_port,
    _load_env_file,
    _make_sam_client,
    _needs_tier2_grounding,
    _obj_label_corpus,
    _parse_enum,
    _parse_strict_bool,
    _parse_strict_float,
    _parse_strict_int,
    _read_eval_json,
    _read_eval_json_strict,
    _side_ld_library_path,
    _update_attempt_index,
    _validate_resume_record,
    _vlm_ground_missing_objects,
    _vlm_select_grasp_pose,
    _vlm_verify_holding,
    _vlm_verify_pour,
)
from steward.ego.specs import SimulatorSpec, get_simulator  # noqa: E402

DEFAULT_CGN_SIDECAR = str(Path(__file__).resolve().parent / "cgn_npu_sidecar.py")


def _encode_frames_video(
    frames_dir: Path,
    out_dir: Path,
    fps: float = 8.0,
    min_height: int = 256,
) -> Optional[Path]:
    """Encode side-by-side JPEGs to ``video.mp4`` (fallback ``video.webm``) cleanly."""
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        return None
    import cv2

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        return None
    h, w = first.shape[:2]
    out_h, out_w = h, w
    if min_height > 0 and h < min_height:
        scale = float(min_height) / float(h)
        out_h = int(round(h * scale))
        out_w = int(round(w * scale))
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, fourcc in (("video.webm", "VP80"), ("video.mp4", "mp4v")):
        out_path = out_dir / fname
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (out_w, out_h))
        if not vw.isOpened():
            continue
        try:
            for p in frame_paths:
                img = cv2.imread(str(p))
                if img is not None:
                    if img.shape[0] != out_h or img.shape[1] != out_w:
                        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    vw.write(img)
        finally:
            vw.release()
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
    return None


def _build_port_launch(
    sim_spec: SimulatorSpec,
    *,
    task: str,
    suite: Optional[str],
    variant: int,
    port: int,
    out_dir: Path,
    img_size: int,
    max_steps: int,
    renderer: str,
    npu_card: int,
    side_ld: str,
    save_video: bool,
    frame_dt: float,
    instruction: str,
    split: Optional[str] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build subprocess ``(cmd, env)`` purely from ``sim_spec``."""
    launch = sim_spec.launch or {}
    port_script_rel = sim_spec.port_script or ""
    if not port_script_rel:
        raise ValueError(f"simulator {sim_spec.id!r} missing port_script in specs/simulators/{sim_spec.id}.json")
    port_script = (HERE / port_script_rel).resolve()

    py_env = str(launch.get("python_env_var") or "")
    py_exe = (os.environ.get(py_env) if py_env else "") or str(launch.get("default_python") or sys.executable)

    cmd: List[str] = [py_exe, "-u", str(port_script)]
    if suite and launch.get("suite_flag"):
        cmd.extend([str(launch["suite_flag"]), str(suite)])
    task_flag = str(launch.get("task_flag") or "--task")
    cmd.extend([task_flag, str(task)])
    if launch.get("variant_flag"):
        cmd.extend([str(launch["variant_flag"]), str(variant)])
    split_val = split or launch.get("default_split")
    if split_val and launch.get("split_flag"):
        cmd.extend([str(launch["split_flag"]), str(split_val)])
    if launch.get("max_steps_flag"):
        cmd.extend([str(launch["max_steps_flag"]), str(max_steps)])
    if launch.get("renderer_flag") and renderer:
        cmd.extend([str(launch["renderer_flag"]), str(renderer)])
    if launch.get("frame_dt_flag") and save_video:
        cmd.extend([str(launch["frame_dt_flag"]), str(frame_dt)])
    cmd.extend(["--port", str(port), "--out", str(out_dir)])

    env = os.environ.copy()
    npu_src_dir = HERE.parents[1] / "npu" / "src"
    t4_vendor = HERE.parents[1] / "npu" / "ascendsim" / "common" / "npu_ascriptor_t2" / "build" / "custom_op" / "vendors" / "customize"
    if (t4_vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        v_lib = str(t4_vendor / "op_api" / "lib")
        if v_lib not in side_ld.split(os.pathsep):
            side_ld = f"{v_lib}{os.pathsep}{side_ld}" if side_ld else v_lib
    py_paths = [str(HERE), str(SRC_DIR), str(npu_src_dir), *(str(x) for x in (launch.get("extra_pythonpath") or []))]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ":".join(p for p in py_paths if p),
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "STEWARD_BENCH_RENDERER": renderer,
        "STEWARD_RENDER_REQUESTED": renderer,
        "NPU_DEVICE": str(npu_card),
        "LB_FRAME_DT": str(frame_dt) if save_video else "0",
        "LB_SIDE_PY": DEFAULT_SIDE_PY,
        "LB_SIDE_LD_LIBRARY_PATH": side_ld,
        "ASCEND_RT_VISIBLE_DEVICES": str(npu_card),
        "ASCEND_OPP_PATH": f"{DEFAULT_CANN_ROOT}/opp",
        "ASCEND_AICPU_PATH": DEFAULT_CANN_ROOT,
        "TOOLCHAIN_HOME": f"{DEFAULT_CANN_ROOT}/toolkit",
        "ASCEND_HOME_PATH": DEFAULT_CANN_ROOT,
        "ASCEND_TOOLKIT_HOME": DEFAULT_CANN_ROOT,
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
    })
    if (t4_vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        v_str = str(t4_vendor)
        env.setdefault("STEWARD_NPU_TEX_VENDOR", v_str)
        cur_opp = env.get("ASCEND_CUSTOM_OPP_PATH", "")
        if v_str not in cur_opp.split(os.pathsep):
            env["ASCEND_CUSTOM_OPP_PATH"] = f"{v_str}{os.pathsep}{cur_opp}" if cur_opp else v_str
    if launch.get("env"):
        for k, v in (launch.get("env") or {}).items():
            env[str(k)] = str(v)
    if sim_spec.id == "robotwin":
        env.setdefault("SAPIEN3_NPU_CACHE_DIR", str(out_dir.parent / "_sapien3_cache"))
    ld_preload_cand = str(launch.get("ld_preload_if_exists") or "")
    if ld_preload_cand and Path(ld_preload_cand).is_file():
        env["LD_PRELOAD"] = ld_preload_cand
    xdg_sub = str(launch.get("xdg_runtime_subdir") or "")
    if xdg_sub:
        xdg_dir = out_dir / xdg_sub
        xdg_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(xdg_dir, 0o700)
        except OSError:
            pass
        env["XDG_RUNTIME_DIR"] = str(xdg_dir)
        mesa_dir = out_dir / "mesa_cache"
        mesa_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("MESA_SHADER_CACHE_DIR", str(mesa_dir))
    ld_prefix = [str(p) for p in (launch.get("ld_library_path_prefix") or []) if Path(p).exists()]
    if ld_prefix:
        env["LD_LIBRARY_PATH"] = ":".join(ld_prefix)
    if launch.get("img_env_var"):
        env[str(launch["img_env_var"])] = str(img_size)
    if launch.get("frame_dt_env_var"):
        env[str(launch["frame_dt_env_var"])] = str(frame_dt) if save_video else "0"
    if launch.get("cameras_env_var"):
        cams = [c for c in (sim_spec.available_cameras or (sim_spec.primary_camera, sim_spec.wrist_camera)) if c]
        env[str(launch["cameras_env_var"])] = ",".join(cams)
    if launch.get("lang_env_var") and instruction:
        env[str(launch["lang_env_var"])] = str(instruction)
    env.pop("STEWARD_PROFILE_PATH", None)
    return cmd, env


def _propose_prompts_generic(
    instruction: str,
    rgb: np.ndarray,
    *,
    wrist_rgb: Optional[np.ndarray] = None,
    extra_rgbs: Optional[Dict[str, np.ndarray]] = None,
    hints: Sequence[str] = (),
) -> List[str]:
    hint_block = ("\n" + "\n".join(f"IMPORTANT: {h}" for h in hints)) if hints else ""
    sys_p = (
        "List concise noun phrases for every task-relevant object, container, drawer, button, handle, "
        "wall, knob, or visual goal marker visible or needed for the robot instruction."
        f"{hint_block}\n"
        "ALWAYS output concise ENGLISH noun phrases (even if the task instruction is in Chinese or another language), "
        "because the segmentation model expects English.\n"
        "Do NOT include the robot arm, gripper, or gripper fingers in the prompts.\n"
        "ALWAYS include simple short base nouns as well (e.g. 'cube', 'bin', 'puck', 'bowl', 'drawer', 'button').\n"
        'Output STRICT JSON only: {"prompts": ["phrase1", "phrase2", ...]}'
    )
    imgs: List[Tuple[str, np.ndarray]] = [("primary_view", rgb)]
    if extra_rgbs:
        for ecam, ergb in extra_rgbs.items():
            if ergb is not None:
                imgs.append((f"{ecam}_view", ergb))
    if wrist_rgb is not None:
        imgs.append(("wrist_view", wrist_rgb))
    res = _call_deepseek_vision_json(sys_p, f"Task: {instruction}", imgs, effort_override="off")
    raw = res.get("prompts") or []
    out = [str(x).strip() for x in raw if str(x).strip()]
    return list(dict.fromkeys(out))[:14]


def _build_spatial_frame_note(sim_spec: SimulatorSpec, rt: Any) -> str:
    """Build live coordinate-frame and multi-camera orientation guidance for DeepSeek."""
    parts: List[str] = []
    sf = sim_spec.semantic_frame
    summary = str(getattr(sf, "summary", "") or "").strip()
    frame_line = (
        "COORDINATE FRAME & ORIENTATION: Every object's pos=[x,y,z], top_z, bottom_z in state.objects "
        "is in the robot's current base frame."
    )
    if summary:
        frame_line += f" {summary}"
    frame_line += (
        " Trust 3D pos coordinates (not raw oblique image pixels) to compare left/right, "
        "front/back, near/far, and upper/lower height."
    )
    parts.append(frame_line)

    pri_note = sf.camera_prompt_note(
        getattr(rt, "T_base_cam_cv", None),
        camera_name=str(getattr(rt, "primary_camera", sim_spec.primary_camera)),
        always_include=True,
    )
    if pri_note:
        parts.append(pri_note)

    for ecam, ecap in (getattr(rt, "_last_extra_caps", None) or {}).items():
        if not isinstance(ecap, dict):
            continue
        enote = sf.camera_prompt_note(
            ecap.get("T_base_cam_cv"),
            camera_name=str(ecam),
            always_include=True,
        )
        if enote:
            parts.append(enote)

    if getattr(rt, "last_wrist_som_rgb", None) is not None:
        parts.append(
            "Note: wrist_view_som is mounted on the moving gripper and rotates with the wrist; "
            "use it for close-up identification only, never assume raw wrist screen directions equal base-frame left/right."
        )

    if bool(getattr(getattr(rt, "embodiment", None), "mobile_base", False)):
        parts.append(
            "Mobile base orientation: shoulder cameras and state.objects[*].pos rotate WITH the mobile base. "
            "move_base(dx_m, dy_m, dyaw_deg) moves in the CURRENT base frame (+dx forward along +X, +dy left along +Y, "
            "+dyaw_deg>0 turns CCW/left, <0 turns CW/right). Check state.base_offset_from_start "
            "{fwd_m, left_m, dyaw_deg} to track cumulative heading/displacement from start."
        )
    return "\n".join(parts)


def _choose_skill_generic(
    instruction: str,
    som_rgb: np.ndarray,
    crop_grid_rgb: Optional[np.ndarray],
    state: dict,
    history: List[dict],
    calls_left: int,
    *,
    wrist_som_rgb: Optional[np.ndarray] = None,
    extra_som_rgbs: Optional[Dict[str, np.ndarray]] = None,
    mobile_base: bool = False,
    bimanual: bool = False,
    sim_hints: Sequence[str] = (),
    semantic_note: str = "",
) -> dict:
    extra_lines: List[str] = []
    if sim_hints:
        extra_lines.extend(sim_hints)
    if semantic_note:
        extra_lines.append(semantic_note)
    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
    mobile_skills = (
        "- approach: {\"target_id\": INT}  (2D collision-free docking and +X alignment in front of target)\n"
        "- move_base: {\"dx_m\": FLOAT, \"dy_m\": FLOAT, \"dyaw_deg\": FLOAT}  "
        "(move mobile base locally: +dx forward, +dy left, +dyaw CCW)\n"
        "- look_around: {\"prompts\": [\"phrase\", ...] (optional; prompts must be concise English noun phrases)}  "
        "(rotate 4x90deg to scan the room, build 2D obstacle map, and populate room_memory)\n"
        "- navigate_to_viewpoint: {\"target_id\": INT | \"landmark\": STR | \"x_m\": FLOAT, \"y_m\": FLOAT, \"yaw_deg\": FLOAT (optional)}  "
        "(navigate collision-free via 2D A* detour to a target, remembered landmark, or base-frame pose)\n"
        if mobile_base
        else ""
    )
    bimanual_skills = (
        "- place_at: {\"x_m\": FLOAT, \"y_m\": FLOAT, \"yaw_deg\": FLOAT (optional), \"align_axis\": \"match_dest\"|\"front\"|\"back\"|\"left\"|\"right\"|\"keep\" (optional), \"arm\": \"left\"|\"right\" (optional)}  "
        "(place held object onto an open tabletop coordinate [x_m, y_m] in base frame; use state.table_center_xy for central shared-zone staging/handover)\n"
        "- move_held: {\"dx_m\": FLOAT, \"dy_m\": FLOAT, \"dz_m\": FLOAT, \"roll_deg\": FLOAT, \"pitch_deg\": FLOAT, \"yaw_deg\": FLOAT, \"upright\": BOOL, \"align_normal\": \"up\"|\"front\" (optional), \"arm\": \"left\"|\"right\" (optional)}  "
        "(lift, translate, rotate, flip surface normal, or stand upright the held object; set upright=true to stand a horizontally-grasped object upright)\n"
        "- shake: {\"axis\": \"horizontal\"|\"vertical\", \"amplitude_m\": FLOAT, \"cycles\": INT, \"arm\": \"left\"|\"right\" (optional)}  "
        "(oscillate the held object back and forth)\n"
        "- bimanual_pick: {\"left_target_id\": INT, \"right_target_id\": INT, \"lift_dz_m\": FLOAT (optional, default 0.14)}  "
        "(grasp both sides/handles of a shared object or two objects simultaneously with paired symmetric grasps, synchronized close, 2.5cm test-lift check, and coordinated lift)\n"
        "- dual_arm_move: {\"dx_m\": FLOAT, \"dy_m\": FLOAT, \"dz_m\": FLOAT, \"inward_y_m\": FLOAT (optional)}  "
        "(translate both arms simultaneously in base frame; positive inward_y_m converges left/right symmetrically toward centerline, e.g. lifting a two-handled object or both held objects)\n"
        "- use_arm: {\"arm\": \"left\"|\"right\"}  (switch active arm and matching wrist camera; left=+Y, right=-Y)\n"
        "- retract_home: {\"arm\": \"left\"|\"right\" (optional)}  (retract an arm safely home to clear workspace/camera)\n"
        if bimanual
        else ""
    )
    pick_sig = (
        "- pick: {\"target_id\": INT, \"arm\": \"left\"|\"right\" (optional), \"lift\": BOOL (optional, default true; set false when grabbing the first handle of a two-handled object)}  (grasp a movable object)\n"
        if bimanual
        else "- pick: {\"target_id\": INT}  (grasp a movable object)\n"
    )
    place_sig = (
        "- place: {\"dest_id\": INT, \"mode\": \"on\"|\"into\"|\"at\"|\"front\"|\"back\"|\"left\"|\"right\", \"yaw_deg\": FLOAT (optional), \"align_axis\": \"match_dest\"|\"front\"|\"back\"|\"left\"|\"right\"|\"keep\" (optional), \"arm\": \"left\"|\"right\" (optional)}\n"
        if bimanual
        else "- place: {\"dest_id\": INT, \"mode\": \"on\"|\"into\"|\"at\"|\"front\"|\"back\"|\"left\"|\"right\", \"yaw_deg\": FLOAT (optional), \"align_axis\": \"match_dest\"|\"front\"|\"back\"|\"left\"|\"right\"|\"keep\" (optional)}\n"
    )
    reach_sig = (
        "- reach: {\"target_id\": INT, \"arm\": \"left\"|\"right\" (optional)}  (move TCP directly to a target object or visual goal marker without grasping)\n"
        if bimanual
        else "- reach: {\"target_id\": INT}  (move TCP directly to a target object or visual goal marker without grasping)\n"
    )
    press_sig = (
        "- press: {\"target_id\": INT, \"direction\": \"down\"|\"push\"|\"auto\", \"arm\": \"left\"|\"right\" (optional)}  "
        "(press a button/handle down vertically or push horizontally)\n"
        if bimanual
        else "- press: {\"target_id\": INT, \"direction\": \"down\"|\"push\"|\"auto\"}  "
        "(press a button/handle down vertically or push horizontally)\n"
    )
    if mobile_base:
        extra_lines.append(
            "Check state.base_offset_from_start (fwd_m, left_m): when an instruction refers to a relative side "
            "('left'/'right'), remember that shifting the base left moves the original left target toward the "
            "center/right of the camera view — do not keep chasing newly revealed objects further past your original target."
        )
        extra_lines.append(
            "If the target object or destination surface is NOT visible in any of the attached camera views "
            "(e.g. at another counter behind or beside you), use move_base(dyaw_deg=90 or -90) to rotate and scan "
            "the room instead of placing on the wrong surface."
        )
        extra_block = "\n" + "\n".join(extra_lines)
    sys_p = (
        "You control a tabletop robot arm using ONLY high-level visual skills.\n"
        "Inspect ALL attached images: primary_som (full scene view), any extra camera *_som views, "
        "wrist_view_som (close-up eye-in-hand view sharing the exact same [id] labels when present), and zoomed_object_crops. "
        "SoM overlays draw compact [id] pills; look up each [id]'s full label in state.objects and zoomed_object_crops."
        f"{extra_block}\n"
        "Do NOT output coordinates, waypoints, or raw actions.\n"
        'Reply with STRICT JSON only: {"skill": "...", "params": {...}}\n'
        "Allowed skills:\n"
        f"{pick_sig}"
        f"{place_sig}"
        "  ('on'=on top of surface; 'into'=inside container/cavity; 'at'=release directly at a floating 3D marker)\n"
        "- pour: {\"dest_id\": INT}  (while holding a container like a bowl/cup/pitcher, tilt it over dest_id to pour out its contents into dest_id while keeping hold of the container; includes visual before/after verification)\n"
        f"{reach_sig}"
        f"{press_sig}"
        "- push_to: {\"target_id\": INT, \"dest_id\": INT}  (push an object horizontally toward a destination)\n"
        "- open: {\"target_id\": INT}  (pull open a closed drawer/door handle)\n"
        "- close: {\"target_id\": INT}  (push closed an open drawer/door/window)\n"
        "- turn_on: {\"target_id\": INT} / turn_off: {\"target_id\": INT}  (rotate dials/faucets/knobs/locks; turn_on rotates on/up/unlock, turn_off rotates off/down/lock)\n"
        f"{bimanual_skills}"
        f"{mobile_skills}"
        "- observe: {\"prompts\": [\"phrase\", ...]}  (only if a needed object is missing from the image; prompts must be concise English noun phrases)\n"
        "- inspect: {\"target_id\": INT, \"prompts\": [...]} or {\"point_1000\": [u, v], \"prompts\": [...]}  "
        "(fly wrist camera close above a region to inspect details; max 2 per episode)\n"
        "NOTE: The environment auto-terminates immediately upon success; do NOT call done unless you have visually verified every goal requirement is satisfied.\n"
        "- done: {\"reason\": \"...\"}\n"
        "NEVER call 'done' just because a skill returned ok=True: first visually verify the goal is FULLY achieved "
        "in the latest images (e.g., door/drawer fully opened ~90deg or closed completely flush, object cleanly inside "
        "the target receptacle, lever depressed or appliance activated). If a door/drawer is only partially open/closed "
        "or a press missed, continue acting instead of calling 'done'.\n"
        "Choose the skill matching the task verb directly. ALWAYS pick target_id/dest_id strictly from the CURRENT state.objects list (never reuse stale IDs from recent_history). "
        "If a previous skill call had no visible effect, inspect or target a different candidate object instead of repeating the same target_id. "
        "Check state.progress when present: if no_progress_warning is set (confirmed repeated loop/stall), do NOT repeat the failing action — switch arm or try a different strategy; "
        "if transfer.status=='staged_candidate' (single unconfirmed placement), switch to expected_receiver_arm only if the task requires cross-arm handover."
    )
    user_text = json.dumps(
        {
            "task": instruction,
            "calls_left": calls_left,
            "state": state,
            "recent_history": history[-6:],
        },
        ensure_ascii=False,
    )
    imgs: List[Tuple[str, np.ndarray]] = [("primary_som", som_rgb)]
    if extra_som_rgbs:
        for ecam, esom in extra_som_rgbs.items():
            if esom is not None:
                imgs.append((f"{ecam}_som", esom))
    if wrist_som_rgb is not None:
        imgs.append(("wrist_view_som", wrist_som_rgb))
    if crop_grid_rgb is not None:
        imgs.append(("zoomed_object_crops", crop_grid_rgb))
    res = _call_deepseek_vision_json(sys_p, user_text, imgs)
    skill = str(res.get("skill") or "observe").strip()
    params = dict(res.get("params") or {})
    return {"skill": skill, "params": params}


def _check_http_ready(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _spawn_cgn_sidecar(npu_card: int, out_dir: Path, side_ld: str) -> Tuple[subprocess.Popen, str]:
    port = _free_port()
    log_path = out_dir / f"cgn_sidecar_npu_{npu_card}.log"
    ports_dir = str(Path(__file__).resolve().parent)
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ports_dir,
        "LD_LIBRARY_PATH": side_ld,
        "ASCEND_RT_VISIBLE_DEVICES": str(npu_card),
        "ASCEND_OPP_PATH": f"{DEFAULT_CANN_ROOT}/opp",
        "ASCEND_AICPU_PATH": DEFAULT_CANN_ROOT,
        "TOOLCHAIN_HOME": f"{DEFAULT_CANN_ROOT}/toolkit",
        "ASCEND_HOME_PATH": DEFAULT_CANN_ROOT,
        "ASCEND_TOOLKIT_HOME": DEFAULT_CANN_ROOT,
    })
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [DEFAULT_SIDE_PY, "-u", DEFAULT_CGN_SIDECAR, "--device", "npu:0", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ports_dir,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"cgn_sidecar exited {proc.returncode}: " + log_path.read_text(errors="ignore")[-400:])
        if _check_http_ready(f"{url}/health", timeout=2.0):
            print(f"[cgn] ready at {url} on NPU {npu_card}", flush=True)
            return proc, url
        time.sleep(1.0)
    proc.terminate()
    raise RuntimeError(f"cgn_sidecar start timeout on NPU {npu_card}")


def _view_counts_tag(objects: Sequence[dict], wrist_cam: Optional[str]) -> str:
    n_dual = sum(1 for o in objects if len(o.get("views") or ()) >= 2)
    n_wri = sum(1 for o in objects if wrist_cam and (o.get("views") or []) == [wrist_cam])
    return f"({n_dual} dual, {n_wri} wrist-only)"


def _preflight_robotwin_assets(
    tasks: Sequence[str],
    robotwin_root: Path,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Filter RoboTwin tasks requiring uninstalled ``assets/objects/`` cleanly."""
    objects_dir = robotwin_root / "assets" / "objects"
    if objects_dir.is_dir() and any(objects_dir.iterdir()):
        return list(tasks), []
    envs_dir = robotwin_root / "envs"
    markers = (
        "create_actor",
        "create_urdf_obj",
        "rand_create_actor",
        "rand_create_urdf_obj",
        "create_sapien_urdf_obj",
        "assets/objects",
    )
    runnable: List[str] = []
    skipped: List[Dict[str, str]] = []
    for t in tasks:
        ep = envs_dir / f"{t}.py"
        if not ep.is_file():
            skipped.append({"task": t, "reason": f"missing_env_file: {ep}"})
            continue
        txt = ep.read_text(encoding="utf-8")
        if any(m in txt for m in markers):
            skipped.append({"task": t, "reason": "missing_assets_objects_dir"})
        else:
            runnable.append(t)
    return runnable, skipped


def _load_split_tasks(sim_spec: SimulatorSpec, split: str) -> List[str]:
    split_key = str((sim_spec.launch or {}).get("split_key") or sim_spec.id)
    if sim_spec.id in ("libero_plus", "libero_pro") and split != "test":
        return []
    data = json.loads(DEFAULT_SPLITS_JSON.read_text(encoding="utf-8"))
    rows = ((data.get("benchmarks") or {}).get(split_key) or {}).get(split) or []
    want_scen = sim_spec.id.replace("_", "-").lower()
    out: List[str] = []
    for r in rows:
        if isinstance(r, dict):
            if split_key == "libero":
                row_scen = str(r.get("scenario") or "").replace("_", "-").lower()
                if sim_spec.id in ("libero_plus", "libero_pro") and row_scen != want_scen:
                    continue
                if sim_spec.id == "libero" and split == "test" and row_scen:
                    continue
                if r.get("suite") is not None and r.get("task-id") is not None:
                    scen_pref = f"{row_scen}:" if row_scen else ""
                    out.append(f"{scen_pref}{r['suite']}:t{r['task-id']}:i{r.get('init', 0)}")
                    continue
            out.append(str(r.get("task") or r.get("scenario") or r.get("task-id") or r.get("task_name") or ""))
        else:
            out.append(str(r))
    out = [t for t in out if t]
    if len(out) != len(set(out)):
        raise ValueError(f"Duplicate task keys in split {sim_spec.id}/{split}: {len(out)} rows, {len(set(out))} unique")
    return out


def _load_task_split_map(sim_spec: SimulatorSpec) -> Dict[str, str]:
    """Map task name -> simulator env split (e.g. RoboCasa 'pretrain'/'target') from splits JSON."""
    if not (sim_spec.launch or {}).get("split_flag") or not DEFAULT_SPLITS_JSON.exists():
        return {}
    split_key = str((sim_spec.launch or {}).get("split_key") or sim_spec.id)
    data = json.loads(DEFAULT_SPLITS_JSON.read_text(encoding="utf-8"))
    bench = (data.get("benchmarks") or {}).get(split_key) or {}
    out: Dict[str, str] = {}
    for rows in bench.values():
        if not isinstance(rows, list):
            continue
        for r in rows:
            if isinstance(r, dict):
                t = str(r.get("task") or r.get("task-id") or r.get("task_name") or "")
                sp = str(r.get("split") or "")
                if t and sp:
                    out[t] = sp
    return out


def run_one_episode(
    *,
    sim_spec: SimulatorSpec,
    task: str,
    suite: Optional[str],
    variant: int,
    npu_card: int,
    graspnet_url: str,
    sam3_url: str,
    img_size: int,
    max_calls: Optional[int],
    max_steps: int,
    out_root: Path,
    side_ld: str,
    renderer: str,
    enable_dual_view: bool,
    save_video: bool,
    frame_dt: float,
    video_fps: float,
    task_texts: Dict[str, str],
    env_split: Optional[str] = None,
    start_delay_s: float = 0.0,
    blind_eval: bool = False,
) -> dict:
    if start_delay_s > 0.0:
        time.sleep(float(start_delay_s))
    t0 = time.monotonic()
    tag = f"{suite}_{task}_v{variant}" if suite else f"{task}_v{variant}"
    ep_dir = out_root / tag
    ep_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    instruction = task_texts.get(task, "")

    cmd, env = _build_port_launch(
        sim_spec,
        task=task,
        suite=suite,
        variant=variant,
        port=port,
        out_dir=ep_dir,
        img_size=img_size,
        max_steps=max_steps,
        renderer=renderer,
        npu_card=npu_card,
        side_ld=side_ld,
        save_video=save_video,
        frame_dt=frame_dt,
        instruction=instruction,
        split=env_split,
    )

    port_log_path = ep_dir / "port.log"
    port_log = open(port_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(HERE),
        env=env,
        stdout=port_log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )

    attempt_id = f"{int(time.time() * 1000)}_{os.getpid()}"
    _archive_prior_attempt(ep_dir, attempt_id)
    _update_attempt_index(ep_dir, attempt_id, "running")
    rec: dict[str, Any] = {
        "mode": "route_a",
        "benchmark": sim_spec.id,
        "suite": suite,
        "task": task,
        "variant": variant,
        "attempt_id": attempt_id,
        "lang": instruction,
        "npu_card": npu_card,
        "img_size": img_size,
        "renderer": renderer,
        "python_executable": sys.executable,
        "requested_max_steps": int(max_steps),
        "effective_max_steps": int(max_steps),
        "requested_max_calls": (int(max_calls) if max_calls is not None else None),
        "effective_max_calls": None,
        "completed": False,
        "interrupted": False,
        "infra_error": False,
        "success": False,
        "success_step": None,
        "steps": 0,
        "requested_seed": variant,
        "actual_seed": variant,
        "reset_retries": 0,
        "blind_eval": bool(blind_eval),
        "skill_trace": [],
        "observe_diags": [],
        "physical_obs": [],
        "progress_metrics": {},
        "failure_reason": "",
        "dual_view": bool(enable_dual_view),
    }
    completed_normally = False

    try:
        ready = False
        for _ in range(900):
            if proc.poll() is not None:
                rec["infra_error"] = True
                rec["failure_reason"] = f"port_exit_{proc.returncode}: " + port_log_path.read_text(errors="ignore")[-400:]
                return rec
            if _check_http_ready(f"http://127.0.0.1:{port}/identity", timeout=2.0):
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            rec["infra_error"] = True
            rec["failure_reason"] = "port_start_timeout"
            return rec

        ev0 = _read_eval_json(ep_dir / "eval.json")
        if "requested_seed" in ev0:
            rec["requested_seed"] = int(ev0["requested_seed"])
        if "actual_seed" in ev0:
            rec["actual_seed"] = int(ev0["actual_seed"])
        elif "seed" in ev0:
            rec["actual_seed"] = int(ev0["seed"])
        if "reset_retries" in ev0:
            rec["reset_retries"] = int(ev0["reset_retries"])
        if not instruction:
            instruction = str(ev0.get("lang") or task.replace("-v3", "").replace("-", " "))
            rec["lang"] = instruction
        ep_max_steps = int(ev0.get("horizon_steps") or max_steps or sim_spec.max_steps)
        rec["effective_max_steps"] = int(ep_max_steps)
        if ev0.get("horizon_steps") is not None and int(max_steps) != int(ep_max_steps):
            rec["requested_max_steps_effective"] = False
            print(
                f"  [{sim_spec.id}] {tag} [warn] requested_max_steps={max_steps} overridden by port horizon_steps={ep_max_steps}",
                flush=True,
            )

        from steward.ego.graspnet_planner import GraspNetClient
        from steward.ego.graspnet_runtime import Direct6DoFPort, GraspNetRuntime, render_coord_grid

        rt = GraspNetRuntime.from_port_identity(
            Direct6DoFPort(f"http://127.0.0.1:{port}"),
            _make_sam_client(sam3_url),
            GraspNetClient(graspnet_url),
            benchmark=sim_spec.id,
            enable_dual_view=enable_dual_view,
            som_min_px=384 if img_size < 384 else 0,
            sam_min_px=512 if img_size < 512 else 0,
            vlm_hold_fn=_vlm_verify_holding,
            vlm_pour_fn=_vlm_verify_pour,
            vlm_grasp_fn=_vlm_select_grasp_pose,
            task_instruction=instruction,
            grasp_vis_dir=ep_dir / "grasp_vis",
        )

        cap0 = rt.capture_raw()
        cap0_w_rgb: Optional[np.ndarray] = None
        cap0_extra_rgbs: Dict[str, np.ndarray] = {}
        if enable_dual_view:
            for ecam in getattr(rt, "extra_cameras", ()):
                if ecam and ecam not in (rt.primary_camera, rt.wrist_camera):
                    try:
                        cap0_extra_rgbs[ecam] = rt.capture_raw(ecam)["rgb"]
                    except Exception:
                        pass
        if enable_dual_view and rt.wrist_camera:
            try:
                cap0_w_rgb = rt.capture_raw(rt.wrist_camera)["rgb"]
            except Exception:
                cap0_w_rgb = None
        prompts = _propose_prompts_generic(
            instruction,
            cap0["rgb"],
            wrist_rgb=cap0_w_rgb,
            extra_rgbs=cap0_extra_rgbs or None,
            hints=sim_spec.vlm_prompt_hints,
        )
        base_prompts: List[str] = list(prompts)
        rec["prompts"] = prompts
        obs = rt.observe(prompts)
        if getattr(rt, "last_observe_diag", None):
            rec["observe_diags"].append({"step": 0, "after_skill": "init", **rt.last_observe_diag})
        if hasattr(rt, "physical_obs_snapshot"):
            try:
                rec["physical_obs"].append({"step": 0, "after_skill": "init", **rt.physical_obs_snapshot()})
            except Exception:
                pass

        def _wri_ground_cb(w_rgb: np.ndarray, w_grid: np.ndarray) -> List[dict]:
            return _vlm_ground_missing_objects(instruction, w_rgb, w_grid, [], view_label="wrist_closeup")

        if rt.last_rgb is not None and _needs_tier2_grounding(instruction, list(rt.objects.values()), img_size):
            try:
                cg0 = render_coord_grid(rt.last_rgb, list(rt.objects.values()), min_side=384)
                grounded = _vlm_ground_missing_objects(
                    instruction, rt.last_rgb, cg0, [o.to_summary() for o in rt.objects.values()], view_label="primary_view"
                )
                if grounded:
                    gr = rt.ground_vlm_targets(grounded, camera=rt.primary_camera)
                    print(
                        f"  [{sim_spec.id}] {tag} tier2_ground {len(grounded)} -> +{gr['n_added']} ~{gr['n_updated']} "
                        f"total={gr['total_objs']} failed={len(gr['failed_points_1000'])}",
                        flush=True,
                    )
                    obs = {
                        "objects": [o.to_summary() for o in rt.objects.values()],
                        "som_rgb": rt.last_som_rgb,
                        "wrist_som_rgb": rt.last_wrist_som_rgb,
                        "crop_grid_rgb": rt.last_crop_grid_rgb,
                    }
            except Exception as exc:
                print(f"  [{sim_spec.id}] {tag} tier2 warn: {str(exc)[:140]}", flush=True)

        if obs.get("som_rgb") is not None:
            Image.fromarray(obs["som_rgb"]).save(ep_dir / "som_0.png")
        for ecam, esom in (obs.get("extra_som_rgbs") or getattr(rt, "last_extra_som_rgbs", {}) or {}).items():
            if esom is not None:
                Image.fromarray(esom).save(ep_dir / f"extra_{ecam}_som_0.png")
        if obs.get("wrist_som_rgb") is not None:
            Image.fromarray(obs["wrist_som_rgb"]).save(ep_dir / "wrist_som_0.png")
        if obs.get("crop_grid_rgb") is not None:
            Image.fromarray(obs["crop_grid_rgb"]).save(ep_dir / "crops_0.png")
        print(
            f"  [{sim_spec.id}] {tag} init prompts={prompts} -> {len(obs['objects'])} objs "
            f"{_view_counts_tag(obs['objects'], rt.wrist_camera)}",
            flush=True,
        )

        history: List[dict] = []
        eff_max_calls = int(max_calls) if max_calls is not None else int(max(15, min(28, ep_max_steps // 60)))
        rec["effective_max_calls"] = int(eff_max_calls)
        max_iters = eff_max_calls + 10
        action_calls = 0
        policy_attempts = 0
        llm_errors = 0
        observe_calls = 0
        done_rejects = 0
        last_valid_eval: Optional[dict] = None
        ev_init_ok, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=1, delay_s=0.0)
        if ev_init_ok is not None:
            last_valid_eval = ev_init_ok
        for idx in range(max_iters):
            if action_calls >= eff_max_calls:
                break
            ev, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=1, delay_s=0.0)
            if ev is not None:
                last_valid_eval = ev
            else:
                ev = last_valid_eval or {}
            if ev.get("success"):
                rec["success"] = True
                rec["success_step"] = ev.get("success_step")
                break
            if int(ev.get("steps", 0)) >= ep_max_steps:
                rec["failure_reason"] = f"horizon_reached_{ep_max_steps}"
                break

            semantic_note = _build_spatial_frame_note(sim_spec, rt)
            cur_state = rt.state_summary()
            policy_attempts += 1
            try:
                action = _choose_skill_generic(
                    instruction,
                    rt.last_som_rgb,
                    rt.last_crop_grid_rgb,
                    cur_state,
                    history,
                    eff_max_calls - action_calls,
                    wrist_som_rgb=rt.last_wrist_som_rgb,
                    extra_som_rgbs=getattr(rt, "last_extra_som_rgbs", None) or None,
                    mobile_base=bool(rt.embodiment.mobile_base),
                    bimanual=bool(getattr(rt.embodiment, "bimanual", False)),
                    sim_hints=sim_spec.vlm_prompt_hints,
                    semantic_note=semantic_note,
                )
            except Exception as exc:
                llm_errors += 1
                history.append({"skill": "llm_error", "error": str(exc)[:160]})
                continue

            skill, params = str(action.get("skill") or "").strip(), dict(action.get("params") or {})
            if skill == "done":
                ev_done = _read_eval_json(ep_dir / "eval.json")
                if ev_done.get("success"):
                    rec["success"] = True
                    rec["success_step"] = ev_done.get("success_step")
                    break
                if (not blind_eval) and done_rejects < 3:
                    done_rejects += 1
                    rej_msg = (
                        "Environment reports task is NOT yet complete. Inspect the latest image carefully "
                        "(check alignment, uprightness, lift height, or open grippers) and take corrective action."
                    )
                    entry_rej = {"skill": "done", "params": params, "ok": False, "message": rej_msg}
                    history.append(entry_rej)
                    rec["skill_trace"].append(entry_rej)
                    print(f"  [{sim_spec.id}] {tag} #{idx} done rejected ({done_rejects}/3)", flush=True)
                    if done_rejects >= 2:
                        try:
                            obs_d = rt.observe(base_prompts)
                            if obs_d.get("som_rgb") is not None:
                                Image.fromarray(obs_d["som_rgb"]).save(ep_dir / f"som_{idx+1}.png")
                        except Exception:
                            pass
                    continue
                rec["failure_reason"] = f"agent_done: {params.get('reason', '')}"
                break

            if skill == "observe":
                observe_calls += 1
                if observe_calls > 6:
                    history.append({"skill": "observe", "ok": False, "message": "observe limit reached; act on current state.objects"})
                    continue
                new_p = params.get("prompts") or []
                base_prompts = list(dict.fromkeys([*base_prompts, *(str(x).strip() for x in new_p if str(x).strip())]))
                obs_p = list(base_prompts)
                if (not rt.embodiment.bimanual) and rt.held_id is not None and rt.held_label:
                    held_toks = set(_extract_core_tokens(str(rt.held_label)))
                    if held_toks:
                        filt_p = [
                            p
                            for p in obs_p
                            if not (set(_extract_core_tokens(str(p))) and set(_extract_core_tokens(str(p))).issubset(held_toks))
                        ]
                        if filt_p:
                            obs_p = filt_p
                obs = rt.observe(obs_p, active_recenter=True)
                cur_objs = list(rt.objects.values())
                cur_corpus = _obj_label_corpus(cur_objs)
                req_tokens = [t for ph in new_p for t in _extract_core_tokens(str(ph))]
                if (
                    any((tok not in cur_corpus and (len(tok.rstrip("s")) < 3 or tok.rstrip("s") not in cur_corpus)) for tok in req_tokens)
                    or len(cur_objs) == 0
                ) and rt.last_rgb is not None:
                    try:
                        cg_obs = render_coord_grid(rt.last_rgb, cur_objs, min_side=384)
                        g_obs = _vlm_ground_missing_objects(
                            instruction, rt.last_rgb, cg_obs, [o.to_summary() for o in cur_objs], view_label="primary_view"
                        )
                        if g_obs:
                            rt.ground_vlm_targets(g_obs, camera=rt.primary_camera)
                            obs = {
                                "objects": [o.to_summary() for o in rt.objects.values()],
                                "som_rgb": rt.last_som_rgb,
                                "wrist_som_rgb": rt.last_wrist_som_rgb,
                                "crop_grid_rgb": rt.last_crop_grid_rgb,
                            }
                    except Exception:
                        pass
                if obs.get("som_rgb") is not None:
                    Image.fromarray(obs["som_rgb"]).save(ep_dir / f"som_{idx+1}.png")
                for ecam, esom in (obs.get("extra_som_rgbs") or getattr(rt, "last_extra_som_rgbs", {}) or {}).items():
                    if esom is not None:
                        Image.fromarray(esom).save(ep_dir / f"extra_{ecam}_som_{idx+1}.png")
                if obs.get("wrist_som_rgb") is not None:
                    Image.fromarray(obs["wrist_som_rgb"]).save(ep_dir / f"wrist_som_{idx+1}.png")
                entry = {"skill": "observe", "params": {"prompts": new_p}, "objects_found": len(obs["objects"])}
                history.append(entry)
                rec["skill_trace"].append(entry)
                if getattr(rt, "last_observe_diag", None):
                    rec["observe_diags"].append({"step": idx + 1, "after_skill": "observe", **rt.last_observe_diag})
                if hasattr(rt, "physical_obs_snapshot"):
                    try:
                        rec["physical_obs"].append({"step": idx + 1, "after_skill": "observe", **rt.physical_obs_snapshot()})
                    except Exception as pexc:
                        rec["physical_obs"].append({"step": idx + 1, "after_skill": "observe", "error": str(pexc)[:160]})
                print(
                    f"  [{sim_spec.id}] {tag} #{idx} observe({new_p}) -> {len(obs['objects'])} objs "
                    f"{_view_counts_tag(obs['objects'], rt.wrist_camera)}",
                    flush=True,
                )
                continue

            if skill == "inspect":
                try:
                    tid_arg = _parse_strict_int(params.get("target_id"), "target_id", allow_none=True, min_val=0)
                    pt_arg = params.get("point_1000")
                    if pt_arg is not None and (not isinstance(pt_arg, (list, tuple)) or len(pt_arg) != 2):
                        raise ValueError(f"invalid point_1000={pt_arg!r} (expected [x, y])")
                except ValueError as vexc:
                    entry = {
                        "skill": "inspect",
                        "params": params,
                        "ok": False,
                        "failed_stage": "invalid_params",
                        "message": f"invalid inspect parameters: {vexc}",
                    }
                    history.append(entry)
                    rec["skill_trace"].append(entry)
                    continue
                try:
                    ir = rt.inspect_wrist(
                        target_id=tid_arg,
                        point_1000=pt_arg,
                        prompts=params.get("prompts") or base_prompts,
                        vlm_ground_fn=_wri_ground_cb,
                    )
                except Exception as exc:
                    ir = {"ok": False, "skill": "inspect", "message": str(exc)[:180]}
                if rt.last_som_rgb is not None:
                    Image.fromarray(rt.last_som_rgb).save(ep_dir / f"som_{idx+1}.png")
                entry = {"skill": "inspect", "params": params, "ok": bool(ir.get("ok")), "message": str(ir.get("message") or "")[:200]}
                history.append(entry)
                rec["skill_trace"].append(entry)
                if hasattr(rt, "physical_obs_snapshot"):
                    try:
                        rec["physical_obs"].append({"step": idx + 1, "after_skill": "inspect", **rt.physical_obs_snapshot()})
                    except Exception as pexc:
                        rec["physical_obs"].append({"step": idx + 1, "after_skill": "inspect", "error": str(pexc)[:160]})
                print(f"  [{sim_spec.id}] {tag} #{idx} inspect({params}) -> ok={entry['ok']} {entry['message'][:110]}", flush=True)
                continue

            # Strict parameter validation before counting or dispatching any robot action.
            try:
                validated: Dict[str, Any] = {}
                if skill in ("pick", "reach", "press", "push_to", "open", "close", "turn_on", "turn_off", "approach"):
                    if params.get("target_id") is None:
                        raise ValueError(f"missing required target_id parameter for {skill}")
                    validated["target_id"] = _parse_strict_int(params.get("target_id"), "target_id", min_val=0)
                    if skill == "push_to":
                        if params.get("dest_id") is None:
                            raise ValueError("missing required dest_id parameter for push_to")
                        validated["dest_id"] = _parse_strict_int(params.get("dest_id"), "dest_id", min_val=0)
                    if skill == "pick":
                        validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                        validated["lift"] = _parse_strict_bool(params.get("lift"), "lift", default=True)
                    elif skill == "reach":
                        validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                    elif skill == "press":
                        validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                        validated["direction"] = _parse_enum(
                            params.get("direction"), "direction",
                            ("auto", "down", "top", "topdown", "vertical", "push", "side", "forward", "horizontal", "in"),
                            default="auto",
                        )
                    elif skill == "open":
                        validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                    elif skill in ("turn_on", "turn_off"):
                        validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                elif skill == "place":
                    if params.get("dest_id") is None:
                        raise ValueError("missing required dest_id parameter for place")
                    validated["dest_id"] = _parse_strict_int(params.get("dest_id"), "dest_id", min_val=0)
                    validated["mode"] = _parse_enum(params.get("mode"), "mode", ("on", "into", "in", "inside", "at", "top"), default="on")
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                    validated["yaw_deg"] = _parse_strict_float(params.get("yaw_deg"), "yaw_deg", allow_none=True)
                    validated["align_axis"] = _parse_enum(params.get("align_axis"), "align_axis", ("match", "x", "y", "perp"), allow_none=True)
                elif skill == "place_at":
                    if params.get("x_m") is None or params.get("y_m") is None:
                        raise ValueError("missing required x_m/y_m parameter for place_at")
                    validated["x_m"] = _parse_strict_float(params.get("x_m"), "x_m")
                    validated["y_m"] = _parse_strict_float(params.get("y_m"), "y_m")
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                    validated["yaw_deg"] = _parse_strict_float(params.get("yaw_deg"), "yaw_deg", allow_none=True)
                    validated["align_axis"] = _parse_enum(params.get("align_axis"), "align_axis", ("match", "x", "y", "perp"), allow_none=True)
                elif skill == "move_held":
                    for nk in ("dx_m", "dy_m", "dz_m", "roll_deg", "pitch_deg", "yaw_deg"):
                        validated[nk] = _parse_strict_float(params.get(nk), nk, default=0.0)
                    validated["upright"] = _parse_strict_bool(params.get("upright"), "upright", default=False)
                    validated["align_normal"] = _parse_enum(params.get("align_normal"), "align_normal", ("up", "front"), allow_none=True)
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                elif skill == "shake":
                    validated["axis"] = _parse_enum(params.get("axis"), "axis", ("horizontal", "vertical", "horz", "vert"), default="horizontal")
                    validated["amplitude_m"] = _parse_strict_float(params.get("amplitude_m"), "amplitude_m", default=0.08)
                    validated["cycles"] = _parse_strict_int(params.get("cycles"), "cycles", min_val=1) if params.get("cycles") is not None else 2
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                elif skill == "bimanual_pick":
                    l_tid = params.get("left_target_id", params.get("target_id"))
                    r_tid = params.get("right_target_id", params.get("target_id"))
                    if l_tid is None or r_tid is None:
                        raise ValueError("missing left_target_id/right_target_id (or target_id) for bimanual_pick")
                    validated["left_target_id"] = _parse_strict_int(l_tid, "left_target_id", min_val=0)
                    validated["right_target_id"] = _parse_strict_int(r_tid, "right_target_id", min_val=0)
                    validated["lift_dz_m"] = _parse_strict_float(params.get("lift_dz_m"), "lift_dz_m", default=0.14)
                elif skill == "dual_arm_move":
                    for nk in ("dx_m", "dy_m", "dz_m", "inward_y_m"):
                        validated[nk] = _parse_strict_float(params.get(nk), nk, default=0.0)
                elif skill == "use_arm":
                    if not params.get("arm"):
                        raise ValueError("missing required arm parameter for use_arm")
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"))
                elif skill == "retract_home":
                    validated["arm"] = _parse_enum(params.get("arm"), "arm", ("left", "right"), allow_none=True)
                elif skill == "pour":
                    if params.get("dest_id") is None:
                        raise ValueError("missing required dest_id parameter for pour")
                    validated["dest_id"] = _parse_strict_int(params.get("dest_id"), "dest_id", min_val=0)
                elif skill == "move_base":
                    for nk in ("dx_m", "dy_m", "dyaw_deg"):
                        validated[nk] = _parse_strict_float(params.get(nk), nk, default=0.0)
                elif skill == "look_around":
                    raw_pr = params.get("prompts")
                    if raw_pr is None:
                        validated["prompts"] = None
                    elif isinstance(raw_pr, list):
                        validated["prompts"] = [str(p).strip() for p in raw_pr if str(p).strip()]
                    else:
                        raise ValueError("look_around prompts must be a list of strings")
                elif skill == "navigate_to_viewpoint":
                    validated["target_id"] = (
                        _parse_strict_int(params.get("target_id"), "target_id", min_val=0)
                        if params.get("target_id") is not None
                        else None
                    )
                    lm = params.get("landmark")
                    validated["landmark"] = str(lm).strip() if lm is not None and str(lm).strip() else None
                    validated["x_m"] = _parse_strict_float(params.get("x_m"), "x_m", allow_none=True)
                    validated["y_m"] = _parse_strict_float(params.get("y_m"), "y_m", allow_none=True)
                    validated["yaw_deg"] = _parse_strict_float(params.get("yaw_deg"), "yaw_deg", allow_none=True)
                    if validated["target_id"] is None and validated["landmark"] is None and (validated["x_m"] is None or validated["y_m"] is None):
                        raise ValueError("navigate_to_viewpoint requires target_id, landmark, or both x_m and y_m")
                else:
                    entry = {"skill": skill, "params": params, "ok": False, "failed_stage": "unknown_skill", "message": f"unknown skill {skill}"}
                    history.append(entry)
                    rec["skill_trace"].append(entry)
                    continue
            except ValueError as vexc:
                entry = {
                    "skill": skill,
                    "params": params,
                    "ok": False,
                    "failed_stage": "invalid_params",
                    "message": str(vexc),
                }
                history.append(entry)
                rec["skill_trace"].append(entry)
                continue

            # Charge action_calls at dispatch point so exceptions after execution cannot bypass max_calls.
            action_calls += 1
            try:
                if skill == "pick":
                    res = rt.pick(validated["target_id"], arm=validated["arm"], lift=validated["lift"])
                elif skill == "reach":
                    res = rt.reach(validated["target_id"], arm=validated["arm"])
                elif skill == "press":
                    res = rt.press(validated["target_id"], direction=str(validated["direction"]), arm=validated["arm"])
                elif skill == "push_to":
                    res = rt.push_to(validated["target_id"], validated["dest_id"])
                elif skill == "open":
                    res = rt.open_articulated(validated["target_id"], arm=validated["arm"])
                elif skill == "close":
                    res = rt.close_articulated(validated["target_id"])
                elif skill == "turn_on":
                    res = rt.toggle_control(validated["target_id"], state="on", arm=validated["arm"])
                elif skill == "turn_off":
                    res = rt.toggle_control(validated["target_id"], state="off", arm=validated["arm"])
                elif skill == "approach":
                    res = rt.approach_target(validated["target_id"])
                elif skill == "place":
                    res = rt.place(
                        validated["dest_id"],
                        mode=str(validated["mode"]),
                        arm=validated["arm"],
                        yaw_deg=validated["yaw_deg"],
                        align_axis=validated["align_axis"],
                    )
                elif skill == "place_at":
                    res = rt.place_at(
                        float(validated["x_m"]),
                        float(validated["y_m"]),
                        arm=validated["arm"],
                        yaw_deg=validated["yaw_deg"],
                        align_axis=validated["align_axis"],
                    )
                elif skill == "move_held":
                    res = rt.move_held(
                        dx_m=float(validated["dx_m"]),
                        dy_m=float(validated["dy_m"]),
                        dz_m=float(validated["dz_m"]),
                        roll_deg=float(validated["roll_deg"]),
                        pitch_deg=float(validated["pitch_deg"]),
                        yaw_deg=float(validated["yaw_deg"]),
                        upright=bool(validated["upright"]),
                        align_normal=validated["align_normal"],
                        arm=validated["arm"],
                    )
                elif skill == "shake":
                    res = rt.shake(
                        axis=str(validated["axis"]),
                        amplitude_m=float(validated["amplitude_m"]),
                        cycles=int(validated["cycles"]),
                        arm=validated["arm"],
                    )
                elif skill == "bimanual_pick":
                    res = rt.bimanual_pick(
                        validated["left_target_id"],
                        validated["right_target_id"],
                        lift_dz_m=float(validated["lift_dz_m"]),
                    )
                elif skill == "dual_arm_move":
                    res = rt.dual_arm_move(
                        dx_m=float(validated["dx_m"]),
                        dy_m=float(validated["dy_m"]),
                        dz_m=float(validated["dz_m"]),
                        inward_y_m=float(validated["inward_y_m"]),
                    )
                elif skill == "use_arm":
                    res = rt.use_arm(str(validated["arm"]))
                elif skill == "retract_home":
                    res = rt.retract_home(arm=validated["arm"])
                elif skill == "pour":
                    res = rt.pour(validated["dest_id"])
                elif skill == "move_base":
                    res = rt.move_base_local(
                        dx_m=float(validated["dx_m"]),
                        dy_m=float(validated["dy_m"]),
                        dyaw_deg=float(validated["dyaw_deg"]),
                    )
                elif skill == "look_around":
                    res = rt.look_around(prompts=validated["prompts"])
                elif skill == "navigate_to_viewpoint":
                    res = rt.navigate_to_viewpoint(
                        target_id=validated["target_id"],
                        landmark=validated["landmark"],
                        x_m=validated["x_m"],
                        y_m=validated["y_m"],
                        yaw_deg=validated["yaw_deg"],
                    )
                else:
                    res = {"ok": False, "skill": skill, "message": f"unknown skill {skill}"}
            except Exception as exc:
                err_s = str(exc)[:200]
                is_http_409 = isinstance(exc, urllib.error.HTTPError) and int(getattr(exc, "code", 0)) == 409
                is_over = is_http_409 or ("409" in err_s) or ("conflict" in err_s.lower()) or ("episode" in err_s.lower() and "over" in err_s.lower())
                is_conn = (not is_over) and (
                    isinstance(exc, (ConnectionError, TimeoutError, OSError))
                    or any(
                        tok in err_s.lower()
                        for tok in ("connection", "disconnected", "refused", "timed out", "remote end closed")
                    )
                )
                is_over = is_over or ((not is_conn) and ("episode" in err_s.lower()))
                if is_conn:
                    rec["infra_error"] = True
                    rec["interrupted"] = True
                    rec["completed"] = False
                    rec["failure_reason"] = f"port_connection_error: {err_s[:140]}"
                    rec["skill_trace"].append({"skill": skill, "params": params, "ok": False, "failed_stage": "port_connection_error", "message": err_s})
                    history.append({"skill": skill, "params": params, "ok": False, "message": err_s})
                    print(f"  [{sim_spec.id}] {tag} #{idx} {skill}({params}) -> CONN_EXC {err_s[:120]}", flush=True)
                    break
                if is_over:
                    ev_now, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=2, delay_s=0.05)
                    if ev_now is not None:
                        last_valid_eval = ev_now
                    if ev_now and ev_now.get("success"):
                        ok_msg = "succeeded (episode completed with success=True)"
                        rec["skill_trace"].append({"skill": skill, "params": params, "ok": True, "message": ok_msg})
                        history.append({"skill": skill, "params": params, "ok": True, "message": ok_msg})
                        print(f"  [{sim_spec.id}] {tag} #{idx} {skill}({params}) -> ok=True {ok_msg}", flush=True)
                        break
                rec["skill_trace"].append({"skill": skill, "params": params, "ok": False, "message": err_s})
                history.append({"skill": skill, "params": params, "ok": False, "message": err_s})
                print(f"  [{sim_spec.id}] {tag} #{idx} {skill}({params}) -> EXC {err_s[:120]}", flush=True)
                if is_over:
                    break
                ev_after_exc, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=1, delay_s=0.0)
                if ev_after_exc is not None:
                    last_valid_eval = ev_after_exc
                    if ev_after_exc.get("success") or int(ev_after_exc.get("steps", 0)) >= ep_max_steps:
                        break
                continue

            entry = {
                "skill": skill,
                "params": params,
                "ok": bool(res.get("ok")),
                "message": str(res.get("message") or "")[:220],
            }
            history.append(entry)
            if res.get("failed_stage") is not None:
                entry["failed_stage"] = res["failed_stage"]
            if res.get("reached_requested_target") is False:
                entry["reached_requested_target"] = False
            trace_entry = dict(entry)
            if isinstance(res.get("stats"), dict):
                trace_entry["stats"] = res["stats"]
            if isinstance(res.get("attempts"), list):
                trace_entry["attempts"] = res["attempts"]
            for diag_k in (
                "failed_stage",
                "stage",
                "holding",
                "held_status",
                "holding_left",
                "holding_right",
                "hold_lost",
                "hold_lost_arms",
                "hold_unknown_arms",
                "motion_ok",
                "release_status",
                "cycles_completed",
                "actual_rot_deg",
                "max_tilt_deg",
                "hover_err_m",
                "xy_err_m",
                "z_err_m",
                "pos_reached",
                "reached_requested_target",
                "requested_target",
                "clipped_target",
                "executed_target",
                "actual_disp_m",
                "actual_delta_m",
                "rot_deg",
                "rot_err_req_deg",
                "unmet",
                "skipped_small_angle",
                "proj_m",
                "pos_err_m",
                "yaw_err_deg",
                "clipped",
                "requested_lift_dz_m",
                "total_lift_dz_m",
                "lift_dz_l_m",
                "lift_dz_r_m",
                "lift_res",
                "ws_rejected",
                "ik_checked",
                "ik_rejected",
            ):
                if diag_k in res:
                    trace_entry[diag_k] = res[diag_k]
            rec["skill_trace"].append(trace_entry)
            print(f"  [{sim_spec.id}] {tag} #{idx} {skill}({params}) -> ok={entry['ok']} {entry['message'][:110]}", flush=True)
            try:
                rt.record_skill_outcome(skill, params, res, before_state=cur_state)
            except Exception:
                pass
            if hasattr(rt, "progress_tracker"):
                pm = rt.progress_tracker.metrics()
                pm["conflict_hold_checks"] = int(getattr(rt, "hold_conflict_count", 0))
                rec["progress_metrics"] = pm
            if hasattr(rt, "physical_obs_snapshot"):
                try:
                    rec["physical_obs"].append({"step": idx + 1, "after_skill": skill, **rt.physical_obs_snapshot()})
                except Exception as pexc:
                    rec["physical_obs"].append({"step": idx + 1, "after_skill": skill, "error": str(pexc)[:160]})

            ev_mid = _read_eval_json(ep_dir / "eval.json")
            if ev_mid.get("success") or int(ev_mid.get("steps", 0)) >= ep_max_steps:
                break

            obs_prompts = list(base_prompts)
            if (not rt.embodiment.bimanual) and rt.held_id is not None and rt.held_label:
                held_toks = set(_extract_core_tokens(str(rt.held_label)))
                if held_toks:
                    filtered = [
                        p
                        for p in obs_prompts
                        if not (set(_extract_core_tokens(str(p))) and set(_extract_core_tokens(str(p))).issubset(held_toks))
                    ]
                    if filtered:
                        obs_prompts = filtered
            need_recenter = bool(
                rt.held_id is None
                and rt.embodiment.orientation_controllable
                and skill in ("pick", "bimanual_pick", "place", "pour", "push_to")
            )
            obs = rt.observe(obs_prompts, active_recenter=need_recenter)
            if getattr(rt, "last_observe_diag", None):
                rec["observe_diags"].append({"step": idx + 1, "after_skill": skill, **rt.last_observe_diag})
            if obs.get("som_rgb") is not None:
                Image.fromarray(obs["som_rgb"]).save(ep_dir / f"som_{idx+1}.png")
            for ecam, esom in (obs.get("extra_som_rgbs") or getattr(rt, "last_extra_som_rgbs", {}) or {}).items():
                if esom is not None:
                    Image.fromarray(esom).save(ep_dir / f"extra_{ecam}_som_{idx+1}.png")
            if obs.get("wrist_som_rgb") is not None:
                Image.fromarray(obs["wrist_som_rgb"]).save(ep_dir / f"wrist_som_{idx+1}.png")

        rec["action_calls"] = int(action_calls)
        rec["policy_attempts"] = int(policy_attempts)
        rec["llm_errors"] = int(llm_errors)
        if rec.get("interrupted") is True or rec.get("infra_error") is True:
            ev_opt, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=2, delay_s=0.05)
            ev_use = ev_opt if ev_opt is not None else (last_valid_eval or {})
            if ev_use:
                rec["success"] = bool(ev_use.get("success", rec["success"]))
                rec["success_step"] = ev_use.get("success_step", rec["success_step"])
                rec["steps"] = int(ev_use.get("steps", rec["steps"]))
            rec["completed"] = False
            return rec

        ev_final, ev_err = _read_eval_json_strict(ep_dir / "eval.json", retries=4, delay_s=0.05)
        if ev_final is None:
            if last_valid_eval is not None:
                rec["success"] = bool(last_valid_eval.get("success", False))
                rec["success_step"] = last_valid_eval.get("success_step")
                rec["steps"] = int(last_valid_eval.get("steps", 0))
            rec["completed"] = False
            rec["interrupted"] = True
            rec["infra_error"] = True
            rec["failure_reason"] = f"corrupt_or_missing_eval_json: {ev_err}"
            return rec

        rec["success"] = bool(ev_final.get("success", False))
        rec["success_step"] = ev_final.get("success_step")
        rec["steps"] = int(ev_final.get("steps", 0))
        if "requested_seed" in ev_final:
            rec["requested_seed"] = int(ev_final["requested_seed"])
        if "actual_seed" in ev_final:
            rec["actual_seed"] = int(ev_final["actual_seed"])
        elif "seed" in ev_final:
            rec["actual_seed"] = int(ev_final["seed"])
        if "reset_retries" in ev_final:
            rec["reset_retries"] = int(ev_final["reset_retries"])
        rec["rot_ignored_deg"] = ev_final.get("rot_ignored_deg", 0.0)
        if action_calls == 0 and llm_errors > 0 and (not rec["success"]):
            rec["completed"] = False
            rec["interrupted"] = True
            rec["infra_error"] = True
            rec["failure_reason"] = f"policy_service_unavailable: {llm_errors} consecutive llm errors"
            return rec
        if not rec["success"] and not rec.get("failure_reason"):
            if rec["steps"] >= ep_max_steps:
                rec["failure_reason"] = f"horizon_reached_{ep_max_steps}"
            elif action_calls >= eff_max_calls:
                rec["failure_reason"] = f"action_budget_exhausted_{eff_max_calls}"
            else:
                rec["failure_reason"] = f"max_iters_exhausted_{max_iters}"
        completed_normally = True
        rec["completed"] = True
        rec["interrupted"] = False
        return rec
    except Exception as exc:
        ev_err_d, _ = _read_eval_json_strict(ep_dir / "eval.json", retries=1, delay_s=0.0)
        ev_use = ev_err_d if ev_err_d is not None else (last_valid_eval if "last_valid_eval" in locals() else None)
        if isinstance(ev_use, dict):
            rec["success"] = bool(ev_use.get("success", rec["success"]))
            rec["success_step"] = ev_use.get("success_step", rec["success_step"])
            rec["steps"] = int(ev_use.get("steps", rec["steps"]))
        rec["completed"] = False
        rec["interrupted"] = True
        rec["failure_reason"] = f"episode_error: {type(exc).__name__}: {str(exc)[:140]}"
        return rec
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        port_log.close()
        rec["wall_s"] = round(time.monotonic() - t0, 2)
        if save_video:
            vid = _encode_frames_video(ep_dir / "frames", ep_dir, fps=video_fps)
            if vid is not None:
                status_tag = "PASS" if rec.get("success") else "FAIL"
                videos_dir = out_root / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)
                named_vid = videos_dir / f"{tag}_{status_tag}{vid.suffix}"
                shutil.copy2(vid, named_vid)
                rec["video_path"] = str(named_vid)
            else:
                rec["video_path"] = None
        if "rt" in locals() and hasattr(rt, "progress_tracker"):
            pm = rt.progress_tracker.metrics()
            pm["conflict_hold_checks"] = int(getattr(rt, "hold_conflict_count", 0))
            rec["progress_metrics"] = pm
        if completed_normally:
            _atomic_write_json(ep_dir / "result.json", rec)
            _update_attempt_index(ep_dir, attempt_id, "completed", artifact="result.json")
        else:
            _atomic_write_json(ep_dir / "interrupted_result.json", rec)
            _update_attempt_index(ep_dir, attempt_id, "interrupted", artifact="interrupted_result.json")


def main(default_benchmark: Optional[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Unified spec-driven Route-A visual skill evaluator")
    ap.add_argument("--benchmark", default=default_benchmark or "metaworld", help="Simulator ID in specs/simulators/*.json")
    ap.add_argument("--suite", default=None)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--split", choices=("train", "validation", "test"), default=None)
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="Optional comma-separated seed/variant list (overrides --variant)")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-calls", type=int, default=None, help="Override adaptive action-call budget")
    ap.add_argument("--renderer", default=None)
    ap.add_argument("--npu-card", type=int, default=2)
    ap.add_argument("--npu-cards", default=None, help="Optional comma-separated NPU card list")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--graspnet-url", default="http://127.0.0.1:18250")
    ap.add_argument("--spawn-cgn", action="store_true")
    ap.add_argument("--sam3-url", default=DEFAULT_SAM3_URL)
    ap.add_argument("--no-dual-view", action="store_true")
    ap.add_argument("--blind-eval", action="store_true", help="Do not feed done-rejection back to the agent")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--frame-dt", type=float, default=0.25)
    ap.add_argument("--video-fps", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _load_env_file(DEFAULT_GY_ENV)
    sim_spec = get_simulator(args.benchmark)
    if sim_spec.id in ("libero", "libero_plus", "libero_pro"):
        raise SystemExit(
            f"Use eval_libero_route_a.py for {sim_spec.id} (handles (suite, task_id, init) keys and strict split isolation)."
        )
    side_ld = _side_ld_library_path()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    img_size = int(args.img_size) if args.img_size is not None else int(sim_spec.default_resolution[0])
    max_steps = int(args.max_steps) if args.max_steps is not None else int(sim_spec.max_steps)
    renderer = str(args.renderer or (sim_spec.launch or {}).get("default_renderer") or "tex_lit")
    task_texts = sim_spec.load_task_texts()
    task_split_map = _load_task_split_map(sim_spec)

    if args.max_steps is not None and int(args.max_steps) <= 0:
        raise ValueError(f"--max-steps must be positive (got {args.max_steps})")
    if args.max_calls is not None and int(args.max_calls) <= 0:
        raise ValueError(f"--max-calls must be positive (got {args.max_calls})")
    if args.split and args.tasks:
        raise ValueError(f"--split {args.split!r} conflicts with explicit --tasks {args.tasks!r}")
    skipped_assets: List[Dict[str, str]] = []
    if args.split:
        tasks = _load_split_tasks(sim_spec, args.split)
        if sim_spec.id == "robotwin":
            rt_root = Path(str((sim_spec.launch or {}).get("env", {}).get("RT_ROBOTWIN_ROOT") or "/mnt/sfs_turbo/guzhai/code/RoboTwin"))
            tasks, skipped_assets = _preflight_robotwin_assets(tasks, rt_root)
            if skipped_assets:
                print(
                    f"[robotwin] preflight split={args.split}: {len(tasks)}/{len(tasks) + len(skipped_assets)} runnable, "
                    f"skipping {len(skipped_assets)} missing assets/objects",
                    flush=True,
                )
    elif args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        raise SystemExit("Pass either --tasks or --split")

    seeds = (
        [int(x) for x in str(args.seeds).split(",") if x.strip() != ""]
        if args.seeds
        else [int(args.variant)]
    )
    if any(s < 0 for s in seeds):
        raise ValueError(f"Negative seed/variant not allowed (got {seeds})")
    jobs: List[Tuple[str, int]] = [(t, s) for t in tasks for s in seeds]
    seen_tags: set[str] = set()
    for task, var in jobs:
        tag = f"{args.suite}_{task}_v{var}" if args.suite else f"{task}_v{var}"
        if tag in seen_tags:
            raise ValueError(f"Duplicate job output key detected: {tag!r} (check --tasks/--seeds)")
        seen_tags.add(tag)

    cards = (
        [int(x) for x in args.npu_cards.split(",") if x.strip() != ""]
        if args.npu_cards
        else [int(args.npu_card)]
    )
    if not cards:
        cards = [int(args.npu_card)]

    cgn_proc: Optional[subprocess.Popen] = None
    graspnet_url = args.graspnet_url
    if not _check_http_ready(f"{graspnet_url.rstrip('/')}/health", timeout=2.0):
        if args.spawn_cgn:
            cgn_proc, graspnet_url = _spawn_cgn_sidecar(cards[0], out_root, side_ld)
        else:
            print(f"[warn] CGN server not reachable at {graspnet_url}; pass --spawn-cgn to start one", flush=True)

    def _write_summary(cur_results: List[dict]) -> Path:
        cur_sorted = sorted(cur_results, key=lambda x: (str(x.get("task", "")), int(x.get("variant", 0))))
        counts = _compute_eval_summary_counts(cur_sorted)
        summary = {
            "mode": "route_a",
            "benchmark": sim_spec.id,
            "img_size": img_size,
            "renderer": renderer,
            "blind_eval": bool(args.blind_eval),
            **counts,
            "results": cur_sorted,
        }
        if skipped_assets:
            summary["skipped_missing_assets"] = skipped_assets
        out_f = out_root / "summary.json"
        tmp_f = out_root / f".summary.{os.getpid()}.tmp"
        tmp_f.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_f, out_f)
        return out_f

    results: List[dict] = []
    pending_jobs: List[Tuple[str, int]] = []
    if args.resume:
        for task, var in jobs:
            tag = f"{args.suite}_{task}_v{var}" if args.suite else f"{task}_v{var}"
            res_path = out_root / tag / "result.json"
            expected_proto = {
                "benchmark": sim_spec.id,
                "suite": args.suite,
                "task": task,
                "variant": int(var),
                "blind_eval": bool(args.blind_eval),
                "img_size": int(img_size),
                "renderer": str(renderer),
                "dual_view": bool(not args.no_dual_view),
                "requested_max_steps": int(max_steps),
                "requested_max_calls": (int(args.max_calls) if args.max_calls is not None else None),
            }
            loaded = _validate_resume_record(
                res_path, expected_proto, id_key="task", require_effective_budget=True
            )
            if loaded is not None:
                loaded_copy = dict(loaded)
                loaded_copy["resumed"] = True
                results.append(loaded_copy)
            else:
                pending_jobs.append((task, var))
        if results:
            print(
                f"[{sim_spec.id}] resume: loaded {len(results)} done, running {len(pending_jobs)} remaining",
                flush=True,
            )
            _write_summary(results)
    else:
        pending_jobs = list(jobs)

    try:
        if args.workers <= 1:
            for i, (task, var) in enumerate(pending_jobs):
                r = run_one_episode(
                    sim_spec=sim_spec,
                    task=task,
                    suite=args.suite,
                    variant=var,
                    npu_card=cards[i % len(cards)],
                    graspnet_url=graspnet_url,
                    sam3_url=args.sam3_url,
                    img_size=img_size,
                    max_calls=args.max_calls,
                    max_steps=max_steps,
                    out_root=out_root,
                    side_ld=side_ld,
                    renderer=renderer,
                    enable_dual_view=not args.no_dual_view,
                    save_video=args.save_video,
                    frame_dt=args.frame_dt,
                    video_fps=args.video_fps,
                    task_texts=task_texts,
                    env_split=task_split_map.get(task),
                    blind_eval=bool(args.blind_eval),
                )
                results.append(r)
                _write_summary(results)
                print(
                    f"[{sim_spec.id}] {task} v{var}: success={r['success']} steps={r['steps']} wall={r['wall_s']}s | {r['failure_reason'][:90]}",
                    flush=True,
                )
        elif pending_jobs:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        run_one_episode,
                        sim_spec=sim_spec,
                        task=task,
                        suite=args.suite,
                        variant=var,
                        npu_card=cards[i % len(cards)],
                        graspnet_url=graspnet_url,
                        sam3_url=args.sam3_url,
                        img_size=img_size,
                        max_calls=args.max_calls,
                        max_steps=max_steps,
                        out_root=out_root,
                        side_ld=side_ld,
                        renderer=renderer,
                        enable_dual_view=not args.no_dual_view,
                        save_video=args.save_video,
                        frame_dt=args.frame_dt,
                        video_fps=args.video_fps,
                        task_texts=task_texts,
                        env_split=task_split_map.get(task),
                        start_delay_s=(i * 3.0) if i < args.workers else 0.0,
                        blind_eval=bool(args.blind_eval),
                    )
                    for i, (task, var) in enumerate(pending_jobs)
                ]
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    _write_summary(results)
                    print(
                        f"[{sim_spec.id}] {r['task']} v{r['variant']}: success={r['success']} steps={r['steps']} wall={r['wall_s']}s | {r['failure_reason'][:90]}",
                        flush=True,
                    )
        out_f = _write_summary(results)
        n_ok = sum(1 for x in results if x["success"])
        print(f"DONE {sim_spec.id} route_a: {n_ok}/{len(results)} -> {out_f}", flush=True)
    finally:
        if cgn_proc is not None and cgn_proc.poll() is None:
            cgn_proc.terminate()
            try:
                cgn_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cgn_proc.kill()
                cgn_proc.wait()


if __name__ == "__main__":
    main()
