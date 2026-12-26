"""Real2Sim v3.0 Ascend NPU Dense Video Action & 3D Waypoint Tracker (Track V3-1).

Produces canonical `stage4_action_plan.json` (`schema_version = "real2sim_action_plan_v3.0"`)
strictly conforming to `ACTION_PLAN_SCHEMA_V30.md`.

Hard invariants enforced by design:
  1. ZERO ORACLE STATE READS: reads ONLY MuJoCo camera intrinsics/extrinsics
     (`cam_xpos`, `cam_xmat`, `cam_fovy`) from the Stage-3 frozen `scene.xml`.
     NEVER reads non-robot body/geom world positions (`xpos`, `geom_xpos`, `qpos`,
     `body_pos`, `geom_pos`) or calls `mj_ray` on scene objects.
  2. Dual backend: queries live Ascend NPU tracking service (`http://127.0.0.1:18470/api/track_action`,
     `tracker_backend = "npu_sam3_depth_lk"`) when available, and degrades cleanly to a
     deterministic pure-CPU OpenCV LK + Farneback + camera-ray fallback
     (`tracker_backend = "cpu_optical_flow_fallback"`) when offline or omitted.
  3. Zero per-video, per-object-name, or per-robot-name hardcoding.
  4. Strict fail-closed schema validation (`validate_action_plan_v30`) with `allow_nan=False`,
     strict JSON type checking (no implicit string/bool/float coercion), monotonic `t_norm in [0, 1]`,
     `uv_norm in [0, 1]^2` geometrically consistent with `xyz_m`, `peak_lift_height_m in [0.0, 0.45]`,
     and 64-hex SHA-256 bindings to both input video and frozen scene XML.

Waypoint provenance & bimanual ownership conventions:
  - Direct visual EE observations: `approach`, `retreat`, and `secondary_ee_waypoints_3d` are
    projected from tracked distal arm/hand tips; `grasp`, `lift`, `carry`, and `release` couple
    the gripper frame to the tracked 3D object trajectory with smooth clearance envelopes.
  - Deterministic bimanual arm-root ownership: whenever `arm_side == "bimanual"`,
    `ee_waypoints_3d` ALWAYS owns the image-left-rooted arm (observed from the disjoint
    left-half mask `u < 0.50` during `approach`/`retreat`, and coupled to the object target
    during `grasp`/`lift`/`carry`/`release`, which may cross the image midline `u = 0.50`),
    while `secondary_ee_waypoints_3d` ALWAYS owns the image-right-rooted arm (observed from
    the disjoint right-half mask `u >= 0.50`), independent of per-frame energy imbalance.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

SCHEMA_VERSION_V30 = "real2sim_action_plan_v3.0"

ALLOWED_COORDINATION_MODES = frozenset(
    {"single_arm", "bimanual_sync", "bimanual_handoff", "sequential_multi_step"}
)
ALLOWED_PRIMARY_ARM_SIDES = frozenset({"left", "right", "bimanual", "unknown"})
ALLOWED_STEP_ARM_SIDES = frozenset({"right", "left", "bimanual", "auto"})
ALLOWED_TRACKER_BACKENDS = frozenset({"npu_sam3_depth_lk", "cpu_optical_flow_fallback"})
ALLOWED_ACTION_PRIMITIVES = frozenset(
    {
        "pick_and_place",
        "place_into_container",
        "stack_on_object",
        "planar_push",
        "bimanual_handoff",
        "cloth_fold_or_wipe",
        "articulate_in_place",
    }
)
ALLOWED_GRASP_STYLES = frozenset(
    {"top_down_pinch", "side_pinch", "dexterous_power", "palm_push", "bimanual_pinch"}
)
ALLOWED_EE_PHASES = frozenset(
    {"approach", "pre_grasp", "grasp", "lift", "carry", "pre_place", "release", "retreat"}
)
ALLOWED_GRIP_STATES = frozenset({"open", "closing", "closed", "opening"})

CONTAINER_CUE_WORDS = ("basket", "bowl", "bin", "box", "crate", "tray", "cup", "mug", "container", "plate", "drawer", "pot")
STACK_CUE_WORDS = ("stack", "pile", "on top of", "tower")
CLOTH_CUE_WORDS = ("fold", "wipe", "cloth", "towel", "rag", "sponge", "napkin")
ARTICULATE_CUE_WORDS = ("open", "close", "lid", "cap", "twist", "unscrew", "pour", "press", "button", "handle")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_uniform_video_frames(
    video_path: str | Path,
    *,
    n_frames: int = 20,
    max_work_width: int = 320,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode `n_frames` uniformly spaced BGR frames using fast grab/retrieve with early-EOF recovery."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    if int(n_frames) < 2 or int(n_frames) > 48:
        raise ValueError(f"n_frames must be in [2, 48], got {n_frames}")
    if int(max_work_width) < 32:
        raise ValueError(f"max_work_width must be >= 32, got {max_work_width}")

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    prop_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if (not math.isfinite(fps)) or fps <= 0.0:
        fps = 20.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[np.ndarray] = []
    sampled_indices: list[int] = []
    actual_total = 0

    try:
        if prop_total >= 2:
            target_n = min(int(n_frames), prop_total)
            target_indices = sorted(
                set(np.rint(np.linspace(0, prop_total - 1, max(2, target_n))).astype(int).tolist())
            )
            idx_set = set(target_indices)
            max_idx = target_indices[-1]
            hit_early_eof = False
            for i in range(max_idx + 1):
                if not cap.grab():
                    hit_early_eof = True
                    break
                actual_total = i + 1
                if i in idx_set:
                    ok, fr = cap.retrieve()
                    if ok and fr is not None and fr.size > 0:
                        frames.append(fr)
                        sampled_indices.append(i)
            if hit_early_eof or len(frames) < 2 or (sampled_indices and sampled_indices[-1] != max_idx):
                cap.release()
                cap = cv2.VideoCapture(str(vp))
                all_frames: list[np.ndarray] = []
                while True:
                    ok, fr = cap.read()
                    if not ok or fr is None or fr.size == 0:
                        break
                    all_frames.append(fr)
                actual_total = len(all_frames)
                if actual_total >= 2:
                    picks = sorted(
                        set(
                            np.rint(np.linspace(0, actual_total - 1, min(int(n_frames), actual_total)))
                            .astype(int)
                            .tolist()
                        )
                    )
                    frames = [all_frames[k] for k in picks]
                    sampled_indices = picks
                else:
                    frames = all_frames
                    sampled_indices = list(range(actual_total))
        else:
            all_frames = []
            while True:
                ok, fr = cap.read()
                if not ok or fr is None or fr.size == 0:
                    break
                all_frames.append(fr)
            actual_total = len(all_frames)
            if actual_total >= 2:
                picks = sorted(
                    set(
                        np.rint(np.linspace(0, actual_total - 1, min(int(n_frames), actual_total)))
                        .astype(int)
                        .tolist()
                    )
                )
                frames = [all_frames[k] for k in picks]
                sampled_indices = picks
    finally:
        cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Video has fewer than 2 decodable frames: {vp} (decoded={len(frames)})")

    fh0, fw0 = frames[0].shape[:2]
    orig_w = fw0 if fw0 > 0 else orig_w
    orig_h = fh0 if fh0 > 0 else orig_h
    if orig_w <= 0 or orig_h <= 0:
        raise RuntimeError(f"Invalid video dimensions {orig_w}x{orig_h}")

    scale = min(1.0, float(max_work_width) / float(orig_w))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(24, int(round(orig_h * scale)))
    work_frames: list[np.ndarray] = []
    for fr in frames:
        if fr.ndim == 2:
            fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
        elif fr.shape[2] == 4:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGRA2BGR)
        if fr.shape[1] != work_w or fr.shape[0] != work_h:
            fr = cv2.resize(fr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        work_frames.append(np.ascontiguousarray(fr, dtype=np.uint8))

    total_est = actual_total if actual_total >= len(work_frames) else max(prop_total, len(work_frames))
    meta = {
        "path": str(vp),
        "source_video_sha256": sha256_file(vp),
        "width": int(orig_w),
        "height": int(orig_h),
        "work_width": int(work_w),
        "work_height": int(work_h),
        "fps": round(float(fps), 3),
        "total_frames": int(total_est),
        "sampled_frames": int(len(work_frames)),
        "sampled_indices": [int(i) for i in sampled_indices],
        "duration_s": round(float(total_est) / float(fps), 3),
    }
    return work_frames, meta


def load_mujoco_camera_calibration(
    scene_xml: str | Path,
    camera_name: str = "main",
    *,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Load ONLY camera intrinsics and extrinsics from a Stage-3 frozen MuJoCo scene.

    STRICTLY ZERO-ORACLE: reads only `cam_xpos`, `cam_xmat`, and `cam_fovy` after `mj_forward`.
    Never reads non-robot body/geom world positions or joint states.
    """
    if not _is_strict_int(width) or not _is_strict_int(height) or width < 16 or height < 16 or width > 8192 or height > 8192:
        raise ValueError(f"Invalid camera image dimensions: width={width!r}, height={height!r}")
    sp = Path(scene_xml)
    if not sp.is_file():
        raise FileNotFoundError(f"Scene XML not found: {sp}")

    model = mujoco.MjModel.from_xml_path(str(sp))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if model.ncam <= 0:
        raise ValueError(f"Scene XML defines zero cameras: {sp}")

    cam_names = [
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or f"cam_{i}")
        for i in range(model.ncam)
    ]

    # Resolve camera name strictly: exact match or explicit `<name> <-> <name>_cam` alias only.
    req_clean = str(camera_name).strip()
    if not req_clean:
        raise ValueError("camera_name must be a non-empty string")
    candidates_order = [req_clean]
    if not req_clean.endswith("_cam"):
        candidates_order.append(f"{req_clean}_cam")
    else:
        candidates_order.append(req_clean[:-4])

    chosen_id = -1
    for cand in candidates_order:
        if cand in cam_names:
            chosen_id = cam_names.index(cand)
            break
    if chosen_id < 0:
        raise ValueError(
            f"Requested camera {camera_name!r} not found in {sp}; available cameras: {cam_names}"
        )

    if hasattr(model, "cam_orthographic") and int(model.cam_orthographic[chosen_id]) != 0:
        raise ValueError(f"Orthographic camera {cam_names[chosen_id]!r} is not supported")
    if hasattr(model, "cam_sensorsize"):
        ss = np.asarray(model.cam_sensorsize[chosen_id], dtype=np.float64)
        if np.any(ss > 0.0):
            raise ValueError(f"Custom physical sensorsize on camera {cam_names[chosen_id]!r} is not supported: {ss.tolist()}")

    resolved_name = cam_names[chosen_id]
    cam_pos = np.array(data.cam_xpos[chosen_id], dtype=np.float64)
    cam_xmat = np.array(data.cam_xmat[chosen_id], dtype=np.float64).reshape(3, 3)
    fovy_deg = float(model.cam_fovy[chosen_id])
    if (not math.isfinite(fovy_deg)) or fovy_deg <= 5.0 or fovy_deg >= 175.0:
        raise ValueError(f"Invalid camera fovy_deg={fovy_deg!r} on camera {resolved_name!r}")

    w_span = float(max(width - 1, 1))
    h_span = float(max(height - 1, 1))
    fy = (0.5 * float(max(height, 1))) / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    return {
        "scene_sha256": sha256_file(sp),
        "camera_name": resolved_name,
        "camera_id": int(chosen_id),
        "cam_pos": cam_pos,
        "cam_xmat": cam_xmat,
        "fovy_deg": fovy_deg,
        "fx": fx,
        "fy": fy,
        "cx": 0.5 * w_span,
        "cy": 0.5 * h_span,
        "width": int(width),
        "height": int(height),
        "w_span": w_span,
        "h_span": h_span,
    }


def uv_to_world_ray(cam: dict[str, Any], u: float, v: float) -> np.ndarray:
    """Return unit 3D ray direction in MuJoCo world coordinates for normalized pixel `(u, v)`."""
    u_c = float(np.clip(u, 0.0, 1.0))
    v_c = float(np.clip(v, 0.0, 1.0))
    px = u_c * float(cam.get("w_span", max(cam["width"] - 1, 1)))
    py = v_c * float(cam.get("h_span", max(cam["height"] - 1, 1)))
    # MuJoCo camera frame: +x right, +y up, -z forward
    ray_cam = np.array(
        [(px - cam["cx"]) / cam["fx"], -(py - cam["cy"]) / cam["fy"], -1.0],
        dtype=np.float64,
    )
    ray_w = cam["cam_xmat"] @ ray_cam
    nrm = float(np.linalg.norm(ray_w))
    return ray_w / max(nrm, 1e-9)


def project_uv_to_plane_z(
    cam: dict[str, Any],
    u: float,
    v: float,
    z_plane: float,
    *,
    fallback_depth_m: float = 0.85,
) -> np.ndarray:
    """Intersect camera viewing ray `(u, v)` with horizontal plane `z = z_plane`."""
    cam_pos: np.ndarray = cam["cam_pos"]
    ray_w = uv_to_world_ray(cam, u, v)
    dz = float(ray_w[2])
    if abs(dz) > 1e-4:
        lam = (float(z_plane) - float(cam_pos[2])) / dz
        if 0.05 <= lam <= 6.5:
            pt = cam_pos + lam * ray_w
            pt[2] = float(z_plane)
            return pt
    # Near-horizontal ray fallback: project along ray at fallback optical depth
    pt = cam_pos + float(fallback_depth_m) * ray_w
    pt[2] = float(z_plane)
    return pt


def project_uv_at_optical_depth(
    cam: dict[str, Any],
    u: float,
    v: float,
    optical_depth_m: float,
    *,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Unproject `(u, v)` at given camera-forward optical depth `Z_cam` into world coordinates."""
    u_c = float(np.clip(u, 0.0, 1.0))
    v_c = float(np.clip(v, 0.0, 1.0))
    px = u_c * float(cam.get("w_span", max(cam["width"] - 1, 1)))
    py = v_c * float(cam.get("h_span", max(cam["height"] - 1, 1)))
    z_opt = float(np.clip(optical_depth_m, 0.08, 6.0))
    pt_cam = np.array(
        [((px - cam["cx"]) / cam["fx"]) * z_opt, -((py - cam["cy"]) / cam["fy"]) * z_opt, -z_opt],
        dtype=np.float64,
    )
    pt_w = cam["cam_pos"] + (cam["cam_xmat"] @ pt_cam)
    pt_w[2] = float(np.clip(pt_w[2], z_min, z_max))
    return pt_w


def world_xyz_to_uv(cam: dict[str, Any], xyz: np.ndarray) -> list[float]:
    """Project 3D MuJoCo world coordinate back to clamped normalized image `(u, v)`."""
    rel = np.asarray(xyz, dtype=np.float64) - cam["cam_pos"]
    pt_cam = cam["cam_xmat"].T @ rel
    z_fwd = max(-float(pt_cam[2]), 1e-4)
    px = cam["cx"] + cam["fx"] * (float(pt_cam[0]) / z_fwd)
    py = cam["cy"] - cam["fy"] * (float(pt_cam[1]) / z_fwd)
    u = float(np.clip(px / float(cam.get("w_span", max(cam["width"] - 1, 1))), 0.0, 1.0))
    v = float(np.clip(py / float(cam.get("h_span", max(cam["height"] - 1, 1))), 0.0, 1.0))
    return [round(u, 4), round(v, 4)]


def optical_depth_of_world_pt(cam: dict[str, Any], xyz: np.ndarray) -> float:
    """Return positive forward optical depth `Z_cam` of a 3D world point."""
    rel = np.asarray(xyz, dtype=np.float64) - cam["cam_pos"]
    pt_cam = cam["cam_xmat"].T @ rel
    return float(max(-pt_cam[2], 0.12))


def _distal_tip_from_mask_cpu(mask: np.ndarray, root_side: str) -> tuple[float, float] | None:
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if ys.size < 12:
        return None
    u_arr = xs.astype(np.float64) / float(max(w - 1, 1))
    v_arr = ys.astype(np.float64) / float(max(h - 1, 1))
    if root_side == "left":
        score = u_arr - 0.15 * v_arr
    elif root_side == "right":
        score = (1.0 - u_arr) - 0.15 * v_arr
    elif root_side == "top":
        score = v_arr
    else:
        score = np.minimum(np.minimum(u_arr, 1.0 - u_arr), np.minimum(v_arr, 1.0 - v_arr))
    cut = float(np.percentile(score, 92))
    sel = score >= cut
    if not sel.any():
        return float(u_arr.mean()), float(v_arr.mean())
    return float(np.median(u_arr[sel])), float(np.median(v_arr[sel]))


def _compute_cpu_motion_and_tracking(
    frames_bgr: list[np.ndarray],
    object_queries: list[dict[str, Any]],
    *,
    fb_err_thresh_px: float = 2.0,
) -> dict[str, Any]:
    """Pure-CPU deterministic dense motion, bidirectional LK, and object/EE trajectory tracker."""
    t0 = time.perf_counter()
    T = len(frames_bgr)
    wh, ww = frames_bgr[0].shape[:2]

    # 1. Dense Farneback optical flow at compact 160x120 resolution
    fw = min(ww, 160)
    fh = max(64, int(round(float(fw) * float(wh) / float(max(ww, 1)))))
    grays_w = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    grays_s = [cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA) for g in grays_w]

    mags_s = np.zeros((T - 1, fh, fw), dtype=np.float32)
    diff_s = np.zeros((T - 1, fh, fw), dtype=np.float32)
    for ti in range(T - 1):
        fl = cv2.calcOpticalFlowFarneback(grays_s[ti], grays_s[ti + 1], None, 0.5, 2, 13, 2, 5, 1.1, 0)
        mags_s[ti] = np.hypot(fl[:, :, 0], fl[:, :, 1])
        diff_s[ti] = cv2.GaussianBlur(
            np.abs(grays_s[ti + 1].astype(np.float32) - grays_s[ti].astype(np.float32)), (5, 5), 0
        )

    # Combined flow + brightness-change gate rejects pure i.i.d. sensor noise
    flow_noise = float(np.percentile(mags_s, 75)) + 0.55
    diff_med = float(np.median(diff_s))
    diff_mad = float(np.median(np.abs(diff_s - diff_med)))
    diff_thr = max(7.0, diff_med + 4.5 * max(diff_mad, 0.8))
    act_flow = np.where((mags_s > flow_noise) & (diff_s > diff_thr), mags_s - flow_noise, 0.0).astype(np.float32)

    # 2. Bidirectional forward-backward consistent Lucas-Kanade grid tracking
    step = max(12, ww // 18)
    xs_g = np.arange(step // 2, ww - step // 2 + 1, step, dtype=np.float32)
    ys_g = np.arange(step // 2, wh - step // 2 + 1, step, dtype=np.float32)
    gx, gy = np.meshgrid(xs_g, ys_g)
    pts0 = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    n_pts = pts0.shape[0]
    tracks_xy = np.zeros((n_pts, T, 2), dtype=np.float32)
    visible = np.zeros((n_pts, T), dtype=bool)
    tracks_xy[:, 0, :] = pts0
    visible[:, 0] = True
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
    )
    fb_errs: list[float] = []
    scale_to_640 = 640.0 / float(max(ww, 1))
    fb_work_thr = float(fb_err_thresh_px) / max(scale_to_640, 1.0)
    for ti in range(T - 1):
        alive = visible[:, ti]
        if not alive.any():
            break
        p_cur = tracks_xy[alive, ti, :].reshape(-1, 1, 2)
        p_fwd, st_f, _ = cv2.calcOpticalFlowPyrLK(grays_w[ti], grays_w[ti + 1], p_cur, None, **lk_params)
        p_bwd, st_b, _ = cv2.calcOpticalFlowPyrLK(grays_w[ti + 1], grays_w[ti], p_fwd, None, **lk_params)
        err = np.linalg.norm((p_bwd - p_cur).reshape(-1, 2), axis=1)
        dst = p_fwd.reshape(-1, 2)
        ok = (
            (st_f.reshape(-1) == 1)
            & (st_b.reshape(-1) == 1)
            & np.isfinite(dst).all(axis=1)
            & (err < fb_work_thr)
            & (dst[:, 0] >= 0.0)
            & (dst[:, 0] < float(ww))
            & (dst[:, 1] >= 0.0)
            & (dst[:, 1] < float(wh))
        )
        alive_idx = np.flatnonzero(alive)
        keep_idx = alive_idx[ok]
        tracks_xy[keep_idx, ti + 1, :] = dst[ok]
        visible[keep_idx, ti + 1] = True
        if ok.any():
            fb_errs.extend((err[ok] * scale_to_640).tolist())

    # 3. Illumination-normalized Lab stack at 160x120 for per-object temporal step-fit & appearance tracking
    small_bgr = [cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA) for f in frames_bgr]
    ls0 = cv2.cvtColor(small_bgr[0], cv2.COLOR_BGR2LAB).astype(np.float32)
    labs = np.empty((T, fh, fw, 3), dtype=np.float32)
    for ti in range(T):
        lf = cv2.cvtColor(small_bgr[ti], cv2.COLOR_BGR2LAB).astype(np.float32)
        sh_c = np.median((lf - ls0).reshape(-1, 3), axis=0)
        labs[ti] = lf - sh_c[None, None, :]
    ls_n = labs[0]
    le_n = labs[-1]

    # Per-object temporal departure/arrival step-fit + motion/Lab mid-flight tracking
    tracked_objects: list[dict[str, Any]] = []
    yy_s, xx_s = np.mgrid[0:fh, 0:fw]
    uu_s = xx_s.astype(np.float32) / float(max(fw - 1, 1))
    vv_s = yy_s.astype(np.float32) / float(max(fh - 1, 1))

    for q in object_queries:
        src_uv = q.get("src_uv")
        if not src_uv or len(src_uv) < 2:
            continue
        su = float(np.clip(src_uv[0], 0.0, 1.0))
        sv = float(np.clip(src_uv[1], 0.0, 1.0))
        dst_uv = q.get("dst_uv")
        du, dv = (float(np.clip(dst_uv[0], 0.0, 1.0)), float(np.clip(dst_uv[1], 0.0, 1.0))) if (dst_uv and len(dst_uv) >= 2) else (su, sv)

        sx = int(np.clip(round(su * (fw - 1)), 0, fw - 1))
        sy = int(np.clip(round(sv * (fh - 1)), 0, fh - 1))
        dx = int(np.clip(round(du * (fw - 1)), 0, fw - 1))
        dy = int(np.clip(round(dv * (fh - 1)), 0, fh - 1))

        rad = 4
        p_src_0 = labs[0, max(0, sy - rad) : min(fh, sy + rad + 1), max(0, sx - rad) : min(fw, sx + rad + 1)]
        p_src_end = labs[-1, max(0, sy - rad) : min(fh, sy + rad + 1), max(0, sx - rad) : min(fw, sx + rad + 1)]
        obj_lab = p_src_0.mean(axis=(0, 1))
        d_src_s = np.array(
            [
                float(np.linalg.norm(labs[t, max(0, sy - rad) : min(fh, sy + rad + 1), max(0, sx - rad) : min(fw, sx + rad + 1)] - p_src_0, axis=2).mean())
                for t in range(T)
            ],
            dtype=np.float32,
        )
        d_src_e = np.array(
            [
                float(np.linalg.norm(labs[t, max(0, sy - rad) : min(fh, sy + rad + 1), max(0, sx - rad) : min(fw, sx + rad + 1)] - p_src_end, axis=2).mean())
                for t in range(T)
            ],
            dtype=np.float32,
        )
        se_src = max(float(np.linalg.norm(p_src_end - p_src_0, axis=2).mean()), 12.0)
        best_dep_t, best_dep_err = max(1, T // 5), float("inf")
        for ts in range(1, max(2, T - 1)):
            e_ts = (
                float(np.minimum(d_src_s[:ts], 1.15 * se_src).sum())
                + float(np.minimum(d_src_e[ts:], 1.15 * se_src).sum())
            ) / float(T)
            if e_ts < best_dep_err:
                best_dep_err = e_ts
                best_dep_t = ts

        p_dst_0 = labs[0, max(0, dy - rad) : min(fh, dy + rad + 1), max(0, dx - rad) : min(fw, dx + rad + 1)]
        p_dst_end = labs[-1, max(0, dy - rad) : min(fh, dy + rad + 1), max(0, dx - rad) : min(fw, dx + rad + 1)]
        d_dst_s = np.array(
            [
                float(np.linalg.norm(labs[t, max(0, dy - rad) : min(fh, dy + rad + 1), max(0, dx - rad) : min(fw, dx + rad + 1)] - p_dst_0, axis=2).mean())
                for t in range(T)
            ],
            dtype=np.float32,
        )
        d_dst_e = np.array(
            [
                float(np.linalg.norm(labs[t, max(0, dy - rad) : min(fh, dy + rad + 1), max(0, dx - rad) : min(fw, dx + rad + 1)] - p_dst_end, axis=2).mean())
                for t in range(T)
            ],
            dtype=np.float32,
        )
        se_dst = max(float(np.linalg.norm(p_dst_end - p_dst_0, axis=2).mean()), 12.0)
        best_arr_t, best_arr_err = min(T - 1, best_dep_t + max(2, T // 5)), float("inf")
        for ts in range(max(1, best_dep_t), T):
            e_ts = (
                float(np.minimum(d_dst_s[:ts], 1.15 * se_dst).sum())
                + float(np.minimum(d_dst_e[ts:], 1.15 * se_dst).sum())
            ) / float(T)
            if e_ts < best_arr_err:
                best_arr_err = e_ts
                best_arr_t = ts
        if best_arr_t <= best_dep_t:
            best_arr_t = min(T - 1, best_dep_t + 2)

        # Mid-flight corridor tracking using dense flow + object Lab color similarity
        chord_uv = math.hypot(du - su, dv - sv)
        u_pad = max(0.08, min(0.18, 0.38 * chord_uv))
        v_up_pad = max(0.14, min(0.34, 0.90 * chord_uv))
        v_dn_pad = max(0.06, min(0.12, 0.25 * chord_uv))
        u_lo = max(0.0, min(su, du) - u_pad)
        u_hi = min(1.0, max(su, du) + u_pad)
        v_lo = max(0.0, min(sv, dv) - v_up_pad)
        v_hi = min(1.0, max(sv, dv) + v_dn_pad)
        corridor = (uu_s >= u_lo) & (uu_s <= u_hi) & (vv_s >= v_lo) & (vv_s <= v_hi)

        uv_seq: list[list[float]] = []
        conf_seq: list[float] = []
        prev_u, prev_v = su, sv
        for ti in range(T):
            if ti <= max(0, best_dep_t - 1):
                uv_seq.append([round(su, 4), round(sv, 4)])
                conf_seq.append(0.90)
                prev_u, prev_v = su, sv
            elif ti >= best_arr_t:
                uv_seq.append([round(du, 4), round(dv, 4)])
                conf_seq.append(0.90)
                prev_u, prev_v = du, dv
            else:
                fm = act_flow[min(ti, T - 2)]
                if ti > 0:
                    fm = np.maximum(fm, act_flow[min(ti - 1, T - 2)])
                fm_b = cv2.GaussianBlur(fm, (9, 9), 0)
                fmax = float(fm_b[corridor].max()) if corridor.any() else 0.0
                if fmax < 0.8:
                    # Strictly dwell on quiescent mid-flight frames instead of inventing motion
                    uv_seq.append([round(prev_u, 4), round(prev_v, 4)])
                    conf_seq.append(0.65)
                else:
                    fn = fm_b / max(fmax, 1e-6)
                    col_sim = np.exp(-np.linalg.norm(labs[ti] - obj_lab[None, None, :], axis=2) / 28.0)
                    dist_p = np.hypot(uu_s - prev_u, vv_s - prev_v)
                    sc = 0.62 * col_sim + 0.38 * fn - 0.50 * dist_p
                    active_corridor = corridor & (fn >= 0.12)
                    mask_use = active_corridor if active_corridor.any() else corridor
                    sc = np.where(mask_use, sc, -1e6)
                    py_m, px_m = np.unravel_index(int(np.argmax(sc)), sc.shape)
                    cur_u = float(px_m) / float(max(fw - 1, 1))
                    cur_v = float(py_m) / float(max(fh - 1, 1))
                    uv_seq.append([round(cur_u, 4), round(cur_v, 4)])
                    conf_seq.append(round(float(np.clip(0.50 + 0.40 * fn[py_m, px_m], 0.45, 0.95)), 4))
                    prev_u, prev_v = cur_u, cur_v

        tracked_objects.append(
            {
                "object_index": int(q.get("object_index", 0)),
                "t_depart_idx": int(best_dep_t),
                "t_arrive_idx": int(best_arr_t),
                "t_depart_norm": round(float(best_dep_t) / float(max(T - 1, 1)), 4),
                "t_arrive_norm": round(float(best_arr_t) / float(max(T - 1, 1)), 4),
                "src_sem_change": round(float(se_src / 100.0), 4),
                "uv_per_frame": uv_seq,
                "conf_per_frame": conf_seq,
            }
        )

    # 4. Left / Right / Top arm energy & distal end-effector tip trajectories
    left_half = uu_s < 0.50
    right_half = uu_s >= 0.50
    top_band = vv_s < 0.22
    left_energy = [round(float(act_flow[t][left_half].sum()), 2) for t in range(T - 1)]
    right_energy = [round(float(act_flow[t][right_half].sum()), 2) for t in range(T - 1)]
    top_energy = [round(float(act_flow[t][top_band].sum()), 2) for t in range(T - 1)]

    ee_left_uv: list[list[float] | None] = []
    ee_right_uv: list[list[float] | None] = []
    ee_top_uv: list[list[float] | None] = []
    for ti in range(T):
        fm = act_flow[min(ti, T - 2)]
        if 0 < ti < T - 1:
            fm = np.maximum(act_flow[ti - 1], act_flow[ti])
        thr = max(0.8, float(np.percentile(fm, 90)))
        mot = fm >= thr
        tl = _distal_tip_from_mask_cpu(mot & (uu_s < 0.50), "left") if int((mot & (uu_s < 0.50)).sum()) >= 12 else None
        tr = _distal_tip_from_mask_cpu(mot & (uu_s >= 0.50), "right") if int((mot & (uu_s >= 0.50)).sum()) >= 12 else None
        tt = _distal_tip_from_mask_cpu(mot, "top") if int(mot.sum()) >= 12 else None
        ee_left_uv.append([round(tl[0], 4), round(tl[1], 4)] if tl is not None else None)
        ee_right_uv.append([round(tr[0], 4), round(tr[1], 4)] if tr is not None else None)
        ee_top_uv.append([round(tt[0], 4), round(tt[1], 4)] if tt is not None else None)

    return {
        "ok": True,
        "backend": "cpu_optical_flow_fallback",
        "device": "cpu",
        "model": "opencv_farneback_lk",
        "depth_service_used": False,
        "sam3_service_used": False,
        "num_frames": T,
        "tracked_objects": tracked_objects,
        "object_keyframe_depths": {},
        "semantic_change_blobs": [],
        "ee_tracks_uv": {"left": ee_left_uv, "right": ee_right_uv, "top": ee_top_uv},
        "arm_energy_per_step": {"left": left_energy, "right": right_energy, "top": top_energy},
        "depth_meta": {},
        "timing_s": {"total_s": round(time.perf_counter() - t0, 4)},
        "act_flow": act_flow,
        "lk_mean_fb_err_px": round(float(np.mean(fb_errs)), 4) if fb_errs else 0.0,
    }


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _validate_npu_service_response(out: Any, expected_T: int) -> bool:
    """Strictly validate NPU tracking HTTP payload before accepting it over CPU fallback."""
    if not isinstance(out, dict) or out.get("ok") is not True:
        return False
    if out.get("num_frames") != expected_T or not _is_strict_int(out.get("num_frames")):
        return False
    # Require genuine NPU execution before labeling backend `npu_sam3_depth_lk`
    dev = out.get("device")
    if out.get("backend") != "npu_sam3_depth_lk":
        return False
    if not (isinstance(dev, str) and dev.startswith("npu")) or (out.get("npu_active") is not True):
        return False

    # Validate optional `object_keyframe_depths` consumed downstream before crossing fallback boundary
    okd = out.get("object_keyframe_depths")
    if okd is not None:
        if not isinstance(okd, dict):
            return False
        for k, v in okd.items():
            if not isinstance(k, (str, int)) or not isinstance(v, dict):
                return False
            for dk in ("start_m", "mid_m", "end_m"):
                dv = v.get(dk)
                if dv is not None and not _is_finite_num(dv):
                    return False
            mt = v.get("mid_t_idx")
            if mt is not None and not (_is_strict_int(mt) and 0 <= mt < expected_T):
                return False

    tobjs = out.get("tracked_objects")
    if not isinstance(tobjs, list):
        return False
    for to in tobjs:
        if not isinstance(to, dict):
            return False
        if not (_is_strict_int(to.get("object_index")) and to["object_index"] >= 0):
            return False
        for ik in ("t_depart_idx", "t_arrive_idx"):
            iv = to.get(ik)
            if not (_is_strict_int(iv) and 0 <= iv < expected_T):
                return False
        for fk in ("t_depart_norm", "t_arrive_norm", "src_sem_change"):
            if not _is_finite_num(to.get(fk)):
                return False
        uv_seq = to.get("uv_per_frame")
        conf_seq = to.get("conf_per_frame")
        if not isinstance(uv_seq, list) or len(uv_seq) != expected_T:
            return False
        if not isinstance(conf_seq, list) or len(conf_seq) != expected_T:
            return False
        for uv in uv_seq:
            if not isinstance(uv, list) or len(uv) != 2:
                return False
            if not all(_is_finite_num(c) and 0.0 <= float(c) <= 1.0 for c in uv):
                return False
        if not all(_is_finite_num(c) and 0.0 <= float(c) <= 1.0 for c in conf_seq):
            return False

    ee_tracks = out.get("ee_tracks_uv")
    if not isinstance(ee_tracks, dict):
        return False
    for side in ("left", "right", "top"):
        tr = ee_tracks.get(side)
        if not isinstance(tr, list) or len(tr) != expected_T:
            return False
        for pt in tr:
            if pt is None:
                continue
            if not isinstance(pt, list) or len(pt) != 2:
                return False
            if not all(_is_finite_num(c) and 0.0 <= float(c) <= 1.0 for c in pt):
                return False
    return True


def _call_npu_tracker_service(
    tracker_url: str,
    frames_bgr: list[np.ndarray],
    meta: dict[str, Any],
    fovy_deg: float,
    object_queries: list[dict[str, Any]],
    *,
    timeout_s: float = 25.0,
) -> dict[str, Any] | None:
    """POST sampled frames & object queries to the Ascend NPU tracking service (`18470`)."""
    if not tracker_url:
        return None
    try:
        frames_b64: list[str] = []
        for fr in frames_bgr:
            ok, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                return None
            frames_b64.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        body = {
            "frames_b64": frames_b64,
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "fps": float(meta["fps"]),
            "duration_s": float(meta["duration_s"]),
            "fovy_deg": float(fovy_deg),
            "sampled_indices": meta.get("sampled_indices"),
            "object_queries": object_queries,
            "use_depth_service": True,
            "use_sam3_service": True,
        }
        req = urllib.request.Request(
            f"{tracker_url.rstrip('/')}/api/track_action",
            data=json.dumps(body, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        if _validate_npu_service_response(out, len(frames_bgr)):
            return out
        return None
    except Exception:
        return None


def _compute_arm_side_for_window(
    act_flow: np.ndarray,
    t_lo: int,
    t_hi: int,
) -> tuple[str, float, dict[str, Any]]:
    """Determine active arm side & bilateral activity strictly within frame interval `[t_lo, t_hi]`."""
    Tm1, fh, fw = act_flow.shape
    a = max(0, min(t_lo, Tm1 - 1))
    b = max(a + 1, min(t_hi, Tm1))
    sub = act_flow[a:b]  # (K, fh, fw)
    tot = float(sub.sum())
    if tot < 25.0:
        return "auto", 0.50, {"total_e": tot, "sim_two_blob_frames": 0, "left_share": 0.5, "right_share": 0.5, "top_share": 0.0}

    yy, xx = np.mgrid[0:fh, 0:fw]
    uu = xx.astype(np.float32) / float(max(fw - 1, 1))
    vv = yy.astype(np.float32) / float(max(fh - 1, 1))

    top_root = vv < 0.16
    left_root = (~top_root) & ((uu < 0.18) | ((uu < 0.44) & (vv > 0.78)))
    right_root = (~top_root) & ((uu > 0.82) | ((uu > 0.56) & (vv > 0.78)))

    e_l_root = float(sub[:, left_root].sum())
    e_r_root = float(sub[:, right_root].sum())
    e_t_root = float(sub[:, top_root].sum())
    root_tot = e_l_root + e_r_root + e_t_root
    l_root_sh = e_l_root / max(root_tot, 1e-6)
    r_root_sh = e_r_root / max(root_tot, 1e-6)
    t_root_sh = e_t_root / max(root_tot, 1e-6)

    e_l_half = float(sub[:, uu < 0.50].sum())
    e_r_half = float(sub[:, uu >= 0.50].sum())
    l_half_sh = e_l_half / max(tot, 1e-6)
    r_half_sh = e_r_half / max(tot, 1e-6)

    # Count frames with two well-separated simultaneous moving blobs on left and right
    sim_two = 0
    k_frames = sub.shape[0]
    first_half_l, first_half_r = 0.0, 0.0
    second_half_l, second_half_r = 0.0, 0.0
    mid_k = max(1, k_frames // 2)
    for idx in range(k_frames):
        fm = sub[idx]
        if idx < mid_k:
            first_half_l += float(fm[uu < 0.50].sum())
            first_half_r += float(fm[uu >= 0.50].sum())
        else:
            second_half_l += float(fm[uu < 0.50].sum())
            second_half_r += float(fm[uu >= 0.50].sum())
        fmax = float(fm.max())
        if fmax < 1.2:
            continue
        bw = (fm >= max(0.8, 0.25 * fmax)).astype(np.uint8)
        nl, _, st, cent = cv2.connectedComponentsWithStats(bw, connectivity=8)
        l_blobs, r_blobs = [], []
        for ci in range(1, nl):
            ar = int(st[ci, cv2.CC_STAT_AREA])
            if ar < 10:
                continue
            cx = float(cent[ci, 0]) / float(max(fw - 1, 1))
            if cx < 0.44:
                l_blobs.append((cx, ar))
            elif cx > 0.56:
                r_blobs.append((cx, ar))
        if l_blobs and r_blobs:
            bl = max(l_blobs, key=lambda x: x[1])
            br = max(r_blobs, key=lambda x: x[1])
            if (br[0] - bl[0]) >= 0.22:
                sim_two += 1

    has_root = root_tot > max(15.0, 0.04 * tot)
    # Detect sequential handoff: requires genuinely BOTH left & right arm roots active
    # (prevents a single top-mounted or single-side arm crossing u=0.50 from triggering handoff!)
    fh_l_sh = first_half_l / max(first_half_l + first_half_r, 1e-6)
    sh_l_sh = second_half_l / max(second_half_l + second_half_r, 1e-6)
    both_roots_present = bool(has_root and min(l_root_sh, r_root_sh) >= 0.16 and t_root_sh < 0.38)
    handoff_swap = bool(
        both_roots_present
        and k_frames >= 4
        and ((fh_l_sh >= 0.72 and sh_l_sh <= 0.28) or (fh_l_sh <= 0.28 and sh_l_sh >= 0.72))
        and min(l_half_sh, r_half_sh) >= 0.20
    )

    # Support both symmetric bimanual AND asymmetric hold-and-manipulate (supporting hand ~14-22% energy).
    # When border arm roots are clearly visible (`has_root`), require BOTH left and right roots to be
    # present so a single arm reaching across the midline never falsely triggers `bimanual`.
    sim_two_allowed = (not has_root) or (min(l_root_sh, r_root_sh) >= 0.10)
    bimanual = bool(
        (both_roots_present and min(l_half_sh, r_half_sh) >= 0.14)
        or (sim_two_allowed and sim_two >= max(2, k_frames // 4) and min(l_half_sh, r_half_sh) >= 0.18 and t_root_sh < 0.40)
    )
    if bimanual:
        bal = min(l_half_sh, r_half_sh) / max(max(l_half_sh, r_half_sh), 1e-6)
        side = "bimanual"
        conf = float(np.clip(0.58 + 0.36 * bal, 0.58, 0.96))
    elif has_root and t_root_sh >= 0.36 and min(l_root_sh, r_root_sh) < 0.16:
        side = "auto"
        conf = float(np.clip(0.60 + 0.32 * t_root_sh, 0.60, 0.94))
    else:
        if has_root and (l_root_sh + r_root_sh) >= 0.35:
            lr_l = l_root_sh / max(l_root_sh + r_root_sh, 1e-6)
            lr_r = r_root_sh / max(l_root_sh + r_root_sh, 1e-6)
            sc_l = 0.65 * lr_l + 0.35 * l_half_sh
            sc_r = 0.65 * lr_r + 0.35 * r_half_sh
        else:
            sc_l, sc_r = l_half_sh, r_half_sh
        if sc_l >= 0.62:
            side = "left"
            conf = float(np.clip(0.55 + 0.42 * min(1.0, (sc_l - 0.5) * 2.0), 0.55, 0.96))
        elif sc_r >= 0.62:
            side = "right"
            conf = float(np.clip(0.55 + 0.42 * min(1.0, (sc_r - 0.5) * 2.0), 0.55, 0.96))
        else:
            side = "auto"
            conf = 0.62

    diag = {
        "total_e": round(tot, 2),
        "sim_two_blob_frames": int(sim_two),
        "left_share": round(l_half_sh, 4),
        "right_share": round(r_half_sh, 4),
        "left_root_share": round(l_root_sh, 4),
        "right_root_share": round(r_root_sh, 4),
        "top_root_share": round(t_root_sh, 4),
        "handoff_swap": handoff_swap,
    }
    return side, round(conf, 4), diag


def _compute_arc_ratio_2d(uv_pts: list[list[float]], width: int, height: int) -> tuple[float, float]:
    """Compute upward chord arc_height_ratio and unsigned perpendicular arc ratio in image pixels."""
    if len(uv_pts) < 3:
        return 0.0, 0.0
    pts = np.array([[p[0] * width, p[1] * height] for p in uv_pts], dtype=np.float64)
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    clen = float(np.linalg.norm(chord))
    if clen < 5.0:
        return 0.0, 0.0
    u_c = chord / clen
    rel = pts - p0[None, :]
    proj_s = np.clip(rel @ u_c, 0.0, clen)
    foot = p0[None, :] + proj_s[:, None] * u_c[None, :]
    # Upward lift = image -y above projected foot on chord
    up_lift = float(np.max(foot[:, 1] - pts[:, 1]))
    perp = float(np.max(np.linalg.norm(pts - foot, axis=1)))
    return max(0.0, up_lift / clen), max(0.0, perp / clen)


def _interpolate_missing_uv(track: list[list[float] | None], fallback_uv: list[float]) -> list[list[float]]:
    """Fill None entries in a per-frame `(u, v)` track smoothly without inventing drift."""
    T = len(track)
    out = [list(p) if p is not None else None for p in track]
    valid_ids = [i for i, p in enumerate(out) if p is not None]
    if not valid_ids:
        return [list(fallback_uv) for _ in range(T)]
    first_i = valid_ids[0]
    for i in range(0, first_i):
        out[i] = list(out[first_i])  # type: ignore[arg-type]
    last_i = valid_ids[-1]
    for i in range(last_i + 1, T):
        out[i] = list(out[last_i])  # type: ignore[arg-type]
    for k in range(len(valid_ids) - 1):
        ia, ib = valid_ids[k], valid_ids[k + 1]
        if ib - ia <= 1:
            continue
        pa = np.array(out[ia], dtype=np.float64)
        pb = np.array(out[ib], dtype=np.float64)
        for j in range(ia + 1, ib):
            a = float(j - ia) / float(ib - ia)
            p = (1.0 - a) * pa + a * pb
            out[j] = [round(float(p[0]), 4), round(float(p[1]), 4)]
    return [p for p in out if p is not None]


def _build_object_queries_from_auto_vision(
    auto_vision: dict[str, Any],
    ref_w: int,
    ref_h: int,
) -> list[dict[str, Any]]:
    """Extract normalized frame-0 object queries from `stage4_auto_vision.json`."""
    queries: list[dict[str, Any]] = []
    objs = auto_vision.get("objects") or []
    av_res = auto_vision.get("reference_resolution") or [ref_w, ref_h]
    aw = float(max(int(av_res[0]) - 1, 1))
    ah = float(max(int(av_res[1]) - 1, 1))
    for idx, obj in enumerate(objs):
        spx = obj.get("source_px")
        dpx = obj.get("destination_px")
        bbox = obj.get("bbox_xywh")
        src_uv = (
            [
                round(float(np.clip(float(spx[0]) / aw, 0.0, 1.0)), 4),
                round(float(np.clip(float(spx[1]) / ah, 0.0, 1.0)), 4),
            ]
            if (spx and len(spx) >= 2 and all(math.isfinite(float(v)) for v in spx[:2]))
            else None
        )
        dst_uv = (
            [
                round(float(np.clip(float(dpx[0]) / aw, 0.0, 1.0)), 4),
                round(float(np.clip(float(dpx[1]) / ah, 0.0, 1.0)), 4),
            ]
            if (dpx and len(dpx) >= 2 and all(math.isfinite(float(v)) for v in dpx[:2]))
            else None
        )
        bbox_uv = (
            [
                round(float(np.clip(float(bbox[0]) / aw, 0.0, 1.0)), 4),
                round(float(np.clip(float(bbox[1]) / ah, 0.0, 1.0)), 4),
                round(float(np.clip((float(bbox[0]) + float(bbox[2])) / aw, 0.0, 1.0)), 4),
                round(float(np.clip((float(bbox[1]) + float(bbox[3])) / ah, 0.0, 1.0)), 4),
            ]
            if (bbox and len(bbox) >= 4 and all(math.isfinite(float(v)) for v in bbox[:4]))
            else None
        )
        if src_uv is None:
            continue
        queries.append(
            {
                "object_index": int(idx),
                "src_uv": src_uv,
                "dst_uv": dst_uv,
                "bbox_uv": bbox_uv,
                "extent_xyz": obj.get("extent_xyz"),
                "source_xyz_hint": obj.get("source_xyz"),
                "destination_xyz_hint": obj.get("destination_xyz"),
                "vacated_score": float(obj.get("vacated_score") or 0.0),
                "pixels": int(obj.get("pixels") or 0),
            }
        )
    return queries


def _deduplicate_co_moving_objects(
    tracked_objs: list[dict[str, Any]],
    query_by_idx: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge duplicate fragment clusters that belong to the same single object moving simultaneously.

    Preserves distinct sequential objects (separated in space OR separated in departure/arrival time).
    """
    if len(tracked_objs) <= 1:
        return list(tracked_objs)

    def _salience(to: dict[str, Any]) -> float:
        q = query_by_idx.get(to["object_index"], {})
        ext = q.get("extent_xyz") or [0.03, 0.03, 0.03]
        vol = float(max(ext[0], 0.01) * max(ext[1], 0.01) * max(ext[2], 0.01))
        return float(q.get("vacated_score", 0.0)) + 25.0 * vol + 0.0005 * float(q.get("pixels", 0))

    ordered = sorted(tracked_objs, key=_salience, reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        c_src = cand["uv_per_frame"][0]
        c_dst = cand["uv_per_frame"][-1]
        is_dup = False
        for prev in kept:
            p_src = prev["uv_per_frame"][0]
            p_dst = prev["uv_per_frame"][-1]
            d_src = math.hypot(c_src[0] - p_src[0], c_src[1] - p_src[1])
            d_dst = math.hypot(c_dst[0] - p_dst[0], c_dst[1] - p_dst[1])
            c_dep, c_arr = float(cand["t_depart_norm"]), float(cand["t_arrive_norm"])
            p_dep, p_arr = float(prev["t_depart_norm"]), float(prev["t_arrive_norm"])
            dt_dep = abs(c_dep - p_dep)
            dt_arr = abs(c_arr - p_arr)
            # Strict temporal-overlap deduplication: merge spatially co-located fragments ONLY when
            # their active motion intervals truly overlap (`c_arr >= p_dep and p_arr >= c_dep`).
            # Disjoint repeated transfers (e.g. [0.08, 0.24] and [0.35, 0.50]) are ALWAYS preserved!
            intervals_overlap = (c_arr >= p_dep) and (p_arr >= c_dep)
            if (d_src < 0.13 and d_dst < 0.13 and intervals_overlap) or (
                d_src < 0.16 and d_dst < 0.16 and intervals_overlap and dt_dep <= 0.20 and dt_arr <= 0.20
            ):
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    # Sort remaining distinct steps in chronological execution order!
    kept.sort(key=lambda x: (float(x["t_depart_norm"]), float(x["t_arrive_norm"]), int(x["object_index"])))
    return kept


def _classify_primitive_and_grasp(
    *,
    relocated: bool,
    arc_ratio: float,
    perp_ratio: float,
    peak_lift_m: float,
    arm_side: str,
    handoff_swap: bool,
    step_count: int,
    shared_stack_dest: bool,
    dst_z_elevated: bool,
    extent_xyz: list[float] | None,
    action_text: str,
    top_root_share: float,
) -> tuple[str, float, str, bool]:
    """Classify canonical v3.0 `action_primitive`, confidence, `grasp_style`, and `target_container_present`."""
    txt = str(action_text or "").lower()
    has_container_cue = any(w in txt for w in CONTAINER_CUE_WORDS)
    has_stack_cue = any(w in txt for w in STACK_CUE_WORDS)
    has_cloth_cue = any(w in txt for w in CLOTH_CUE_WORDS)
    has_articulate_cue = any(w in txt for w in ARTICULATE_CUE_WORDS)

    ext = extent_xyz if (extent_xyz and len(extent_xyz) >= 3) else [0.05, 0.05, 0.04]
    max_horiz = max(float(ext[0]), float(ext[1]))
    ext_z = float(ext[2])
    flat_large_deformable = (max_horiz >= 0.16 and ext_z <= 0.025)

    target_container = bool(has_container_cue or (dst_z_elevated and not shared_stack_dest and not has_stack_cue))

    # Shared container placement takes precedence over stacking when explicit container cues exist
    # (e.g., placing multiple objects into one basket/bowl/plate without stack cues).
    if not relocated:
        if has_cloth_cue and flat_large_deformable:
            primitive = "cloth_fold_or_wipe"
            conf = 0.78
        else:
            primitive = "articulate_in_place"
            conf = 0.84 if (arm_side == "bimanual" or has_articulate_cue) else 0.74
    elif arm_side == "bimanual" and handoff_swap and step_count == 1:
        primitive = "bimanual_handoff"
        conf = 0.82
    elif has_cloth_cue and flat_large_deformable:
        primitive = "cloth_fold_or_wipe"
        conf = 0.80
    elif has_container_cue and (not has_stack_cue):
        primitive = "place_into_container"
        conf = 0.85
        target_container = True
    elif (shared_stack_dest and step_count >= 2) or (has_stack_cue and (arc_ratio >= 0.08 or peak_lift_m >= 0.035)):
        primitive = "stack_on_object"
        conf = 0.86 if shared_stack_dest else 0.80
        target_container = False
    elif arc_ratio < 0.09 and perp_ratio < 0.14 and peak_lift_m <= 0.020 and (not target_container):
        primitive = "planar_push"
        conf = 0.78
    elif target_container and (arc_ratio >= 0.08 or peak_lift_m >= 0.030):
        primitive = "place_into_container"
        conf = 0.78
    else:
        primitive = "pick_and_place"
        conf = float(np.clip(0.72 + 0.22 * min(1.0, max(arc_ratio / 0.30, peak_lift_m / 0.12)), 0.70, 0.94))

    # Grasp style inference (pure kinematic / object-geometry classification)
    if arm_side == "bimanual" or primitive == "bimanual_handoff":
        grasp_style = "bimanual_pinch"
    elif primitive == "planar_push":
        grasp_style = "palm_push"
    elif top_root_share >= 0.34 and max_horiz < 0.12:
        grasp_style = "top_down_pinch"
    elif max_horiz >= 0.09 or (top_root_share < 0.18 and arm_side in ("left", "right")):
        grasp_style = "dexterous_power"
    else:
        grasp_style = "side_pinch"

    return primitive, round(conf, 4), grasp_style, target_container


def validate_action_plan_v30(plan: dict[str, Any]) -> None:
    """Strictly fail-closed schema validator enforcing all `ACTION_PLAN_SCHEMA_V30.md` invariants.

    Delegates first to canonical `common.action_plan_schema.validate_action_plan` whenever
    `common.action_plan_schema` is importable, then runs local strict type, lift-consistency,
    and equal-timestamp continuity checks so standalone execution enforces identical guarantees.
    """
    try:
        from common.action_plan_schema import validate_action_plan as _canonical_validate_action_plan  # type: ignore
    except ImportError:
        _canonical_validate_action_plan = None

    if _canonical_validate_action_plan is not None:
        try:
            _canonical_validate_action_plan(plan)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Canonical action_plan_schema validation failed: {exc}") from exc

    if not isinstance(plan, dict):
        raise ValueError(f"ActionPlan must be a dict, got {type(plan).__name__}")
    if plan.get("schema_version") != SCHEMA_VERSION_V30:
        raise ValueError(f"Invalid schema_version: {plan.get('schema_version')!r}")
    for sha_k in ("source_video_sha256", "scene_sha256"):
        v = plan.get(sha_k)
        if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError(f"Invalid 64-hex {sha_k}: {v!r}")
    if not isinstance(plan.get("coordination_mode"), str) or plan["coordination_mode"] not in ALLOWED_COORDINATION_MODES:
        raise ValueError(f"Invalid coordination_mode: {plan.get('coordination_mode')!r}")
    if not isinstance(plan.get("primary_arm_side"), str) or plan["primary_arm_side"] not in ALLOWED_PRIMARY_ARM_SIDES:
        raise ValueError(f"Invalid primary_arm_side: {plan.get('primary_arm_side')!r}")
    if not isinstance(plan.get("tracker_backend"), str) or plan["tracker_backend"] not in ALLOWED_TRACKER_BACKENDS:
        raise ValueError(f"Invalid tracker_backend: {plan.get('tracker_backend')!r}")

    if not isinstance(plan.get("camera_name"), str) or not plan["camera_name"].strip():
        raise ValueError(f"Invalid camera_name: {plan.get('camera_name')!r}")
    if not isinstance(plan.get("motion_detected"), bool):
        raise ValueError(f"motion_detected must be bool, got {type(plan.get('motion_detected')).__name__}")
    for pos_k in ("fps", "duration_s"):
        pv = plan.get(pos_k)
        if not _is_finite_num(pv) or float(pv) <= 0.0:
            raise ValueError(f"Invalid {pos_k}: {pv!r}")
    pac = plan.get("primary_arm_confidence")
    if not _is_finite_num(pac) or float(pac) < 0.0 or float(pac) > 1.0:
        raise ValueError(f"Invalid primary_arm_confidence: {pac!r}")

    # Strict finite JSON check (rejects NaN / Inf anywhere in tree)
    json.dumps(plan, allow_nan=False)

    steps = plan.get("steps")
    if not isinstance(steps, list):
        raise ValueError("steps must be a list")
    if not plan["motion_detected"] and len(steps) > 0:
        raise ValueError("motion_detected=False must have empty steps list")
    if plan["motion_detected"] and len(steps) == 0:
        raise ValueError("motion_detected=True must have at least one step")
    for idx, st in enumerate(steps):
        if not isinstance(st, dict):
            raise ValueError(f"Step {idx} must be a dict")
        si = st.get("step_index")
        if not _is_strict_int(si) or si != idx:
            raise ValueError(f"Step {idx} has invalid/mismatched step_index={si!r}")
        oi = st.get("object_index")
        if not _is_strict_int(oi) or oi < 0:
            raise ValueError(f"Step {idx} invalid object_index={oi!r}")
        if not isinstance(st.get("arm_side"), str) or st["arm_side"] not in ALLOWED_STEP_ARM_SIDES:
            raise ValueError(f"Invalid step arm_side: {st.get('arm_side')!r}")
        if not isinstance(st.get("action_primitive"), str) or st["action_primitive"] not in ALLOWED_ACTION_PRIMITIVES:
            raise ValueError(f"Invalid action_primitive: {st.get('action_primitive')!r}")
        if not isinstance(st.get("grasp_style"), str) or st["grasp_style"] not in ALLOWED_GRASP_STYLES:
            raise ValueError(f"Invalid grasp_style: {st.get('grasp_style')!r}")
        pc = st.get("primitive_confidence")
        if not _is_finite_num(pc) or float(pc) < 0.0 or float(pc) > 1.0:
            raise ValueError(f"Step {idx} invalid primitive_confidence: {pc!r}")
        if not isinstance(st.get("target_container_present"), bool):
            raise ValueError(f"Step {idx} target_container_present must be bool")
        ar = st.get("arc_height_ratio")
        if not _is_finite_num(ar) or float(ar) < 0.0:
            raise ValueError(f"Step {idx} invalid arc_height_ratio: {ar!r}")

        ts_keys = ("t_approach_norm", "t_grasp_norm", "t_lift_peak_norm", "t_release_norm", "t_retreat_norm")
        ts: list[float] = []
        for tk in ts_keys:
            tv = st.get(tk)
            if not _is_finite_num(tv):
                raise ValueError(f"Step {idx} non-numeric/non-finite {tk}={tv!r}")
            tf = float(tv)
            if tf < 0.0 or tf > 1.0:
                raise ValueError(f"Step {idx} {tk} out of [0, 1]: {tf}")
            ts.append(tf)
        if any(ts[k + 1] < ts[k] - 1e-9 for k in range(len(ts) - 1)):
            raise ValueError(f"Step {idx} phase timestamps non-monotonic: {ts}")

        pl = st.get("peak_lift_height_m")
        if not _is_finite_num(pl) or float(pl) < 0.0 or float(pl) > 0.45 + 1e-9:
            raise ValueError(f"Step {idx} peak_lift_height_m out of [0.0, 0.45]: {pl!r}")

        for key in ("ee_waypoints_3d", "secondary_ee_waypoints_3d"):
            wps = st.get(key)
            if not isinstance(wps, list):
                raise ValueError(f"Step {idx} {key} must be a list")
            if key == "ee_waypoints_3d" and len(wps) == 0:
                raise ValueError(f"Step {idx} ee_waypoints_3d must be non-empty")
            prev_t = -1.0
            prev_xyz: list[float] | None = None
            for wp in wps:
                if not isinstance(wp, dict):
                    raise ValueError(f"Step {idx} {key} element must be a dict")
                tv = wp.get("t_norm")
                if not _is_finite_num(tv):
                    raise ValueError(f"Step {idx} {key} non-numeric/non-finite t_norm={tv!r}")
                tn = float(tv)
                if tn < 0.0 or tn > 1.0 or tn < prev_t - 1e-9:
                    raise ValueError(f"Step {idx} {key} non-monotonic/out-of-range t_norm={tn}")
                if not isinstance(wp.get("phase"), str) or wp["phase"] not in ALLOWED_EE_PHASES:
                    raise ValueError(f"Invalid EE phase: {wp.get('phase')!r}")
                if not isinstance(wp.get("grip_state"), str) or wp["grip_state"] not in ALLOWED_GRIP_STATES:
                    raise ValueError(f"Invalid grip_state: {wp.get('grip_state')!r}")
                uv = wp.get("uv_norm")
                if not isinstance(uv, list) or len(uv) != 2 or not all(_is_finite_num(u) and 0.0 <= float(u) <= 1.0 for u in uv):
                    raise ValueError(f"Invalid uv_norm: {uv!r}")
                xyz = wp.get("xyz_m")
                if not isinstance(xyz, list) or len(xyz) != 3 or not all(_is_finite_num(c) for c in xyz):
                    raise ValueError(f"Invalid xyz_m: {xyz!r}")
                xyz_f = [float(c) for c in xyz]
                if prev_xyz is not None and abs(tn - prev_t) <= 1e-9:
                    if any(abs(xyz_f[ci] - prev_xyz[ci]) > 1e-6 for ci in range(3)):
                        raise ValueError(
                            f"Step {idx} {key} equal t_norm={tn} has differing xyz_m: {prev_xyz} vs {xyz_f}"
                        )
                prev_t = tn
                prev_xyz = xyz_f
                wc = wp.get("confidence")
                if not _is_finite_num(wc) or float(wc) < 0.0 or float(wc) > 1.0:
                    raise ValueError(f"Invalid waypoint confidence: {wc!r}")

        owps = st.get("object_waypoints_3d")
        if not isinstance(owps, list) or len(owps) == 0:
            raise ValueError(f"Step {idx} object_waypoints_3d must be a non-empty list")
        prev_t = -1.0
        prev_oxyz: list[float] | None = None
        for owp in owps:
            if not isinstance(owp, dict):
                raise ValueError(f"Step {idx} object_waypoints_3d element must be a dict")
            tv = owp.get("t_norm")
            if not _is_finite_num(tv):
                raise ValueError(f"Step {idx} object_waypoints_3d non-numeric/non-finite t_norm={tv!r}")
            tn = float(tv)
            if tn < 0.0 or tn > 1.0 or tn < prev_t - 1e-9:
                raise ValueError(f"Step {idx} object_waypoints_3d non-monotonic t_norm={tn}")
            uv = owp.get("uv_norm")
            if not isinstance(uv, list) or len(uv) != 2 or not all(_is_finite_num(u) and 0.0 <= float(u) <= 1.0 for u in uv):
                raise ValueError(f"Invalid object uv_norm: {uv!r}")
            xyz = owp.get("xyz_m")
            if not isinstance(xyz, list) or len(xyz) != 3 or not all(_is_finite_num(c) for c in xyz):
                raise ValueError(f"Invalid object xyz_m: {xyz!r}")
            xyz_f = [float(c) for c in xyz]
            if prev_oxyz is not None and abs(tn - prev_t) <= 1e-9:
                if any(abs(xyz_f[ci] - prev_oxyz[ci]) > 1e-6 for ci in range(3)):
                    raise ValueError(
                        f"Step {idx} object_waypoints_3d equal t_norm={tn} has differing xyz_m: {prev_oxyz} vs {xyz_f}"
                    )
            prev_t = tn
            prev_oxyz = xyz_f
            oc = owp.get("confidence")
            if not _is_finite_num(oc) or float(oc) < 0.0 or float(oc) > 1.0:
                raise ValueError(f"Invalid object waypoint confidence: {oc!r}")

        # Local mirror of canonical Track V3-0 lift & planar-push vertical consistency checks
        obj_start_z = float(owps[0]["xyz_m"][2])
        obj_peak_rise = max(0.0, max(float(w["xyz_m"][2]) for w in owps) - obj_start_z)
        obj_max_abs_dz = max(abs(float(w["xyz_m"][2]) - obj_start_z) for w in owps)
        if obj_peak_rise > 0.45 + 1e-3:
            raise ValueError(f"Step {idx} object rise exceeds max lift 0.45m: {obj_peak_rise:.4f}")
        if abs(obj_peak_rise - float(pl)) > 0.05 + 1e-6:
            raise ValueError(
                f"Step {idx} peak_lift_height_m contradicts object_waypoints_3d: rise={obj_peak_rise:.4f}, meta={float(pl):.4f}"
            )
        if st["action_primitive"] == "planar_push":
            if float(pl) > 0.02 + 1e-6 or obj_max_abs_dz > 0.02 + 1e-3:
                raise ValueError(
                    f"Step {idx} planar_push vertical deviation exceeds 0.02m: lift={float(pl):.4f}, max_abs_dz={obj_max_abs_dz:.4f}"
                )


def extract_action_plan_v30(
    video_mp4: str | Path,
    scene_xml: str | Path,
    auto_vision_json: str | Path | dict[str, Any] | None = None,
    *,
    tracker_url: str | None = None,
    camera_name: str = "main",
    n_frames: int = 20,
    max_work_width: int = 320,
    timeout_s: float = 25.0,
    return_debug: bool = False,
) -> dict[str, Any]:
    """Extract a validated Real2Sim v3.0 `stage4_action_plan.json` from video + frozen scene camera."""
    t_total0 = time.perf_counter()

    # 1. Decode uniform video frames
    frames_work, vmeta = decode_uniform_video_frames(
        video_mp4, n_frames=n_frames, max_work_width=max_work_width
    )
    T = len(frames_work)
    orig_w, orig_h = int(vmeta["width"]), int(vmeta["height"])

    # 2. Load strictly zero-oracle MuJoCo camera intrinsics/extrinsics
    cam = load_mujoco_camera_calibration(scene_xml, camera_name=camera_name, width=orig_w, height=orig_h)

    # 3. Parse optional Stage-4 auto_vision.json hints (table_z + frame-0 object queries)
    if isinstance(auto_vision_json, dict):
        av = auto_vision_json
    elif auto_vision_json is not None:
        av_p = Path(auto_vision_json)
        if not av_p.is_file():
            raise FileNotFoundError(f"auto_vision_json file not found: {av_p}")
        av = json.loads(av_p.read_text(encoding="utf-8"))
    else:
        av = {}

    table_z = float(av.get("table_z", 0.75))
    if (not math.isfinite(table_z)) or table_z < -1.0 or table_z > 3.0:
        table_z = 0.75
    action_text = str(av.get("deepseek_action") or "")
    object_queries = _build_object_queries_from_auto_vision(av, orig_w, orig_h)
    query_by_idx = {int(q["object_index"]): q for q in object_queries}

    # 4. Run pure-CPU motion energy & flow field (fast < 0.25 s; always gives exact per-window arm stats)
    #    and optionally invoke Ascend NPU dense semantic + SAM3 + depth service!
    cpu_res = _compute_cpu_motion_and_tracking(frames_work, object_queries)
    act_flow: np.ndarray = cpu_res["act_flow"]
    frame_e = act_flow.mean(axis=(1, 2))
    peak_frame_e = float(frame_e.max()) if frame_e.size else 0.0
    total_e = float(act_flow.sum())
    motion_detected = bool(peak_frame_e >= 0.025 and total_e >= 40.0)

    npu_res = None
    if tracker_url:
        npu_queries = [
            {
                "object_index": q["object_index"],
                "src_uv": q["src_uv"],
                "dst_uv": q["dst_uv"],
                "bbox_uv": q["bbox_uv"],
                "extent_xyz": q["extent_xyz"],
            }
            for q in object_queries
        ]
        npu_res = _call_npu_tracker_service(
            tracker_url,
            frames_work,
            vmeta,
            cam["fovy_deg"],
            npu_queries,
            timeout_s=timeout_s,
        )

    if npu_res is not None:
        tracker_backend = "npu_sam3_depth_lk"
        active_res = npu_res
    else:
        tracker_backend = "cpu_optical_flow_fallback"
        active_res = cpu_res

    tracked_objs_raw = list(active_res.get("tracked_objects") or [])
    obj_keyframe_depths: dict[str, Any] = {
        str(k): v for k, v in (active_res.get("object_keyframe_depths") or {}).items()
    }
    ee_tracks_uv = active_res.get("ee_tracks_uv") or cpu_res["ee_tracks_uv"]

    # Global active arm analysis across the whole video
    global_arm_raw, global_arm_conf, global_arm_diag = _compute_arm_side_for_window(act_flow, 0, T - 1)
    primary_arm_side = global_arm_raw if global_arm_raw in ALLOWED_PRIMARY_ARM_SIDES else "unknown"

    # Handle static / zero-motion videos cleanly (fail-closed)
    if not motion_detected:
        plan: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_V30,
            "source_video_sha256": vmeta["source_video_sha256"],
            "scene_sha256": cam["scene_sha256"],
            "camera_name": cam["camera_name"],
            "fps": float(vmeta["fps"]),
            "duration_s": float(vmeta["duration_s"]),
            "motion_detected": False,
            "coordination_mode": "single_arm",
            "primary_arm_side": "unknown",
            "primary_arm_confidence": 0.0,
            "tracker_backend": tracker_backend,
            "steps": [],
        }
        validate_action_plan_v30(plan)
        if return_debug:
            plan["_debug"] = {"timing_total_s": round(time.perf_counter() - t_total0, 4), "backend_info": active_res.get("timing_s", {})}
        return plan

    # 5. Per-object motion gating (drops completely static decoy objects when >= 2 objects queried)
    #    followed by time-aware fragment deduplication.
    if len(tracked_objs_raw) >= 2:
        fh_f, fw_f = act_flow.shape[1], act_flow.shape[2]
        active_objs: list[dict[str, Any]] = []
        obj_scores: list[tuple[float, dict[str, Any]]] = []
        for to in tracked_objs_raw:
            su_o, sv_o = to["uv_per_frame"][0]
            du_o, dv_o = to["uv_per_frame"][-1]
            disp_o = math.hypot((du_o - su_o) * orig_w, (dv_o - sv_o) * orig_h)
            rad_f = max(4, int(round(0.08 * fw_f)))
            sx_f, sy_f = int(round(su_o * (fw_f - 1))), int(round(sv_o * (fh_f - 1)))
            dx_f, dy_f = int(round(du_o * (fw_f - 1))), int(round(dv_o * (fh_f - 1)))
            loc_s = float(act_flow[:, max(0, sy_f - rad_f) : min(fh_f, sy_f + rad_f + 1), max(0, sx_f - rad_f) : min(fw_f, sx_f + rad_f + 1)].sum())
            loc_d = float(act_flow[:, max(0, dy_f - rad_f) : min(fh_f, dy_f + rad_f + 1), max(0, dx_f - rad_f) : min(fw_f, dx_f + rad_f + 1)].sum())
            loc_e = loc_s + loc_d
            sem_c = float(to.get("src_sem_change", 0.0))
            obj_scores.append((loc_e + 10.0 * disp_o + 200.0 * sem_c, to))
            if disp_o >= 0.04 * math.hypot(orig_w, orig_h) or loc_e >= 25.0 or sem_c >= 0.14:
                active_objs.append(to)
        tracked_objs_filtered = active_objs if active_objs else [max(obj_scores, key=lambda x: x[0])[1]]
    else:
        tracked_objs_filtered = tracked_objs_raw

    dedup_objs = _deduplicate_co_moving_objects(tracked_objs_filtered, query_by_idx)

    # If no auto_vision objects were provided, synthesize one motion-driven step from dominant motion
    if not dedup_objs:
        yy_f, xx_f = np.mgrid[0 : act_flow.shape[1], 0 : act_flow.shape[2]]
        act_t = np.flatnonzero(frame_e >= max(0.02, 0.15 * peak_frame_e))
        t0_i = int(act_t[0]) if act_t.size else 0
        t1_i = int(act_t[-1]) if act_t.size else max(1, T - 2)
        uv_seq = []
        for ti in range(T):
            fm = act_flow[min(ti, T - 2)]
            wsum = float(fm.sum())
            if wsum > 1e-6:
                cu = float((fm * xx_f).sum() / wsum) / float(max(act_flow.shape[2] - 1, 1))
                cv_y = float((fm * yy_f).sum() / wsum) / float(max(act_flow.shape[1] - 1, 1))
                uv_seq.append([round(cu, 4), round(cv_y, 4)])
            elif uv_seq:
                uv_seq.append(list(uv_seq[-1]))
            else:
                uv_seq.append([0.5, 0.5])
        dedup_objs.append(
            {
                "object_index": 0,
                "t_depart_idx": max(1, t0_i),
                "t_arrive_idx": min(T - 1, max(t0_i + 2, t1_i)),
                "t_depart_norm": round(float(max(1, t0_i)) / float(max(T - 1, 1)), 4),
                "t_arrive_norm": round(float(min(T - 1, max(t0_i + 2, t1_i))) / float(max(T - 1, 1)), 4),
                "src_sem_change": 0.0,
                "uv_per_frame": uv_seq,
                "conf_per_frame": [0.70] * T,
            }
        )

    # Check if multiple steps converge on a shared destination (classic sequential stacking!)
    shared_stack_dest = False
    if len(dedup_objs) >= 2:
        dsts = [o["uv_per_frame"][-1] for o in dedup_objs]
        pair_dists = [
            math.hypot(dsts[i][0] - dsts[j][0], dsts[i][1] - dsts[j][1])
            for i in range(len(dsts))
            for j in range(i + 1, len(dsts))
        ]
        if pair_dists and min(pair_dists) < 0.14:
            shared_stack_dest = True

    # 6. Build each canonical ActionPlan v3.0 step with full 3D object & EE trajectories
    steps_out: list[dict[str, Any]] = []
    any_handoff = False
    any_bimanual_sync = False

    # Precompute clean inter-step boundary troughs so sequential multi-step windows never bleed into each other
    step_boundaries: list[int] = [0]
    for bi in range(len(dedup_objs) - 1):
        g_lo = int(np.clip(dedup_objs[bi]["t_arrive_idx"], 0, T - 1))
        g_hi = int(np.clip(dedup_objs[bi + 1]["t_depart_idx"], 0, T - 1))
        if g_hi > g_lo + 1:
            sub_gap = frame_e[g_lo : min(g_hi, T - 1)]
            trough = g_lo + int(np.argmin(sub_gap)) if sub_gap.size else int(round(0.5 * (g_lo + g_hi)))
        else:
            trough = int(round(0.5 * (g_lo + g_hi)))
        step_boundaries.append(int(np.clip(trough, step_boundaries[-1], T - 1)))
    step_boundaries.append(T - 1)

    # Precompute actual normalized timestamp mapper from real sampled video frame indices (F10)
    sampled_indices = vmeta.get("sampled_indices") or list(range(T))
    total_f_denom = float(max(int(vmeta.get("total_frames", T)) - 1, 1))
    if len(sampled_indices) == T and max(sampled_indices) > 0:
        idx_t_norm = [
            round(float(np.clip(float(sampled_indices[i]) / total_f_denom, 0.0, 1.0)), 4)
            for i in range(T)
        ]
    else:
        idx_t_norm = [round(float(i) / float(max(T - 1, 1)), 4) for i in range(T)]

    txt_lower = action_text.lower()
    has_container_global = any(w in txt_lower for w in CONTAINER_CUE_WORDS) and (
        not any(w in txt_lower for w in STACK_CUE_WORDS)
    )

    prev_step_t_ret_idx = 0
    for step_idx, to in enumerate(dedup_objs):
        oi = int(to["object_index"])
        q = query_by_idx.get(oi, {})
        ext = q.get("extent_xyz") if isinstance(q.get("extent_xyz"), list) and len(q["extent_xyz"]) >= 3 else [0.05, 0.05, 0.04]
        ext_z = float(np.clip(ext[2], 0.01, 0.25))

        uv_seq = to["uv_per_frame"]
        conf_seq = to.get("conf_per_frame") or [0.80] * T
        src_uv = uv_seq[0]
        dst_uv = uv_seq[-1]
        uv_disp = math.hypot((dst_uv[0] - src_uv[0]) * orig_w, (dst_uv[1] - src_uv[1]) * orig_h)
        diag_px = math.hypot(orig_w, orig_h)

        # Project start & end object points strictly via camera ray + table_z
        src_hint = q.get("source_xyz_hint")
        dst_hint = q.get("destination_xyz_hint")
        src_z = (
            float(src_hint[2])
            if (isinstance(src_hint, list) and len(src_hint) >= 3 and _is_finite_num(src_hint[2]) and (table_z - 0.05 <= float(src_hint[2]) <= table_z + 0.35))
            else (table_z + 0.5 * ext_z)
        )
        dst_z_raw = (
            float(dst_hint[2])
            if (isinstance(dst_hint, list) and len(dst_hint) >= 3 and _is_finite_num(dst_hint[2]) and (table_z - 0.05 <= float(dst_hint[2]) <= table_z + 0.35))
            else (table_z + 0.5 * ext_z)
        )
        # When sequentially stacking multiple objects on the same tabletop spot (not container placement),
        # encode vertical layer elevation for step >= 1 when Stage-4 gave flat tabletop destination z.
        if shared_stack_dest and (not has_container_global) and step_idx >= 1:
            dst_z = max(dst_z_raw, src_z + float(step_idx) * ext_z)
        else:
            dst_z = dst_z_raw
        dst_z_elevated = bool(dst_z_raw > src_z + 0.03)
        p_start_3d = project_uv_to_plane_z(cam, src_uv[0], src_uv[1], src_z)
        p_end_cand_3d = project_uv_to_plane_z(cam, dst_uv[0], dst_uv[1], dst_z)
        horiz_disp_3d = float(np.linalg.norm(p_end_cand_3d[:2] - p_start_3d[:2]))
        # Require BOTH image-plane displacement (>= 7.5% diag) AND metric 3D relocation (>= 7.5 cm)
        relocated = bool(uv_disp >= max(40.0, 0.075 * diag_px) and horiz_disp_3d >= 0.075)
        # Preserve actual projected endpoint even for in-place articulation (zero UV<->XYZ contradiction!)
        p_end_3d = p_end_cand_3d.copy()

        # Step temporal window bounds
        t_dep_idx = int(np.clip(to["t_depart_idx"], 1, max(1, T - 2)))
        t_arr_idx = int(np.clip(to["t_arrive_idx"], min(T - 1, t_dep_idx + 1), T - 1))

        # Partition temporal window cleanly at inter-step energy troughs
        win_lo = step_boundaries[step_idx]
        win_hi = step_boundaries[step_idx + 1]
        if win_hi <= win_lo + 1:
            win_lo = max(0, t_dep_idx - 2)
            win_hi = min(T - 1, t_arr_idx + 2)

        # Find contiguous approach start and retreat end within [win_lo, win_hi]
        sub_e = frame_e[win_lo : max(win_lo + 1, min(win_hi, T - 1))]
        sub_peak = float(sub_e.max()) if sub_e.size else peak_frame_e
        e_thr = max(0.02, 0.14 * sub_peak)
        # Walk backward from t_dep_idx while active (allowing at most 1 quiet frame bridge)
        t_app_idx = max(win_lo, t_dep_idx - 1)
        quiet_streak = 0
        for t in range(min(t_dep_idx - 1, T - 2), win_lo - 1, -1):
            if frame_e[t] >= e_thr:
                t_app_idx = t
                quiet_streak = 0
            else:
                quiet_streak += 1
                if quiet_streak >= 2:
                    break
        # Walk forward from t_arr_idx while active (allowing at most 1 quiet frame bridge)
        t_ret_idx = min(win_hi, t_arr_idx + 1)
        quiet_streak = 0
        for t in range(min(t_arr_idx, T - 2), min(win_hi, T - 1)):
            if frame_e[t] >= e_thr:
                t_ret_idx = min(win_hi, t + 1)
                quiet_streak = 0
            else:
                quiet_streak += 1
                if quiet_streak >= 2:
                    break

        # Ensure strict index monotonicity & non-overlapping sequential step schedules
        if step_idx > 0:
            t_app_idx = max(t_app_idx, prev_step_t_ret_idx)
            t_dep_idx = max(t_dep_idx, t_app_idx)
            win_lo = max(win_lo, prev_step_t_ret_idx)
        t_app_idx = max(0, min(t_app_idx, t_dep_idx))
        t_arr_idx = max(t_dep_idx, min(t_arr_idx, T - 1))
        t_ret_idx = max(t_arr_idx, min(t_ret_idx, T - 1))
        win_lo = min(win_lo, t_dep_idx)
        win_hi = max(win_hi, t_arr_idx)
        prev_step_t_ret_idx = t_ret_idx

        # Determine active arm side strictly for THIS step's execution window
        # (centered on grasp -> release with +-2 frame context so earlier unrelated steps never bleed in)
        arm_win_lo = max(t_app_idx, t_dep_idx - 2) if len(dedup_objs) >= 2 else t_app_idx
        arm_win_hi = min(t_ret_idx, t_arr_idx + 2) if len(dedup_objs) >= 2 else t_ret_idx
        step_arm_side, step_arm_conf, step_arm_diag = _compute_arm_side_for_window(
            act_flow, arm_win_lo, max(arm_win_lo + 1, arm_win_hi)
        )
        if step_arm_side == "bimanual":
            if step_arm_diag.get("handoff_swap") and relocated:
                any_handoff = True
            else:
                any_bimanual_sync = True

        d_opt_start = optical_depth_of_world_pt(cam, p_start_3d)
        d_opt_end = optical_depth_of_world_pt(cam, p_end_3d)

        # Calibrate optional metric depth from 7450 to Stage-3 camera scale (zero oracle!)
        kf_d = obj_keyframe_depths.get(str(oi)) or {}
        d_srv_0 = kf_d.get("start_m")
        d_srv_mid = kf_d.get("mid_m")
        depth_scale = (
            float(d_opt_start / float(d_srv_0))
            if (d_srv_0 is not None and math.isfinite(float(d_srv_0)) and 0.10 < float(d_srv_0) < 6.0)
            else None
        )

        # Build full 3D object trajectory across [t_dep_idx .. t_arr_idx].
        # Anchor object strictly at `p_start_3d` through `ti <= t_dep_idx` (object does NOT move before grasp!)
        # and at `p_end_3d` for `ti >= t_arr_idx`, with Z capped to `<= start_z + 0.44` to suppress depth spikes.
        obj_start_z = float(p_start_3d[2])
        z_min_bound = table_z - 0.05
        z_max_bound = table_z + 0.45
        z_max_obj = min(z_max_bound, obj_start_z + 0.44)
        p_end_3d[2] = float(np.clip(p_end_3d[2], z_min_bound, z_max_obj))
        obj_3d_per_t: list[np.ndarray] = []
        span_t = max(1, t_arr_idx - t_dep_idx)
        for ti in range(T):
            u_t, v_t = uv_seq[ti]
            if ti <= t_dep_idx:
                pt = p_start_3d.copy()
            elif ti >= t_arr_idx:
                pt = p_end_3d.copy()
            else:
                alpha = float(ti - t_dep_idx) / float(span_t)
                d_chord = (1.0 - alpha) * d_opt_start + alpha * d_opt_end
                v_chord = (1.0 - alpha) * src_uv[1] + alpha * dst_uv[1]
                # Blend calibrated metric depth at mid-flight peak if available; guard against background bleed
                if depth_scale is not None and d_srv_mid is not None and math.isfinite(float(d_srv_mid)):
                    d_cal_mid = float(np.clip(depth_scale * float(d_srv_mid), 0.15, 5.5))
                    w_mid = math.sin(math.pi * alpha)
                    d_blend = (1.0 - 0.65 * w_mid) * d_chord + (0.65 * w_mid) * d_cal_mid
                    # A lifted object moving upward in image space cannot sit farther than the tabletop chord
                    d_eff = min(d_chord, d_blend) if (v_t < v_chord - 0.015) else d_blend
                else:
                    d_eff = d_chord
                pt = project_uv_at_optical_depth(cam, u_t, v_t, d_eff, z_min=z_min_bound, z_max=z_max_obj)
            obj_3d_per_t.append(pt)

        # Find exact lift peak frame inside [t_dep_idx, t_arr_idx] maximizing 3D height z(t)
        if t_arr_idx > t_dep_idx:
            mid_range = list(range(t_dep_idx, t_arr_idx + 1))
            t_lift_idx = max(mid_range, key=lambda idx_t: float(obj_3d_per_t[idx_t][2]))
            # Prefer a strictly interior flight frame when available (`t_arr_idx - t_dep_idx >= 2`)
            if (t_lift_idx == t_dep_idx or t_lift_idx == t_arr_idx) and (t_arr_idx - t_dep_idx >= 2):
                t_lift_idx = int(round(0.5 * (t_dep_idx + t_arr_idx)))
        else:
            t_lift_idx = t_dep_idx

        arc_ratio, perp_ratio = _compute_arc_ratio_2d(uv_seq[t_dep_idx : t_arr_idx + 1], orig_w, orig_h)
        # Canonical Track V3-0 definition: peak rise strictly relative to `obj_start_z = p_start_3d[2]`
        raw_lift_m = max(0.0, float(obj_3d_per_t[t_lift_idx][2]) - obj_start_z)
        # If strong 2D upward arch is observed from oblique camera on an interior flight frame, ensure consistency
        if relocated and raw_lift_m < 0.015 and arc_ratio >= 0.14 and (t_dep_idx < t_lift_idx < t_arr_idx):
            horiz_dist_m = float(np.linalg.norm(p_end_3d[:2] - p_start_3d[:2]))
            raw_lift_m = max(raw_lift_m, min(0.18, 0.35 * arc_ratio * max(horiz_dist_m, 0.12)))
            obj_3d_per_t[t_lift_idx][2] = float(np.clip(obj_start_z + raw_lift_m, z_min_bound, z_max_obj))
        peak_lift_m = float(np.clip(raw_lift_m, 0.0, 0.45))

        # Classify action primitive & grasp style
        action_prim, prim_conf, grasp_style, target_container = _classify_primitive_and_grasp(
            relocated=relocated,
            arc_ratio=arc_ratio,
            perp_ratio=perp_ratio,
            peak_lift_m=peak_lift_m,
            arm_side=step_arm_side,
            handoff_swap=bool(step_arm_diag.get("handoff_swap", False)),
            step_count=len(dedup_objs),
            shared_stack_dest=shared_stack_dest,
            dst_z_elevated=dst_z_elevated,
            extent_xyz=ext,
            action_text=action_text,
            top_root_share=float(step_arm_diag.get("top_root_share", 0.0)),
        )

        # Enforce planar_push vertical deviation ceiling (<= 0.018 m < PLANAR_PUSH_MAX_LIFT_M = 0.02 m)
        if action_prim == "planar_push":
            for ti in range(T):
                obj_3d_per_t[ti][2] = float(np.clip(obj_3d_per_t[ti][2], obj_start_z - 0.018, obj_start_z + 0.018))

        # Normalized phase timestamps from real sampled frame indices (strictly monotonic in [0, 1])
        t_approach_norm = idx_t_norm[t_app_idx]
        t_grasp_norm = max(t_approach_norm, idx_t_norm[t_dep_idx])
        t_lift_peak_norm = max(t_grasp_norm, idx_t_norm[t_lift_idx])
        t_release_norm = max(t_lift_peak_norm, idx_t_norm[t_arr_idx])
        t_retreat_norm = max(t_release_norm, idx_t_norm[t_ret_idx])

        # Construct clean object_waypoints_3d with STRICT geometric UV<->XYZ projection consistency!
        obj_wp_indices = sorted(set([win_lo, t_dep_idx, t_lift_idx, t_arr_idx, win_hi]))
        object_waypoints_3d: list[dict[str, Any]] = []
        for idx_t in obj_wp_indices:
            pt = obj_3d_per_t[idx_t]
            pt_r = np.array([round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)], dtype=np.float64)
            object_waypoints_3d.append(
                {
                    "t_norm": idx_t_norm[idx_t],
                    "xyz_m": [float(pt_r[0]), float(pt_r[1]), float(pt_r[2])],
                    "uv_norm": world_xyz_to_uv(cam, pt_r),
                    "confidence": round(float(np.clip(conf_seq[idx_t], 0.0, 1.0)), 4),
                }
            )

        # Build primary EE 3D waypoints with deterministic bimanual arm-root ownership (F8):
        # Whenever `step_arm_side == "bimanual"`, `ee_waypoints_3d` ALWAYS owns the image-left-rooted arm
        # (`left` track) and `secondary_ee_waypoints_3d` ALWAYS owns the image-right-rooted arm (`right` track).
        if step_arm_side == "left":
            pri_ee_track = _interpolate_missing_uv(ee_tracks_uv.get("left") or [], src_uv)
        elif step_arm_side == "right":
            pri_ee_track = _interpolate_missing_uv(ee_tracks_uv.get("right") or [], src_uv)
        elif step_arm_side == "bimanual":
            pri_ee_track = _interpolate_missing_uv(ee_tracks_uv.get("left") or [], src_uv)
            sec_ee_track = _interpolate_missing_uv(ee_tracks_uv.get("right") or [], dst_uv)
        else:
            pri_ee_track = _interpolate_missing_uv(ee_tracks_uv.get("top") or [], src_uv)

        def _ee_pt_at_t(ee_uv_list: list[list[float]], t_idx: int, ref_depth_m: float, z_bias_m: float) -> tuple[np.ndarray, list[float]]:
            u_e, v_e = ee_uv_list[int(np.clip(t_idx, 0, T - 1))]
            pt_e = project_uv_at_optical_depth(cam, u_e, v_e, ref_depth_m, z_min=z_min_bound, z_max=z_max_bound)
            pt_e[2] = float(np.clip(max(pt_e[2], table_z + z_bias_m), z_min_bound, z_max_bound))
            pt_r = np.array([round(float(x), 4) for x in pt_e], dtype=np.float64)
            return pt_r, world_xyz_to_uv(cam, pt_r)

        def _finalize_pt_uv(pt_in: np.ndarray) -> tuple[list[float], list[float]]:
            pt_r = np.array([round(float(x), 4) for x in pt_in], dtype=np.float64)
            return [float(pt_r[0]), float(pt_r[1]), float(pt_r[2])], world_xyz_to_uv(cam, pt_r)

        # Smooth phase-sampled normalized timestamps (no 8.8 ms pre_place->release velocity spike!)
        t_pre_grasp = min(t_grasp_norm, max(t_approach_norm, round(t_approach_norm + 0.65 * (t_grasp_norm - t_approach_norm), 4)))
        t_carry = min(t_release_norm, max(t_lift_peak_norm, round(t_lift_peak_norm + 0.35 * (t_release_norm - t_lift_peak_norm), 4)))
        t_pre_place = min(
            t_release_norm,
            max(t_carry, round(t_lift_peak_norm + 0.72 * (t_release_norm - t_lift_peak_norm), 4)),
        )

        # Primitive-aware clearance: gentle 2.5 cm for in-place articulation / planar push; 6-7.0 cm for lifted grasps
        if action_prim in ("articulate_in_place", "planar_push"):
            pre_clear = 0.025
        elif grasp_style in ("top_down_pinch", "dexterous_power"):
            pre_clear = 0.070
        else:
            pre_clear = 0.048

        pt_app_arr, uv_app = _ee_pt_at_t(pri_ee_track, t_app_idx, d_opt_start, pre_clear)
        pt_grasp_arr = p_start_3d.copy()
        pt_grasp_arr[2] = float(np.clip(p_start_3d[2] + 0.015, z_min_bound, z_max_bound))
        # Guard against zero-duration phase collapse: never emit differing xyz at identical timestamps
        if t_pre_grasp == t_grasp_norm:
            pt_pre_g_arr = pt_grasp_arr.copy()
        else:
            pt_pre_g_arr = p_start_3d.copy()
            pt_pre_g_arr[2] = float(np.clip(p_start_3d[2] + pre_clear, z_min_bound, z_max_bound))
        pt_lift_arr = obj_3d_per_t[t_lift_idx].copy()
        pt_lift_arr[2] = float(np.clip(pt_lift_arr[2] + 0.015, z_min_bound, z_max_bound))
        if t_lift_peak_norm == t_grasp_norm:
            pt_lift_arr = pt_grasp_arr.copy()
        carry_idx = min(range(t_lift_idx, t_arr_idx + 1), key=lambda k: abs(idx_t_norm[k] - t_carry))
        pt_carry_arr = obj_3d_per_t[carry_idx].copy()
        pt_carry_arr[2] = float(np.clip(pt_carry_arr[2] + 0.015, z_min_bound, z_max_bound))
        if t_carry == t_lift_peak_norm:
            pt_carry_arr = pt_lift_arr.copy()
        pt_rel_arr = p_end_3d.copy()
        pt_rel_arr[2] = float(np.clip(p_end_3d[2] + 0.02, z_min_bound, z_max_bound))
        if t_pre_place == t_release_norm:
            pt_pre_p_arr = pt_rel_arr.copy()
        else:
            pt_pre_p_arr = p_end_3d.copy()
            pt_pre_p_arr[2] = float(np.clip(p_end_3d[2] + pre_clear, z_min_bound, z_max_bound))
        pt_ret_arr, uv_ret = _ee_pt_at_t(pri_ee_track, t_ret_idx, d_opt_end, pre_clear + 0.015)
        if t_retreat_norm == t_release_norm:
            pt_ret_arr = np.array([round(float(x), 4) for x in pt_rel_arr], dtype=np.float64)
            uv_ret = world_xyz_to_uv(cam, pt_ret_arr)

        xyz_pre_g, uv_pre_g = _finalize_pt_uv(pt_pre_g_arr)
        xyz_grasp, uv_grasp = _finalize_pt_uv(pt_grasp_arr)
        xyz_lift, uv_lift = _finalize_pt_uv(pt_lift_arr)
        xyz_carry, uv_carry = _finalize_pt_uv(pt_carry_arr)
        xyz_pre_p, uv_pre_p = _finalize_pt_uv(pt_pre_p_arr)
        xyz_rel, uv_rel = _finalize_pt_uv(pt_rel_arr)

        # Honest observed tracking confidences clamped strictly to valid probability domain [0.0, 1.0]
        c_arm = round(float(np.clip(step_arm_conf, 0.0, 1.0)), 4)
        c_grp = round(float(np.clip(conf_seq[t_dep_idx], 0.0, 1.0)), 4)
        c_lft = round(float(np.clip(conf_seq[t_lift_idx], 0.0, 1.0)), 4)
        c_cry = round(float(np.clip(conf_seq[carry_idx], 0.0, 1.0)), 4)
        c_rel = round(float(np.clip(conf_seq[t_arr_idx], 0.0, 1.0)), 4)

        ee_waypoints_3d: list[dict[str, Any]] = [
            {
                "t_norm": t_approach_norm,
                "phase": "approach",
                "xyz_m": [float(x) for x in pt_app_arr],
                "uv_norm": uv_app,
                "grip_state": "open",
                "confidence": c_arm,
            },
            {
                "t_norm": t_pre_grasp,
                "phase": "pre_grasp",
                "xyz_m": xyz_pre_g,
                "uv_norm": uv_pre_g,
                "grip_state": "open",
                "confidence": round(0.5 * (c_arm + c_grp), 4),
            },
            {
                "t_norm": t_grasp_norm,
                "phase": "grasp",
                "xyz_m": xyz_grasp,
                "uv_norm": uv_grasp,
                "grip_state": "closing",
                "confidence": c_grp,
            },
            {
                "t_norm": t_lift_peak_norm,
                "phase": "lift",
                "xyz_m": xyz_lift,
                "uv_norm": uv_lift,
                "grip_state": "closed",
                "confidence": c_lft,
            },
            {
                "t_norm": t_carry,
                "phase": "carry",
                "xyz_m": xyz_carry,
                "uv_norm": uv_carry,
                "grip_state": "closed",
                "confidence": c_cry,
            },
            {
                "t_norm": t_pre_place,
                "phase": "pre_place",
                "xyz_m": xyz_pre_p,
                "uv_norm": uv_pre_p,
                "grip_state": "closed",
                "confidence": round(0.5 * (c_cry + c_rel), 4),
            },
            {
                "t_norm": t_release_norm,
                "phase": "release",
                "xyz_m": xyz_rel,
                "uv_norm": uv_rel,
                "grip_state": "opening",
                "confidence": c_rel,
            },
            {
                "t_norm": t_retreat_norm,
                "phase": "retreat",
                "xyz_m": [float(x) for x in pt_ret_arr],
                "uv_norm": uv_ret,
                "grip_state": "open",
                "confidence": c_arm,
            },
        ]

        # Populate secondary_ee_waypoints_3d (image-right arm) for bimanual steps
        secondary_ee_waypoints_3d: list[dict[str, Any]] = []
        if step_arm_side == "bimanual":
            sec_phases = [
                (t_approach_norm, t_app_idx, "approach", "open"),
                (t_grasp_norm, t_dep_idx, "grasp", "closing"),
                (t_lift_peak_norm, t_lift_idx, "lift", "closed"),
                (t_release_norm, t_arr_idx, "release", "opening"),
                (t_retreat_norm, t_ret_idx, "retreat", "open"),
            ]
            for tn_s, idx_s, ph_s, gs_s in sec_phases:
                d_s = (1.0 - tn_s) * d_opt_start + tn_s * d_opt_end
                pt_s, uv_s = _ee_pt_at_t(sec_ee_track, idx_s, d_s, 0.03)
                secondary_ee_waypoints_3d.append(
                    {
                        "t_norm": tn_s,
                        "phase": ph_s,
                        "xyz_m": [float(x) for x in pt_s],
                        "uv_norm": uv_s,
                        "grip_state": gs_s,
                        "confidence": c_arm,
                    }
                )

        # Enforce strict equal-timestamp positional continuity across EVERY emitted waypoint track (F6):
        # guarantees zero instantaneous jumps even on minimal 2-frame collapsed-phase inputs.
        for track_list in (object_waypoints_3d, ee_waypoints_3d, secondary_ee_waypoints_3d):
            for wk in range(1, len(track_list)):
                if abs(float(track_list[wk]["t_norm"]) - float(track_list[wk - 1]["t_norm"])) <= 1e-9:
                    track_list[wk]["xyz_m"] = list(track_list[wk - 1]["xyz_m"])
                    track_list[wk]["uv_norm"] = list(track_list[wk - 1]["uv_norm"])

        # Recompute canonical `peak_lift_height_m` directly from finalized `object_waypoints_3d` so
        # `abs(obj_peak_rise - peak_lift_height_m) == 0.0` (100% aligned with `common.action_plan_schema`).
        final_obj_rise = max(
            0.0,
            max(float(wp["xyz_m"][2]) for wp in object_waypoints_3d) - float(object_waypoints_3d[0]["xyz_m"][2]),
        )
        peak_lift_m = float(np.clip(final_obj_rise, 0.0, 0.45))
        if action_prim == "planar_push":
            peak_lift_m = min(peak_lift_m, 0.02)

        steps_out.append(
            {
                "step_index": int(step_idx),
                "object_index": oi,
                "arm_side": step_arm_side,
                "action_primitive": action_prim,
                "primitive_confidence": prim_conf,
                "grasp_style": grasp_style,
                "t_approach_norm": t_approach_norm,
                "t_grasp_norm": t_grasp_norm,
                "t_lift_peak_norm": t_lift_peak_norm,
                "t_release_norm": t_release_norm,
                "t_retreat_norm": t_retreat_norm,
                "peak_lift_height_m": round(peak_lift_m, 4),
                "arc_height_ratio": round(float(arc_ratio), 4),
                "ee_waypoints_3d": ee_waypoints_3d,
                "secondary_ee_waypoints_3d": secondary_ee_waypoints_3d,
                "object_waypoints_3d": object_waypoints_3d,
                "target_container_present": bool(target_container),
            }
        )

    # 7. Determine global coordination_mode & primary_arm_side across steps
    step_arms = {st["arm_side"] for st in steps_out}
    if len(steps_out) >= 2:
        coordination_mode = "sequential_multi_step"
        if ("left" in step_arms and "right" in step_arms) or ("bimanual" in step_arms):
            primary_arm_side = "bimanual"
        elif "left" in step_arms:
            primary_arm_side = "left"
        elif "right" in step_arms:
            primary_arm_side = "right"
    elif any_handoff:
        coordination_mode = "bimanual_handoff"
        primary_arm_side = "bimanual"
    elif any_bimanual_sync or (len(steps_out) == 1 and steps_out[0]["arm_side"] == "bimanual"):
        coordination_mode = "bimanual_sync"
        primary_arm_side = "bimanual"
    else:
        coordination_mode = "single_arm"
        if len(steps_out) == 1 and steps_out[0]["arm_side"] in ("left", "right"):
            primary_arm_side = steps_out[0]["arm_side"]

    plan = {
        "schema_version": SCHEMA_VERSION_V30,
        "source_video_sha256": vmeta["source_video_sha256"],
        "scene_sha256": cam["scene_sha256"],
        "camera_name": cam["camera_name"],
        "fps": float(vmeta["fps"]),
        "duration_s": float(vmeta["duration_s"]),
        "motion_detected": True,
        "coordination_mode": coordination_mode,
        "primary_arm_side": primary_arm_side,
        "primary_arm_confidence": round(float(global_arm_conf), 4),
        "tracker_backend": tracker_backend,
        "steps": steps_out,
    }
    validate_action_plan_v30(plan)

    if return_debug:
        plan["_debug"] = {
            "timing_total_s": round(time.perf_counter() - t_total0, 4),
            "backend_timing_s": active_res.get("timing_s", {}),
            "depth_service_used": bool(active_res.get("depth_service_used", False)),
            "sam3_service_used": bool(active_res.get("sam3_service_used", False)),
            "service_attestation": {
                "pid": active_res.get("pid"),
                "source_sha256": active_res.get("source_sha256"),
                "device": active_res.get("device"),
                "npu_active": active_res.get("npu_active"),
                "model": active_res.get("model"),
            },
            "camera_calibration": {
                "camera_name": cam["camera_name"],
                "cam_pos": [round(float(x), 6) for x in cam["cam_pos"]],
                "cam_xmat": [[round(float(x), 6) for x in row] for row in cam["cam_xmat"]],
                "fovy_deg": round(float(cam["fovy_deg"]), 6),
                "fx": round(float(cam["fx"]), 6),
                "fy": round(float(cam["fy"]), 6),
                "cx": round(float(cam["cx"]), 6),
                "cy": round(float(cam["cy"]), 6),
                "width": int(cam["width"]),
                "height": int(cam["height"]),
                "w_span": float(cam["w_span"]),
                "h_span": float(cam["h_span"]),
            },
            "frame0_work": frames_work[0],
            "global_arm_diag": global_arm_diag,
            "lk_mean_fb_err_px": cpu_res.get("lk_mean_fb_err_px", 0.0),
        }
    return plan


def render_action_plan_overlay(
    frame_bgr: np.ndarray,
    plan: dict[str, Any],
    *,
    title: str = "",
    elapsed_s: float | None = None,
) -> np.ndarray:
    """Render tracked 2D/3D EE + object trajectories and temporal phase markers onto frame 0."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    step_colors_obj = [(255, 220, 40), (60, 235, 180), (255, 160, 60)]
    step_colors_ee = [(40, 210, 255), (255, 80, 230), (80, 255, 120)]
    phase_short = {
        "approach": "A",
        "pre_grasp": "P",
        "grasp": "G",
        "lift": "L",
        "carry": "C",
        "pre_place": "Q",
        "release": "R",
        "retreat": "T",
    }

    steps = plan.get("steps") or []
    w_s = float(max(w - 1, 1))
    h_s = float(max(h - 1, 1))
    for st in steps:
        si = int(st["step_index"])
        c_obj = step_colors_obj[si % len(step_colors_obj)]
        c_ee = step_colors_ee[si % len(step_colors_ee)]

        # 1. Object trajectory polyline
        owps = st.get("object_waypoints_3d") or []
        if len(owps) >= 2:
            opts = np.array([[int(round(p["uv_norm"][0] * w_s)), int(round(p["uv_norm"][1] * h_s))] for p in owps], dtype=np.int32)
            cv2.polylines(vis, [opts], isClosed=False, color=c_obj, thickness=3, lineType=cv2.LINE_AA)
            # Start (red) & end (green) circles
            cv2.circle(vis, tuple(opts[0]), 7, (40, 50, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, tuple(opts[-1]), 7, (40, 230, 80), 2, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"S{si}:SRC",
                (min(w - 72, max(4, int(opts[0][0]) - 20)), max(62, int(opts[0][1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (70, 90, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                f"S{si}:DST",
                (min(w - 72, max(4, int(opts[-1][0]) - 20)), min(h - 8, int(opts[-1][1]) + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (70, 240, 100),
                1,
                cv2.LINE_AA,
            )

        # 2. Primary EE trajectory with phase markers
        ewps = st.get("ee_waypoints_3d") or []
        if len(ewps) >= 2:
            epts = np.array([[int(round(p["uv_norm"][0] * w_s)), int(round(p["uv_norm"][1] * h_s))] for p in ewps], dtype=np.int32)
            for k in range(len(epts) - 1):
                frac = float(k) / float(max(len(epts) - 2, 1))
                col = (int(40 + 200 * frac), int(230 * (1.0 - 0.55 * frac)), 255)
                cv2.line(vis, tuple(epts[k]), tuple(epts[k + 1]), col, 2, cv2.LINE_AA)
            for wp, pt in zip(ewps, epts):
                ph = wp["phase"]
                if ph in ("approach", "grasp", "lift", "release", "retreat"):
                    cv2.circle(vis, tuple(pt), 4, c_ee, -1, cv2.LINE_AA)
                    cv2.circle(vis, tuple(pt), 4, (20, 20, 20), 1, cv2.LINE_AA)
                    lbl = phase_short.get(ph, "")
                    if ph == "lift":
                        lbl = f"L+{st['peak_lift_height_m']*100:.0f}cm"
                    cv2.putText(
                        vis,
                        lbl,
                        (min(w - 58, max(4, int(pt[0]) + 5)), max(62, int(pt[1]) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

        # 3. Secondary EE trajectory (bimanual sync / handoff)
        swps = st.get("secondary_ee_waypoints_3d") or []
        if len(swps) >= 2:
            spts = np.array([[int(round(p["uv_norm"][0] * w_s)), int(round(p["uv_norm"][1] * h_s))] for p in swps], dtype=np.int32)
            cv2.polylines(vis, [spts], isClosed=False, color=(235, 120, 255), thickness=2, lineType=cv2.LINE_AA)
            for pt in spts:
                cv2.circle(vis, tuple(pt), 3, (235, 120, 255), -1, cv2.LINE_AA)

    # Compact translucent HUD header (non-overlapping 3 lines)
    bar_h = 58
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 20, 28), -1)
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0.0, vis)
    tag = title or "ActionPlan"
    be_short = "NPU" if plan.get("tracker_backend") == "npu_sam3_depth_lk" else "CPU"
    t_str = f" {elapsed_s:.2f}s" if elapsed_s is not None else ""
    l1 = f"{tag} | {plan['coordination_mode']} | arm={plan['primary_arm_side']}({plan['primary_arm_confidence']:.2f}) | {be_short}{t_str}"
    if steps:
        s0 = steps[0]
        if len(steps) >= 2:
            per_st = " ".join(f"S{s['step_index']}:{s['arm_side']}(+{s['peak_lift_height_m']*100:.0f}cm)" for s in steps[:3])
            l2 = f"steps={len(steps)} {s0['action_primitive']} | {per_st}"
        else:
            l2 = (
                f"steps=1 S0:{s0['action_primitive']}({s0['grasp_style']}) "
                f"lift={s0['peak_lift_height_m']*100:.1f}cm arc={s0['arc_height_ratio']:.2f}"
            )
        l3 = (
            f"t_ph: app={s0['t_approach_norm']:.2f} grp={s0['t_grasp_norm']:.2f} "
            f"pk={s0['t_lift_peak_norm']:.2f} rel={s0['t_release_norm']:.2f} ret={s0['t_retreat_norm']:.2f} "
            f"cam={plan['camera_name']}"
        )
    else:
        l2 = "motion_detected=False (zero-motion fail-closed)"
        l3 = f"cam={plan['camera_name']}"
    cv2.putText(vis, l1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 248, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, l2, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (150, 235, 200), 1, cv2.LINE_AA)
    cv2.putText(vis, l3, (6, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (205, 215, 235), 1, cv2.LINE_AA)
    return vis


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Real2Sim v3.0 Ascend NPU Dense Video Action & 3D Waypoint Tracker (zero-oracle)."
    )
    ap.add_argument("video", type=Path, help="Input real demonstration MP4 video")
    ap.add_argument("scene_xml", type=Path, help="Stage-3 frozen MuJoCo scene.xml (camera calibration ONLY)")
    ap.add_argument("auto_vision_json", type=Path, help="Stage-4 stage4_auto_vision.json")
    ap.add_argument("--out", type=Path, required=True, help="Output stage4_action_plan.json path")
    ap.add_argument("--tracker-url", default=None, help="Optional NPU tracker URL (e.g. http://127.0.0.1:18470)")
    ap.add_argument("--camera", default="main", help="MuJoCo camera name (resolves main -> main_cam automatically)")
    ap.add_argument("--n-frames", type=int, default=20, help="Uniform sampled frames (16-24 recommended)")
    ap.add_argument("--overlay", type=Path, default=None, help="Optional trajectory overlay JPG/PNG path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    plan = extract_action_plan_v30(
        args.video,
        args.scene_xml,
        args.auto_vision_json,
        tracker_url=args.tracker_url,
        camera_name=args.camera,
        n_frames=args.n_frames,
        return_debug=(args.overlay is not None),
    )
    debug = plan.pop("_debug", None)
    dt = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.overlay is not None:
        cap = cv2.VideoCapture(str(args.video))
        ok, fr0 = cap.read()
        cap.release()
        if not ok or fr0 is None:
            fr0 = debug["frame0_work"] if (debug and "frame0_work" in debug) else np.zeros((480, 640, 3), dtype=np.uint8)
        ov = render_action_plan_overlay(fr0, plan, title=args.video.stem, elapsed_s=dt)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print(json.dumps(plan, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
