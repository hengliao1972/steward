"""Dense real-video motion trajectory & action-primitive extractor (v2.5 Track M).

Extracts rich spatiotemporal manipulation cues directly from an anonymous real RGB
video (and optional Stage-1/Stage-3 frame-0 rendered depth / masks) without any
video-name, object-name, color, or robot-family hardcoding:
  1. `track_dense_video_motion`: uniform multi-frame decoding (24-32 frames),
     optional camera-drift stabilization, dense Farneback optical flow energy,
     and multi-anchor forward-backward consistent Lucas-Kanade (LK) grid point
     tracking (`fb_err < fb_err_thresh_px`), with an optional pluggable
     `CoTracker3` backend interface and pure-CPU default (`< 2.5 s/video`).
  2. `detect_active_arm_side`: determines `active_arm_side` in
     `{"left", "right", "bimanual", "single"}` from lateral/top boundary-entry
     motion energy and disconnected bilateral foreground motion blobs.
  3. `extract_action_trajectory_summary`: identifies causal `vacated_uv` and
     `arrived_uv` object-displacement regions (suppressing static background
     distractors and lingering border-anchored arms), tracks the primary
     manipulation trajectory `path_uv_6pt` (t = 0%, 20%, 40%, 60%, 80%, 100%),
     computes `net_disp_px`, `path_len_px`, and `arc_height_ratio`, and
     classifies `action_primitive` in `{"lift_and_place", "planar_push",
     "in_place_articulate", "static_no_motion"}`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

SCHEMA_VERSION = "v2.5_trackM_v1"
SUPPORTED_BACKENDS = ("lk_cpu", "cotracker3")
ARM_SIDES = ("left", "right", "bimanual", "single")
ACTION_PRIMITIVES = (
    "lift_and_place",
    "planar_push",
    "in_place_articulate",
    "static_no_motion",
)

# Registry for custom / external tracker backends (e.g. CoTracker3 or test mocks).
# Signature: fn(frames_bgr: list[np.ndarray], seed_xy: np.ndarray, *,
#               fb_err_thresh_px: float, scale_to_orig: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]
# Returns (tracks_xy [N, T, 2] float32 in working coords, visible [N, T] bool, backend_meta).
_TRACKER_BACKEND_REGISTRY: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, dict[str, Any]]]] = {}


def register_tracker_backend(
    name: str,
    fn: Callable[..., tuple[np.ndarray, np.ndarray, dict[str, Any]]],
) -> None:
    """Register an external dense point-tracker backend (e.g., CoTracker3)."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Tracker backend name must be non-empty")
    if not callable(fn):
        raise TypeError("Tracker backend must be callable")
    _TRACKER_BACKEND_REGISTRY[key] = fn


def unregister_tracker_backend(name: str) -> None:
    """Remove a previously registered tracker backend if present."""
    _TRACKER_BACKEND_REGISTRY.pop(str(name).strip().lower(), None)


def list_tracker_backends() -> list[str]:
    """Return built-in plus registered tracker backend names."""
    return sorted(set(SUPPORTED_BACKENDS) | set(_TRACKER_BACKEND_REGISTRY.keys()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_uniform_frames(
    video_path: str | Path,
    *,
    n_frames: int = 28,
    max_work_width: int = 320,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode uniformly spaced BGR frames using fast grab/retrieve sequential scanning."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    if int(n_frames) < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}")
    if int(max_work_width) < 32:
        raise ValueError(f"max_work_width must be >= 32, got {max_work_width}")

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    prop_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0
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
            # If container header overstated frame count (early EOF) or missed the true final frame,
            # reopen and resample uniformly over the actual decodable frame count.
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
                        set(np.rint(np.linspace(0, actual_total - 1, min(int(n_frames), actual_total))).astype(int).tolist())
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
                    set(np.rint(np.linspace(0, actual_total - 1, min(int(n_frames), actual_total))).astype(int).tolist())
                )
                frames = [all_frames[k] for k in picks]
                sampled_indices = picks
    finally:
        cap.release()

    if len(frames) < 2:
        raise RuntimeError(f"Video has fewer than 2 decodable frames: {vp} (decoded={len(frames)})")

    # Normalize frame dimensions from actual decoded frame 0.
    fh0, fw0 = frames[0].shape[:2]
    orig_w = fw0 if fw0 > 0 else orig_w
    orig_h = fh0 if fh0 > 0 else orig_h
    if orig_w <= 0 or orig_h <= 0:
        raise RuntimeError(f"Invalid video dimensions {orig_w}x{orig_h}")

    # Ensure 3-channel uint8 BGR
    norm_frames: list[np.ndarray] = []
    scale = min(1.0, float(max_work_width) / float(orig_w))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(24, int(round(orig_h * scale)))
    for fr in frames:
        if fr.ndim == 2:
            fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
        elif fr.shape[2] == 4:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGRA2BGR)
        if fr.shape[1] != work_w or fr.shape[0] != work_h:
            fr = cv2.resize(fr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        norm_frames.append(np.ascontiguousarray(fr, dtype=np.uint8))

    total_est = actual_total if actual_total >= len(norm_frames) else max(prop_total, len(norm_frames))
    meta = {
        "path": str(vp),
        "source_sha256": sha256_file(vp),
        "width": int(orig_w),
        "height": int(orig_h),
        "work_width": int(work_w),
        "work_height": int(work_h),
        "scale_x_to_orig": float(orig_w) / float(work_w),
        "scale_y_to_orig": float(orig_h) / float(work_h),
        "fps": round(float(fps), 3),
        "total_frames": int(total_est),
        "sampled_frames": int(len(norm_frames)),
        "sampled_indices": [int(i) for i in sampled_indices],
        "duration_s": round(float(total_est) / float(fps), 3),
    }
    return norm_frames, meta


def _validate_and_resize_mask(
    mask: np.ndarray | None,
    work_h: int,
    work_w: int,
    name: str,
) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError(f"{name} must be a 2D array with shape >= (4, 4), got {arr.shape}")
    bin_u8 = (arr.astype(np.float64) > 0.5).astype(np.uint8) if arr.dtype != np.bool_ else arr.astype(np.uint8)
    if bin_u8.shape != (work_h, work_w):
        bin_u8 = cv2.resize(bin_u8, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
    return bin_u8 > 0


def _validate_and_resize_depth(
    depth: np.ndarray | None,
    work_h: int,
    work_w: int,
) -> np.ndarray | None:
    if depth is None:
        return None
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError(f"frame0_depth must be a 2D numeric array with shape >= (4, 4), got {arr.shape}")
    if arr.shape != (work_h, work_w):
        arr = cv2.resize(arr, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
    return arr


def _estimate_homography_orb(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Estimate H mapping gray_b -> gray_a; return (H, inlier_ratio, median_corner_shift_px)."""
    h, w = gray_a.shape[:2]
    orb = cv2.ORB_create(nfeatures=800)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 16 or len(kp_b) < 16:
        return np.eye(3, dtype=np.float64), 0.0, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des_b, des_a), key=lambda m: m.distance)[:240]
    if len(matches) < 16:
        return np.eye(3, dtype=np.float64), 0.0, 0.0
    pts_b = np.float32([kp_b[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_a = np.float32([kp_a[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 3.0)
    if H is None or mask is None or not np.isfinite(H).all():
        return np.eye(3, dtype=np.float64), 0.0, 0.0
    inlier_ratio = float(mask.ravel().mean())
    if inlier_ratio < 0.45:
        return np.eye(3, dtype=np.float64), inlier_ratio, 0.0
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H)
    if warped is None or not np.isfinite(warped).all():
        return np.eye(3, dtype=np.float64), 0.0, 0.0
    shift = float(np.median(np.linalg.norm(warped - corners, axis=2)))
    return H, inlier_ratio, shift


def _stabilize_frames_if_needed(
    frames: list[np.ndarray],
) -> tuple[list[np.ndarray], bool, float]:
    """Warp frames to frame 0 only when subtle global camera drift is reliably detected."""
    h, w = frames[0].shape[:2]
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    g_end = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY)
    _, inlier_end, shift_end = _estimate_homography_orb(g0, g_end)
    max_allowed = 0.12 * float(min(h, w))
    if inlier_end < 0.50 or shift_end < 2.0 or shift_end > max_allowed:
        return frames, False, float(shift_end)

    stabilized = [frames[0]]
    shifts = [0.0]
    for fr in frames[1:]:
        gt = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        H, inl, sh = _estimate_homography_orb(g0, gt)
        if inl >= 0.45 and 0.5 <= sh <= max_allowed:
            wfr = cv2.warpPerspective(fr, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            stabilized.append(wfr)
            shifts.append(sh)
        else:
            stabilized.append(fr)
            shifts.append(0.0)
    return stabilized, True, float(max(shifts))


def _make_grid_points(work_w: int, work_h: int, grid_step_px: int, mask: np.ndarray | None = None) -> np.ndarray:
    step = max(4, int(grid_step_px))
    xs = np.arange(step // 2, work_w - step // 2 + 1, step, dtype=np.float32)
    ys = np.arange(step // 2, work_h - step // 2 + 1, step, dtype=np.float32)
    if xs.size == 0:
        xs = np.array([work_w * 0.5], dtype=np.float32)
    if ys.size == 0:
        ys = np.array([work_h * 0.5], dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    if mask is not None and mask.any():
        xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, work_w - 1)
        yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, work_h - 1)
        keep = mask[yi, xi]
        if int(keep.sum()) >= 16:
            pts = pts[keep]
    return pts.astype(np.float32)


def _run_cotracker3_builtin(
    frames_bgr: list[np.ndarray],
    seed_xy: np.ndarray,
    *,
    fb_err_thresh_px: float,
    scale_to_orig: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Optional CoTracker3 predictor adapter (requires `torch` + `cotracker`)."""
    del fb_err_thresh_px, scale_to_orig
    try:
        import torch  # type: ignore
        from cotracker.predictor import CoTrackerPredictor  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            f"CoTracker3 backend requested but unavailable ({exc!r}); "
            "install `cotracker` or set allow_backend_fallback=True for pure-CPU lk_cpu."
        ) from exc

    rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr], axis=0)
    video_t = torch.from_numpy(rgb).permute(0, 3, 1, 2).float()[None]  # (1, T, 3, H, W)
    queries = np.concatenate(
        [np.zeros((len(seed_xy), 1), dtype=np.float32), seed_xy.astype(np.float32)], axis=1
    )
    queries_t = torch.from_numpy(queries)[None]
    predictor = CoTrackerPredictor()
    if hasattr(torch, "npu") and torch.npu.is_available():
        device = "npu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    predictor = predictor.to(device)
    with torch.no_grad():
        pred_tracks, pred_vis = predictor(video_t.to(device), queries=queries_t.to(device))
    tracks_xy = pred_tracks[0].permute(1, 0, 2).detach().cpu().numpy().astype(np.float32)  # (N, T, 2)
    vis = pred_vis[0].permute(1, 0).detach().cpu().numpy() > 0.5  # (N, T)
    return tracks_xy, vis, {"provider": "cotracker3_builtin", "device": device}


def _track_lk_multianchor(
    grays: list[np.ndarray],
    flow_mags_work: np.ndarray,
    *,
    grid_step_px: int,
    fb_err_thresh_px: float,
    scale_to_orig: float,
    workspace_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Multi-anchor forward-backward consistent Lucas-Kanade grid point tracker.

    Tracks initial grid points from frame 0 AND spawns new grid points in newly
    active motion regions (e.g. arms entering mid-video) when no live track is
    nearby. Every transition enforces bidirectional consistency
    `fb_err_orig_px < fb_err_thresh_px`.

    Returns:
        tracks_xy: (N, T, 2) float32 array (NaN where not active/visible)
        visible: (N, T) bool array
        max_fb_err_orig: (N,) float32 array of worst FB error per track (orig px)
        stats: dict with seeding & FB consistency counts
    """
    T = len(grays)
    wh, ww = grays[0].shape[:2]
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    fb_thresh_work = float(fb_err_thresh_px) / max(float(scale_to_orig), 1e-6)
    base_grid = _make_grid_points(ww, wh, grid_step_px, mask=workspace_mask)

    # Filter frame-0 seeds by local gradient texture so flat walls don't waste LK work,
    # while keeping at least 64 points even on very simple synthetic images.
    gx0 = cv2.Sobel(grays[0], cv2.CV_32F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(grays[0], cv2.CV_32F, 0, 1, ksize=3)
    grad0 = np.hypot(gx0, gy0)
    # Include both textured frame-0 points AND points that ever experience motion!
    max_flow_any = flow_mags_work.max(axis=0) if flow_mags_work.shape[0] > 0 else np.zeros((wh, ww), dtype=np.float32)
    bxi = np.clip(np.rint(base_grid[:, 0]).astype(int), 0, ww - 1)
    byi = np.clip(np.rint(base_grid[:, 1]).astype(int), 0, wh - 1)
    textured = (grad0[byi, bxi] > 8.0) | (max_flow_any[byi, bxi] > 0.8)
    seed0 = base_grid[textured] if int(textured.sum()) >= 32 else base_grid

    # Active track pools stored dynamically, then assembled into (N, T, 2)
    max_tracks = max(len(seed0) * 3, 2400)
    tracks_xy = np.full((max_tracks, T, 2), np.nan, dtype=np.float32)
    visible = np.zeros((max_tracks, T), dtype=bool)
    max_fb_err = np.zeros((max_tracks,), dtype=np.float32)

    n_used = len(seed0)
    tracks_xy[:n_used, 0, :] = seed0
    visible[:n_used, 0] = True
    live_ids = np.arange(n_used, dtype=np.int32)

    total_transitions = 0
    fb_passed_transitions = 0
    fb_err_sum = 0.0
    spawn_min_dist2 = float((max(8.0, grid_step_px * 0.75)) ** 2)

    for t in range(T - 1):
        if live_ids.size > 0:
            p0 = tracks_xy[live_ids, t, :].reshape(-1, 1, 2).astype(np.float32)
            p1, st_f, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 1], p0, None, **lk_params)
            if p1 is not None and st_f is not None:
                p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(grays[t + 1], grays[t], p1, None, **lk_params)
                total_transitions += int(live_ids.size)
                if p0_back is not None and st_b is not None:
                    fb_work = np.linalg.norm(p0_back.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
                    p1_xy = p1.reshape(-1, 2)
                    in_bounds = (
                        np.isfinite(p1_xy[:, 0])
                        & np.isfinite(p1_xy[:, 1])
                        & (p1_xy[:, 0] >= 1.0)
                        & (p1_xy[:, 0] <= ww - 2.0)
                        & (p1_xy[:, 1] >= 1.0)
                        & (p1_xy[:, 1] <= wh - 2.0)
                    )
                    ok = (st_f.ravel() == 1) & (st_b.ravel() == 1) & in_bounds & (fb_work < fb_thresh_work)
                    fb_passed_transitions += int(ok.sum())
                    if np.any(ok):
                        kept_ids = live_ids[ok]
                        kept_xy = p1_xy[ok]
                        kept_err_orig = fb_work[ok] * float(scale_to_orig)
                        tracks_xy[kept_ids, t + 1, :] = kept_xy
                        visible[kept_ids, t + 1] = True
                        max_fb_err[kept_ids] = np.maximum(max_fb_err[kept_ids], kept_err_orig)
                        fb_err_sum += float(kept_err_orig.sum())
                        live_ids = kept_ids
                    else:
                        live_ids = np.empty((0,), dtype=np.int32)
                else:
                    live_ids = np.empty((0,), dtype=np.int32)
            else:
                live_ids = np.empty((0,), dtype=np.int32)

        # Periodically spawn new tracks in active motion areas without nearby live tracks
        if (t + 1) < T - 1 and (t % 2 == 0) and n_used < max_tracks - 16:
            fmag_next = flow_mags_work[min(t + 1, flow_mags_work.shape[0] - 1)]
            hot = fmag_next[byi, bxi] > 1.0
            cand = base_grid[hot]
            if cand.shape[0] > 0:
                if live_ids.size > 0:
                    cur_live = tracks_xy[live_ids, t + 1, :]
                    d2 = ((cand[:, None, :] - cur_live[None, :, :]) ** 2).sum(axis=2)
                    far_enough = d2.min(axis=1) >= spawn_min_dist2
                    cand = cand[far_enough]
                if cand.shape[0] > 0:
                    room = max_tracks - n_used
                    cand = cand[: min(cand.shape[0], room, 96)]
                    new_ids = np.arange(n_used, n_used + cand.shape[0], dtype=np.int32)
                    tracks_xy[new_ids, t + 1, :] = cand
                    visible[new_ids, t + 1] = True
                    n_used += int(cand.shape[0])
                    live_ids = np.concatenate([live_ids, new_ids]) if live_ids.size > 0 else new_ids

    tracks_xy = tracks_xy[:n_used]
    visible = visible[:n_used]
    max_fb_err = max_fb_err[:n_used]
    fb_ratio = float(fb_passed_transitions) / float(max(total_transitions, 1))
    mean_fb = float(fb_err_sum) / float(max(fb_passed_transitions, 1))
    return tracks_xy, visible, max_fb_err, {
        "tracks_seeded": int(n_used),
        "total_transitions": int(total_transitions),
        "fb_passed_transitions": int(fb_passed_transitions),
        "fb_consistent_ratio": round(fb_ratio, 4),
        "mean_fb_err_px": round(mean_fb, 4),
    }


def _compute_dense_flow_field(
    grays: list[np.ndarray],
    flow_width: int = 192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense Farneback flow on a compact pyramid and upsample magnitude to work res.

    Returns:
        flows_small: (T-1, fh, fw, 2) float32 in working-pixel displacement units
        mags_small: (T-1, fh, fw) float32 in working-pixel displacement units
        mags_work: (T-1, wh, ww) float32 in working-pixel displacement units
    """
    T = len(grays)
    wh, ww = grays[0].shape[:2]
    scale = min(1.0, float(flow_width) / float(ww))
    fw = max(32, int(round(ww * scale)))
    fh = max(24, int(round(wh * scale)))
    sx = float(ww) / float(fw)
    sy = float(wh) / float(fh)

    g_small = [
        cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA) if (fw != ww or fh != wh) else g
        for g in grays
    ]
    flows_small = np.zeros((T - 1, fh, fw, 2), dtype=np.float32)
    mags_small = np.zeros((T - 1, fh, fw), dtype=np.float32)
    mags_work = np.zeros((T - 1, wh, ww), dtype=np.float32)
    for t in range(T - 1):
        fl = cv2.calcOpticalFlowFarneback(
            g_small[t], g_small[t + 1], None,
            pyr_scale=0.5, levels=3, winsize=13, iterations=3, poly_n=5, poly_sigma=1.1, flags=0,
        )
        fl_w = np.empty_like(fl)
        fl_w[..., 0] = fl[..., 0] * sx
        fl_w[..., 1] = fl[..., 1] * sy
        mg = np.hypot(fl_w[..., 0], fl_w[..., 1])
        flows_small[t] = fl_w
        mags_small[t] = mg
        mags_work[t] = cv2.resize(mg, (ww, wh), interpolation=cv2.INTER_LINEAR) if (fw != ww or fh != wh) else mg
    return flows_small, mags_small, mags_work


def _summarize_track_records(
    tracks_xy: np.ndarray,
    visible: np.ndarray,
    max_fb_err: np.ndarray,
    *,
    work_w: int,
    work_h: int,
    scale_x: float,
    scale_y: float,
    min_track_len_orig_px: float,
) -> list[dict[str, Any]]:
    """Build compact per-track summaries for moving tracks."""
    records: list[dict[str, Any]] = []
    N, T, _ = tracks_xy.shape
    for i in range(N):
        v_idx = np.flatnonzero(visible[i])
        if v_idx.size < 2:
            continue
        pts_w = tracks_xy[i, v_idx, :]
        if not np.isfinite(pts_w).all():
            continue
        pts_orig = np.stack([pts_w[:, 0] * scale_x, pts_w[:, 1] * scale_y], axis=1)
        diffs = np.diff(pts_orig, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        path_len = float(seg_lens.sum())
        if path_len < min_track_len_orig_px:
            continue
        net_disp = float(np.linalg.norm(pts_orig[-1] - pts_orig[0]))
        max_step = float(seg_lens.max()) if seg_lens.size else 0.0
        # Reject pure subpixel Brownian sensor-noise random walks (long cumulative jitter with tiny net & step!)
        if net_disp < 0.45 * min_track_len_orig_px and max_step < 0.30 * min_track_len_orig_px:
            continue
        pts_uv = np.stack([pts_w[:, 0] / float(work_w), pts_w[:, 1] / float(work_h)], axis=1)
        records.append({
            "t_start": int(v_idx[0]),
            "t_end": int(v_idx[-1]),
            "t_indices": v_idx,
            "pts_w": pts_w,
            "pts_orig": pts_orig,
            "pts_uv": pts_uv,
            "path_len_px": path_len,
            "net_disp_px": net_disp,
            "max_fb_err_px": (float(max_fb_err[i]) if math.isfinite(float(max_fb_err[i])) else None),
        })
    records.sort(key=lambda r: (r["net_disp_px"] + 0.35 * r["path_len_px"]), reverse=True)
    return records


def track_dense_video_motion(
    video_mp4: str | Path,
    *,
    n_frames: int = 28,
    grid_step_px: int = 16,
    fb_err_thresh_px: float = 2.0,
    backend: str = "lk_cpu",
    allow_backend_fallback: bool = True,
    max_work_width: int = 320,
    frame0_depth: np.ndarray | None = None,
    frame0_robot_mask: np.ndarray | None = None,
    frame0_foreground_mask: np.ndarray | None = None,
    stabilize_camera: bool = False,
) -> dict[str, Any]:
    """Track dense motion across uniformly sampled video frames (pure CPU default).

    Returns both structured JSON-safe tracking metrics and internal arrays (under
    `_arrays`, omitted by `extract_action_trajectory_summary`) so downstream
    stages can inspect dense tracks and motion fields without re-decoding video.
    """
    t0 = time.perf_counter()
    if int(grid_step_px) <= 0:
        raise ValueError(f"grid_step_px must be > 0, got {grid_step_px}")
    fb_thresh_f = float(fb_err_thresh_px)
    if (not math.isfinite(fb_thresh_f)) or fb_thresh_f <= 0.0:
        raise ValueError(f"fb_err_thresh_px must be finite and > 0, got {fb_err_thresh_px}")
    backend_req = str(backend).strip().lower()
    known_backends = set(SUPPORTED_BACKENDS) | set(_TRACKER_BACKEND_REGISTRY.keys())
    if backend_req not in known_backends:
        raise ValueError(f"Unknown backend {backend!r}; supported: {sorted(known_backends)}")

    frames, meta = decode_uniform_frames(video_mp4, n_frames=n_frames, max_work_width=max_work_width)
    work_h, work_w = meta["work_height"], meta["work_width"]
    scale_x, scale_y = meta["scale_x_to_orig"], meta["scale_y_to_orig"]
    scale_max = max(scale_x, scale_y)

    robot_mask = _validate_and_resize_mask(frame0_robot_mask, work_h, work_w, "frame0_robot_mask")
    fg_mask = _validate_and_resize_mask(frame0_foreground_mask, work_h, work_w, "frame0_foreground_mask")
    depth_map = _validate_and_resize_depth(frame0_depth, work_h, work_w)

    # Derive optional depth-assisted workspace mask if depth has valid finite interior range.
    depth_workspace_mask: np.ndarray | None = None
    if depth_map is not None:
        valid_d = np.isfinite(depth_map) & (depth_map > 0.02) & (depth_map < 20.0)
        if int(valid_d.sum()) >= 32:
            d_hi = float(np.percentile(depth_map[valid_d], 96))
            depth_workspace_mask = valid_d & (depth_map <= d_hi * 1.05)

    workspace_mask = fg_mask
    if depth_workspace_mask is not None:
        workspace_mask = depth_workspace_mask if workspace_mask is None else (workspace_mask & depth_workspace_mask)
    fg_mask_effective = bool(fg_mask is not None and int(fg_mask.sum()) >= 16)
    workspace_mask_effective = bool(workspace_mask is not None and int(workspace_mask.sum()) >= 16)

    camera_stabilized = False
    camera_motion_px = 0.0
    if stabilize_camera and len(frames) >= 2:
        frames, camera_stabilized, cam_shift_w = _stabilize_frames_if_needed(frames)
        camera_motion_px = float(cam_shift_w) * scale_max

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    flows_small, mags_small, mags_work = _compute_dense_flow_field(grays, flow_width=160)

    # Adaptive noise floor from pixel-wise flow quantiles across frames.
    # For static/noisy videos, median flow across pixels & frames captures sensor jitter.
    flow_noise_w = float(np.percentile(mags_small, 75)) + 0.65
    # Also compute frame-to-frame absolute grayscale difference (robust against Farneback noise hallucination!)
    T = len(grays)
    diff_mags_small = np.zeros_like(mags_small)
    fh, fw = mags_small.shape[1], mags_small.shape[2]
    g_s = [cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32) for g in grays]
    for t in range(T - 1):
        diff_mags_small[t] = cv2.GaussianBlur(np.abs(g_s[t + 1] - g_s[t]), (5, 5), 0)

    # Combined real-motion gate: requires BOTH optical flow AND real brightness change
    # (prevents pure i.i.d. Gaussian noise from triggering false motion!).
    diff_p90 = float(np.percentile(diff_mags_small, 90))
    diff_med = float(np.median(diff_mags_small))
    diff_mad = float(np.median(np.abs(diff_mags_small - diff_med)))
    # In pure i.i.d. noise, blurred abs-diff is spatially uniform (p99 ~ median + 3*MAD).
    # Real motion produces concentrated high-contrast edges & blobs well above median + 4.5*MAD.
    diff_thr = max(7.0, diff_med + 4.5 * max(diff_mad, 0.5))
    flow_thr_w = max(1.35, min(3.5, flow_noise_w))

    # Per-frame active motion map on small grid
    active_flow_small = np.where(
        (mags_small > flow_thr_w) & (diff_mags_small > diff_thr),
        np.maximum(0.0, mags_small - 0.8 * flow_thr_w),
        0.0,
    ).astype(np.float32)
    frame_motion_energy = active_flow_small.mean(axis=(1, 2)).astype(np.float64)

    # Dispatch dense point tracking backend
    backend_used = backend_req
    fallback_reason: str | None = None
    backend_extra: dict[str, Any] = {}

    if backend_req in _TRACKER_BACKEND_REGISTRY:
        seed0 = _make_grid_points(work_w, work_h, grid_step_px, mask=workspace_mask)
        try:
            tracks_xy, visible, backend_extra = _TRACKER_BACKEND_REGISTRY[backend_req](
                frames, seed0, fb_err_thresh_px=float(fb_err_thresh_px), scale_to_orig=scale_max
            )
            tracks_xy = np.asarray(tracks_xy, dtype=np.float32)
            visible = np.asarray(visible, dtype=bool)
            if tracks_xy.ndim != 3 or tracks_xy.shape[1] != T or tracks_xy.shape[2] != 2:
                raise ValueError(f"Custom backend returned invalid tracks_xy shape {tracks_xy.shape}, expected (N, {T}, 2)")
            if visible.shape != (tracks_xy.shape[0], T):
                raise ValueError(f"Custom backend returned invalid visible shape {visible.shape}")
            # Validate backend_extra is strictly JSON-serializable without NaN/Inf
            json.dumps(backend_extra, allow_nan=False)
            finite_mask = np.isfinite(tracks_xy).all(axis=2)
            visible = visible & finite_mask
            tracks_xy = np.where(finite_mask[:, :, None], tracks_xy, 0.0).astype(np.float32)
            max_fb_err = np.full((tracks_xy.shape[0],), np.nan, dtype=np.float32)
            lk_stats = {
                "tracks_seeded": int(tracks_xy.shape[0]),
                "total_transitions": int(max(0, tracks_xy.shape[0] * (T - 1))),
                "fb_passed_transitions": None,
                "fb_check_performed": False,
                "fb_consistent_ratio": None,
                "mean_fb_err_px": None,
                "visible_ratio": round(float(visible.mean()), 4) if visible.size else 0.0,
            }
        except Exception as exc:
            if not allow_backend_fallback:
                raise
            fallback_reason = f"{backend_req}_failed:{exc!r}"
            backend_used = "lk_cpu"
            backend_extra = {}
            tracks_xy, visible, max_fb_err, lk_stats = _track_lk_multianchor(
                grays, mags_work,
                grid_step_px=grid_step_px,
                fb_err_thresh_px=float(fb_err_thresh_px),
                scale_to_orig=scale_max,
                workspace_mask=workspace_mask,
            )
    elif backend_req == "cotracker3":
        seed0 = _make_grid_points(work_w, work_h, grid_step_px, mask=workspace_mask)
        try:
            tracks_xy, visible, backend_extra = _run_cotracker3_builtin(
                frames, seed0, fb_err_thresh_px=float(fb_err_thresh_px), scale_to_orig=scale_max
            )
            tracks_xy = np.asarray(tracks_xy, dtype=np.float32)
            visible = np.asarray(visible, dtype=bool)
            if tracks_xy.ndim != 3 or tracks_xy.shape[1] != T or tracks_xy.shape[2] != 2:
                raise ValueError(f"CoTracker3 backend returned invalid tracks_xy shape {tracks_xy.shape}")
            if visible.shape != (tracks_xy.shape[0], T):
                raise ValueError(f"CoTracker3 backend returned invalid visible shape {visible.shape}")
            # Validate backend_extra is strictly JSON-serializable without NaN/Inf
            json.dumps(backend_extra, allow_nan=False)
            finite_mask = np.isfinite(tracks_xy).all(axis=2)
            visible = visible & finite_mask
            tracks_xy = np.where(finite_mask[:, :, None], tracks_xy, 0.0).astype(np.float32)
            max_fb_err = np.full((tracks_xy.shape[0],), np.nan, dtype=np.float32)
            lk_stats = {
                "tracks_seeded": int(tracks_xy.shape[0]),
                "total_transitions": int(max(0, tracks_xy.shape[0] * (T - 1))),
                "fb_passed_transitions": None,
                "fb_check_performed": False,
                "fb_consistent_ratio": None,
                "mean_fb_err_px": None,
                "visible_ratio": round(float(visible.mean()), 4) if visible.size else 0.0,
            }
        except Exception as exc:
            if not allow_backend_fallback:
                raise
            fallback_reason = str(exc)
            backend_used = "lk_cpu"
            backend_extra = {}
            tracks_xy, visible, max_fb_err, lk_stats = _track_lk_multianchor(
                grays, mags_work,
                grid_step_px=grid_step_px,
                fb_err_thresh_px=float(fb_err_thresh_px),
                scale_to_orig=scale_max,
                workspace_mask=workspace_mask,
            )
    else:
        tracks_xy, visible, max_fb_err, lk_stats = _track_lk_multianchor(
            grays, mags_work,
            grid_step_px=grid_step_px,
            fb_err_thresh_px=float(fb_err_thresh_px),
            scale_to_orig=scale_max,
            workspace_mask=workspace_mask,
        )

    orig_diag = math.hypot(meta["width"], meta["height"])
    min_track_len = max(8.0, 0.014 * orig_diag)
    active_tracks = _summarize_track_records(
        tracks_xy, visible, max_fb_err,
        work_w=work_w, work_h=work_h,
        scale_x=scale_x, scale_y=scale_y,
        min_track_len_orig_px=min_track_len,
    )

    dt = time.perf_counter() - t0
    return {
        "video_meta": meta,
        "tracking": {
            "backend_requested": backend_req,
            "backend_used": backend_used,
            "fallback_reason": fallback_reason,
            "backend_extra": backend_extra,
            "grid_step_px": int(grid_step_px),
            "fb_err_thresh_px": float(fb_err_thresh_px),
            "tracks_seeded": int(lk_stats["tracks_seeded"]),
            "tracks_active": int(len(active_tracks)),
            "fb_check_performed": bool(lk_stats.get("fb_check_performed", True)),
            "fb_consistent_ratio": (
                float(lk_stats["fb_consistent_ratio"]) if lk_stats["fb_consistent_ratio"] is not None else None
            ),
            "mean_fb_err_px": (
                float(lk_stats["mean_fb_err_px"]) if lk_stats["mean_fb_err_px"] is not None else None
            ),
            "camera_stabilized": bool(camera_stabilized),
            "camera_motion_px": round(float(camera_motion_px), 3),
            "flow_thr_work_px": round(float(flow_thr_w), 3),
            "diff_thr_gray": round(float(diff_thr), 3),
            "diff_p90_gray": round(float(diff_p90), 3),
            "runtime_s": round(float(dt), 4),
        },
        "_arrays": {
            "frames": frames,
            "grays": grays,
            "flows_small": flows_small,
            "mags_small": mags_small,
            "diff_mags_small": diff_mags_small,
            "active_flow_small": active_flow_small,
            "mags_work": mags_work,
            "frame_motion_energy": frame_motion_energy,
            "tracks_xy": tracks_xy,
            "visible": visible,
            "max_fb_err": max_fb_err,
            "active_tracks": active_tracks,
            "robot_mask": robot_mask,
            "foreground_mask": fg_mask,
            "foreground_mask_effective": fg_mask_effective,
            "depth_map": depth_map,
            "workspace_mask": workspace_mask,
            "workspace_mask_effective": workspace_mask_effective,
        },
    }


def detect_active_arm_side(motion: dict[str, Any]) -> dict[str, Any]:
    """Identify which arm(s) perform the manipulation: left, right, bimanual, or single.

    Uses boundary-entry motion energy (left/bottom-left vs right/bottom-right vs
    top border strips), left/right half energy distribution, and temporal
    simultaneous two-component bilateral motion checks — zero robot-name rules.
    """
    arr = motion["_arrays"]
    active_flow = arr["active_flow_small"]  # (T-1, fh, fw)
    Tm1, fh, fw = active_flow.shape
    total_energy = float(active_flow.sum())
    peak_frame_energy = float(arr["frame_motion_energy"].max()) if Tm1 > 0 else 0.0
    n_active_tracks = int(motion["tracking"]["tracks_active"])

    # If virtually no real motion above noise floor, report "single" with 0 confidence.
    if total_energy < 1e-3 or (peak_frame_energy < 0.015 and n_active_tracks < 3):
        return {
            "active_arm_side": "single",
            "active_arm_confidence": 0.0,
            "arm_motion_breakdown": {
                "left_root_share": 0.0,
                "right_root_share": 0.0,
                "top_root_share": 0.0,
                "left_half_share": 0.0,
                "right_half_share": 0.0,
                "simultaneous_two_blob_frames": 0,
                "left_root_active_frames": 0,
                "right_root_active_frames": 0,
                "top_root_active_frames": 0,
                "total_motion_energy": round(total_energy, 3),
            },
        }

    yy, xx = np.mgrid[0:fh, 0:fw]
    uu = xx / float(max(fw - 1, 1))
    vv = yy / float(max(fh - 1, 1))

    # Disjoint boundary-entry zones:
    # - top_band: overhead / single-arm top mount (including top-left / top-right corners above v=0.16)
    # - left_root: left side border (u < 0.17, v >= 0.16) OR bottom-left base (u < 0.44, v > 0.80)
    # - right_root: right side border (u > 0.83, v >= 0.16) OR bottom-right base (u > 0.56, v > 0.80)
    top_band = vv < 0.16
    left_root = ((uu < 0.17) & (vv >= 0.16)) | ((uu < 0.44) & (vv > 0.80))
    right_root = ((uu > 0.83) & (vv >= 0.16)) | ((uu > 0.56) & (vv > 0.80))

    # Normalize each root band's motion energy by mean-per-pixel intensity AND raw sum
    # so a tiny object sitting in a corner cannot overpower an arm entering a border.
    e_left_root = float(active_flow[:, left_root].sum())
    e_right_root = float(active_flow[:, right_root].sum())
    e_top_root = float(active_flow[:, top_band].sum())
    e_root_tot = e_left_root + e_right_root + e_top_root + 1e-6

    left_root_share = e_left_root / e_root_tot
    right_root_share = e_right_root / e_root_tot
    top_root_share = e_top_root / e_root_tot

    left_half_e = float(active_flow[:, :, : fw // 2].sum())
    right_half_e = float(active_flow[:, :, fw // 2 :].sum())
    half_tot = left_half_e + right_half_e + 1e-6
    left_half_share = left_half_e / half_tot
    right_half_share = right_half_e / half_tot

    # Per-frame root activity & simultaneous disconnected bilateral components
    min_root_frame_e = max(12.0, 0.0005 * float(fh * fw) * 2.0)
    left_root_frames = int(np.sum(active_flow[:, left_root].sum(axis=1) > min_root_frame_e))
    right_root_frames = int(np.sum(active_flow[:, right_root].sum(axis=1) > min_root_frame_e))
    top_root_frames = int(np.sum(active_flow[:, top_band].sum(axis=1) > min_root_frame_e))

    sim_two_blob_frames = 0
    min_blob_area = max(10, int(0.006 * fh * fw))
    for t in range(Tm1):
        bm = (active_flow[t] > 0.45).astype(np.uint8)
        nl, _, st, cent = cv2.connectedComponentsWithStats(bm, connectivity=8)
        left_blobs = []
        right_blobs = []
        for k in range(1, nl):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < min_blob_area:
                continue
            cx = float(cent[k, 0]) / float(fw)
            x0 = float(st[k, cv2.CC_STAT_LEFT]) / float(fw)
            x1 = float(st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH]) / float(fw)
            if cx < 0.44 and x1 < 0.62:
                left_blobs.append((cx, x0, x1, area))
            elif cx > 0.56 and x0 > 0.38:
                right_blobs.append((cx, x0, x1, area))
        if left_blobs and right_blobs:
            # Verify clear horizontal separation between best left and right moving blobs
            bl = max(left_blobs, key=lambda b: b[3])
            br = max(right_blobs, key=lambda b: b[3])
            if (br[0] - bl[0]) >= 0.22:
                sim_two_blob_frames += 1

    # Also check interior-only lateral balance when an arm doesn't touch image border
    # (e.g. compact synthetic arms starting inside the frame).
    lat_min = min(left_root_share, right_root_share)
    lat_max = max(left_root_share, right_root_share)
    has_root_signal = (e_left_root + e_right_root + e_top_root) > max(20.0, 0.04 * total_energy)

    # Decision tree (strictly geometric, zero robot/video hardcoding):
    # 1. Bimanual: both left and right lateral roots carry substantial motion energy
    #    (simultaneously OR sequentially across phases), OR >= 3 simultaneous well-separated
    #    bilateral moving components with both halves active.
    bimanual_by_roots = (
        has_root_signal
        and lat_min >= 0.20
        and left_root_frames >= 2
        and right_root_frames >= 2
        and min(left_half_share, right_half_share) >= 0.20
    )
    bimanual_by_blobs = (
        sim_two_blob_frames >= max(3, Tm1 // 8)
        and min(left_half_share, right_half_share) >= 0.24
        and (top_root_share < 0.45)
    )

    if bimanual_by_roots or bimanual_by_blobs:
        side = "bimanual"
        balance = min(left_half_share, right_half_share) / max(max(left_half_share, right_half_share), 1e-6)
        root_bal = lat_min / max(lat_max, 1e-6) if lat_max > 0 else 0.0
        conf = min(0.98, 0.55 + 0.25 * balance + 0.20 * max(root_bal, min(1.0, sim_two_blob_frames / 8.0)))
    elif has_root_signal and (
        (top_root_share >= 0.42 and top_root_share >= max(left_root_share, right_root_share) * 0.90)
        or (
            top_root_share >= 0.34
            and top_root_frames >= max(left_root_frames, right_root_frames)
            and min(left_root_share, right_root_share) < 0.12
        )
    ):
        # Single overhead / top-mounted arm entering from the top edge
        side = "single"
        conf = min(0.95, 0.55 + 0.40 * top_root_share)
    else:
        # Fuse lateral root energy (weighted 0.65 when present) and half-frame energy (0.35)
        if has_root_signal and (left_root_share + right_root_share) >= 0.35:
            lr_norm_l = left_root_share / max(left_root_share + right_root_share, 1e-6)
            lr_norm_r = right_root_share / max(left_root_share + right_root_share, 1e-6)
            score_l = 0.65 * lr_norm_l + 0.35 * left_half_share
            score_r = 0.65 * lr_norm_r + 0.35 * right_half_share
        else:
            score_l = left_half_share
            score_r = right_half_share

        if score_l >= 0.66 and (not has_root_signal or top_root_share < 0.50):
            side = "left"
            conf = min(0.96, 0.50 + 0.50 * min(1.0, (score_l - 0.5) * 2.0))
        elif score_r >= 0.66 and (not has_root_signal or top_root_share < 0.50):
            side = "right"
            conf = min(0.96, 0.50 + 0.50 * min(1.0, (score_r - 0.5) * 2.0))
        else:
            side = "single"
            conf = round(0.55 + 0.25 * (1.0 - abs(score_l - score_r)), 4)

    return {
        "active_arm_side": side,
        "active_arm_confidence": round(float(conf), 4),
        "arm_motion_breakdown": {
            "left_root_share": round(float(left_root_share), 4),
            "right_root_share": round(float(right_root_share), 4),
            "top_root_share": round(float(top_root_share), 4),
            "left_half_share": round(float(left_half_share), 4),
            "right_half_share": round(float(right_half_share), 4),
            "simultaneous_two_blob_frames": int(sim_two_blob_frames),
            "left_root_active_frames": int(left_root_frames),
            "right_root_active_frames": int(right_root_frames),
            "top_root_active_frames": int(top_root_frames),
            "total_motion_energy": round(total_energy, 3),
        },
    }


def _compute_lab_hist(lab_img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compact normalized Lab histogram for appearance conservation scoring."""
    pix = lab_img[mask]
    if pix.shape[0] == 0:
        return np.zeros((24,), dtype=np.float32)
    h_l, _ = np.histogram(pix[:, 0], bins=8, range=(0.0, 255.0))
    h_a, _ = np.histogram(pix[:, 1], bins=8, range=(0.0, 255.0))
    h_b, _ = np.histogram(pix[:, 2], bins=8, range=(0.0, 255.0))
    h = np.concatenate([h_l, h_a, h_b]).astype(np.float32)
    s = float(h.sum())
    return h / s if s > 0 else h


def _quiet_endpoint_frame(seq: list[np.ndarray], max_k: int = 3, diff_thr: float = 3.0) -> np.ndarray:
    """Average up to max_k adjacent endpoint frames only while the scene is quiescent."""
    ref = seq[0].astype(np.float32)
    keep = [seq[0]]
    for fr in seq[1:max_k]:
        if float(np.abs(fr.astype(np.float32) - ref).mean()) < diff_thr:
            keep.append(fr)
        else:
            break
    if len(keep) == 1:
        return keep[0]
    return np.median(np.stack(keep, axis=0), axis=0).astype(np.uint8)


def _detect_vacated_and_arrived(
    motion: dict[str, Any],
    arm_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Identify true vacated (source) and arrived (destination) object regions.

    General physics-based spatio-temporal pipeline (zero video/object hardcoding):
      1. Adaptive quiet-endpoint estimation + per-frame global Lab illumination normalization
         (resilient to auto-exposure drift and late arm retraction).
      2. Vectorized per-pixel robust temporal step-fit (clamped L1 + inlier-rate step fit)
         at compact analysis resolution to eliminate mid-video arm-drift ghosts while
         surviving brief hand occlusion over translucent or small objects.
      3. 1-sided spatio-temporal transition-edge cutting (|grad(t_split)| >= 4) to sever
         touching events that occurred at distinct times (e.g., early object pickup adjacent
         to late arm parking, or nearby departure and landing spots).
      4. Strict physical transport-pair invariants: opposite/descending ring-contrast polarity
         (vacated loses foreground contrast, arrived gains it), causal temporal order
         (t_depart <= t_arrive), settled-endpoint preference, appearance conservation, and
         real connecting optical-flow / LK corridor motion.
    """
    arr = motion["_arrays"]
    frames: list[np.ndarray] = arr["frames"]
    T = len(frames)
    wh, ww = frames[0].shape[:2]
    robot_mask: np.ndarray | None = arr["robot_mask"]
    workspace_mask: np.ndarray | None = arr["workspace_mask"]
    depth_map: np.ndarray | None = arr["depth_map"]
    mags_work: np.ndarray = arr["mags_work"]
    active_tracks: list[dict[str, Any]] = arr["active_tracks"]

    # Compact analysis grid (~200x150) keeps vectorized per-pixel step-fit < 120 ms on CPU
    sw = min(ww, 200)
    sh = max(64, int(round(float(sw) * float(wh) / float(max(ww, 1)))))
    img_area_s = float(sw * sh)
    small_bgr = [
        cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) if (ww != sw or wh != sh) else f
        for f in frames
    ]
    start_s = _quiet_endpoint_frame(small_bgr, max_k=3, diff_thr=3.0)
    end_s = _quiet_endpoint_frame(small_bgr[::-1], max_k=3, diff_thr=3.0)

    ls_n = cv2.cvtColor(start_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    le_raw = cv2.cvtColor(end_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    sh_e = np.median((le_raw - ls_n).reshape(-1, 3), axis=0)
    le_n = le_raw - sh_e[None, None, :]

    labs_s = np.empty((T, sh, sw, 3), dtype=np.float32)
    for ti in range(T):
        lf = cv2.cvtColor(small_bgr[ti], cv2.COLOR_BGR2LAB).astype(np.float32)
        sh_c = np.median((lf - ls_n).reshape(-1, 3), axis=0)
        labs_s[ti] = lf - sh_c[None, None, :]

    # Work-resolution illumination-normalized Lab frames for downstream appearance tracking
    lab_frames: list[np.ndarray] = []
    ls_w0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2LAB).astype(np.float32)
    for ti in range(T):
        lf_w = cv2.cvtColor(frames[ti], cv2.COLOR_BGR2LAB).astype(np.float32)
        sh_w = np.median((lf_w - ls_w0).reshape(-1, 3), axis=0)
        lab_frames.append(lf_w - sh_w[None, None, :])

    # Gradient maps for translucent/low-chroma objects
    gs = cv2.cvtColor(start_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ge = cv2.cvtColor(end_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    es = cv2.GaussianBlur(
        np.hypot(cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)),
        (5, 5), 0,
    )
    ee = cv2.GaussianBlur(
        np.hypot(cv2.Sobel(ge, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ge, cv2.CV_32F, 0, 1, ksize=3)),
        (5, 5), 0,
    )

    # Vectorized per-pixel clamped L1 + inlier-rate step-fit over all split points 1..T-1
    d_se = np.linalg.norm(le_n - ls_n, axis=2)
    d_se_safe = np.maximum(d_se, 1.0)
    d_s = np.linalg.norm(labs_s - ls_n[None], axis=3)
    d_e = np.linalg.norm(labs_s - le_n[None], axis=3)

    cap_d = 1.15 * d_se_safe[None]
    ds_c = np.minimum(d_s, cap_d)
    de_c = np.minimum(d_e, cap_d)
    ps = np.cumsum(ds_c, axis=0)
    pe_tot = de_c.sum(axis=0, keepdims=True)
    pe_pref = np.cumsum(de_c, axis=0)
    err = (ps[:-1] + (pe_tot - pe_pref[:-1])) / float(T)
    best_k = np.argmin(err, axis=0)
    best_ts = (best_k + 1).astype(np.int32)
    min_err = np.take_along_axis(err, best_k[None], axis=0)[0]
    step_fit_l1 = np.clip(1.0 - min_err / d_se_safe, 0.0, 1.0)

    inl_s = (d_s < 0.50 * d_se_safe[None]).astype(np.float32)
    inl_e = (d_e < 0.50 * d_se_safe[None]).astype(np.float32)
    inl_tot = (
        np.cumsum(inl_s, axis=0)[:-1]
        + (inl_e.sum(axis=0, keepdims=True) - np.cumsum(inl_e, axis=0)[:-1])
    ) / float(T)
    best_ik = np.argmax(inl_tot, axis=0)
    inl_fit = np.take_along_axis(inl_tot, best_ik[None], axis=0)[0]
    robust_step = np.maximum(step_fit_l1, inl_fit)
    # Prefer inlier split timestamp where inlier fit dominates (handles brief hand occlusion cleanly)
    best_ts_eff = np.where(inl_fit > step_fit_l1 + 0.06, best_ik + 1, best_ts).astype(np.int32)
    neither_map = np.mean(np.minimum(d_s, d_e) > 0.60 * d_se_safe[None], axis=0)

    comb_diff = cv2.GaussianBlur(d_se, (3, 3), 0) + 0.18 * np.abs(ee - es)
    comb_diff[:1, :] = 0.0
    comb_diff[-1:, :] = 0.0
    comb_diff[:, :1] = 0.0
    comb_diff[:, -1:] = 0.0

    med_d = float(np.median(comb_diff))
    mad_d = float(np.median(np.abs(comb_diff - med_d)))
    thr = max(13.0, min(28.0, med_d + 5.0 * max(mad_d, 1.0)))

    # 1-sided spatio-temporal edge cut to sever touching events with distinct transition times
    ts_smooth = cv2.medianBlur(np.clip(best_ts_eff, 0, 255).astype(np.uint8), 3).astype(np.int32)
    t_edge = np.zeros((sh, sw), dtype=bool)
    t_edge[:, 1:] |= np.abs(ts_smooth[:, 1:] - ts_smooth[:, :-1]) >= 4
    t_edge[1:, :] |= np.abs(ts_smooth[1:, :] - ts_smooth[:-1, :]) >= 4

    valid_px = (comb_diff > thr) & (robust_step >= 0.42) & (neither_map <= 0.48) & (~t_edge)
    cmask = valid_px.astype(np.uint8) * 255

    # Downsampled auxiliary maps (robot_mask, workspace_mask, depth, flow)
    robot_s = (
        cv2.resize(robot_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        if robot_mask is not None
        else None
    )
    ws_s = (
        cv2.resize(workspace_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        if workspace_mask is not None
        else None
    )
    depth_s = (
        cv2.resize(depth_map.astype(np.float32), (sw, sh), interpolation=cv2.INTER_NEAREST)
        if depth_map is not None
        else None
    )
    # Normalize optical-flow magnitudes to 640px-width equivalent units (resolution-invariant!)
    flow_scale_640 = 640.0 / float(max(ww, 1))
    mags_s = np.stack(
        [cv2.resize(mags_work[t], (sw, sh), interpolation=cv2.INTER_AREA) * flow_scale_640 for t in range(max(1, T - 1))],
        axis=0,
    )

    nl, labels, stats, centroids = cv2.connectedComponentsWithStats(cmask, connectivity=8)

    # Precompute local-surround contrast polarity map for splitting interior blobs where a
    # short-distance relocation caused adjacent VAC and ARR silhouettes to touch.
    bg_s_blur = cv2.GaussianBlur(ls_n, (25, 25), 0)
    bg_e_blur = cv2.GaussianBlur(le_n, (25, 25), 0)
    cs_loc = np.linalg.norm(ls_n - bg_s_blur, axis=2) + 0.15 * es
    ce_loc = np.linalg.norm(le_n - bg_e_blur, axis=2) + 0.15 * ee
    pol_px_map = (cs_loc - ce_loc) / np.maximum(cs_loc + ce_loc, 1.0)
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_dil3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    sx_to_w = float(ww) / float(sw)
    sy_to_w = float(wh) / float(sh)

    # Build candidate component masks, splitting touching interior VAC+ARR blobs cleanly by polarity
    comp_masks: list[tuple[int, np.ndarray]] = []
    next_cid = nl + 1
    diag_s = math.hypot(sw, sh)
    for i in range(1, nl):
        area_px_raw = float(stats[i, cv2.CC_STAT_AREA])
        area_frac_raw = area_px_raw / img_area_s
        if area_frac_raw < 0.0009 or area_frac_raw > 0.16:
            continue
        x0, y0, bw0, bh0 = [
            int(stats[i, k])
            for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)
        ]
        raw_mask = labels == i
        tch0 = (x0 <= 1) or (y0 <= 1) or ((x0 + bw0) >= (sw - 2)) or ((y0 + bh0) >= (sh - 2))
        did_split = False
        if (not tch0) and area_frac_raw >= 0.025:
            pos_m = raw_mask & (pol_px_map > 0.12)
            neg_m = raw_mask & (pol_px_map < -0.12)
            # Keep largest connected component of each polarity sign
            def _largest_cc(bm_bool: np.ndarray) -> tuple[np.ndarray | None, float, tuple[float, float]]:
                if int(bm_bool.sum()) < 16:
                    return None, 0.0, (0.0, 0.0)
                n_sub, l_sub, s_sub, c_sub = cv2.connectedComponentsWithStats(bm_bool.astype(np.uint8), connectivity=8)
                if n_sub <= 1:
                    return None, 0.0, (0.0, 0.0)
                bi = 1 + int(np.argmax(s_sub[1:, cv2.CC_STAT_AREA]))
                af_sub = float(s_sub[bi, cv2.CC_STAT_AREA]) / img_area_s
                return (l_sub == bi), af_sub, (float(c_sub[bi, 0]), float(c_sub[bi, 1]))

            pm, p_af, p_c = _largest_cc(pos_m)
            nm, n_af, n_c = _largest_cc(neg_m)
            if pm is not None and nm is not None and p_af >= 0.0020 and n_af >= 0.0020:
                sep_s = math.hypot(n_c[0] - p_c[0], n_c[1] - p_c[1])
                nm_flow_t = mags_s[:, nm].mean(axis=1)
                ep_nm = min(2, len(nm_flow_t))
                nm_start_f = float(nm_flow_t[:ep_nm].mean()) if ep_nm > 0 else 0.0
                nm_end_f = float(nm_flow_t[-ep_nm:].mean()) if ep_nm > 0 else 0.0
                if sep_s >= 0.055 * diag_s and nm_start_f < 7.0 and nm_end_f < 8.5:
                    comp_masks.append((next_cid, pm))
                    next_cid += 1
                    comp_masks.append((next_cid, nm))
                    next_cid += 1
                    did_split = True
        if not did_split:
            comp_masks.append((int(i), raw_mask))

    candidates: list[dict[str, Any]] = []
    for cid, bmask in comp_masks:
        ys_m, xs_m = np.nonzero(bmask)
        area_px = float(ys_m.size)
        area_frac = area_px / img_area_s
        if area_frac < 0.0009 or area_frac > 0.16:
            continue
        x = int(xs_m.min())
        y = int(ys_m.min())
        bw = int(xs_m.max() - x + 1)
        bh = int(ys_m.max() - y + 1)

        if ws_s is not None and ws_s.any():
            if float(ws_s[bmask].mean()) < 0.25:
                continue

        robot_ov = float(robot_s[bmask].mean()) if robot_s is not None else 0.0

        touch_l = x <= 1
        touch_r = (x + bw) >= (sw - 2)
        touch_t = y <= 1
        touch_b = (y + bh) >= (sh - 2)
        touches_border = touch_l or touch_r or touch_t or touch_b
        span_frac = max(bw / float(sw), bh / float(sh))
        if touches_border and (area_frac > 0.036 or span_frac > 0.24):
            continue

        aspect = max(bw, bh) / float(max(min(bw, bh), 1))
        fill_ratio = area_px / float(max(bw * bh, 1))
        if aspect > 5.5 and fill_ratio < 0.42:
            continue

        d_se_mean = float(d_se[bmask].mean())
        if d_se_mean < 11.0:
            continue

        best_split = int(np.median(best_ts_eff[bmask]))
        step_fit = float(robust_step[bmask].mean())
        neither_ratio = float(neither_map[bmask].mean())

        # Local motion visitation & resolution-invariant quiescence metrics (640px-equiv units)
        pad = max(5, min(sh, sw) // 24)
        y0p, y1p = max(0, y - pad), min(sh, y + bh + pad)
        x0p, x1p = max(0, x - pad), min(sw, x + bw + pad)
        nbr_flow_t = mags_s[:, y0p:y1p, x0p:x1p].mean(axis=(1, 2))
        nbr_peak_flow = float(nbr_flow_t.max()) if nbr_flow_t.size else 0.0
        if nbr_peak_flow < 2.2:
            continue

        local_flow_t = mags_s[:, bmask].mean(axis=1)
        w_lo = max(0, best_split - 2)
        w_hi = min(len(local_flow_t), best_split + 2)
        split_flow = float(local_flow_t[w_lo:w_hi].max()) if w_hi > w_lo else float(local_flow_t.max())
        ep_k = min(2, len(local_flow_t))
        start_flow = float(local_flow_t[:ep_k].mean()) if ep_k > 0 else 0.0
        end_flow = float(local_flow_t[-ep_k:].mean()) if ep_k > 0 else 0.0
        med_flow = float(np.median(local_flow_t)) if local_flow_t.size else 0.0
        motion_duty = float(np.mean(local_flow_t > 4.0)) if local_flow_t.size else 0.0

        # Reject continuously-moving robot-arm link segments & endpoint-frame arm parking shifts:
        # True tabletop objects are quiescent at start or end, whereas active arm links move almost nonstop.
        if best_split >= (T - 1) and (touches_border or end_flow > 4.0 or start_flow > 4.0):
            continue
        if best_split <= 2 and (touches_border or start_flow > 4.0 or end_flow > 4.0):
            continue
        if start_flow > 10.5 and end_flow > 7.5:
            continue
        if med_flow > 12.0 and motion_duty > 0.78 and start_flow > 9.0 and end_flow > 7.5:
            continue

        # Ring-contrast + edge polarity: +1 = object left (vacated), -1 = object arrived
        b_u8 = bmask.astype(np.uint8)
        ring = (cv2.dilate(b_u8, k_ring) > 0) & (~(cv2.dilate(b_u8, k_dil3) > 0))
        if int(ring.sum()) >= 8:
            ring_s = np.median(ls_n[ring], axis=0)
            ring_e = np.median(le_n[ring], axis=0)
            obj_vs_ring_s = float(np.linalg.norm(ls_n[bmask] - ring_s[None, :], axis=1).mean())
            obj_vs_ring_e = float(np.linalg.norm(le_n[bmask] - ring_e[None, :], axis=1).mean())
            ring_pol = (obj_vs_ring_s - obj_vs_ring_e) / max(obj_vs_ring_s + obj_vs_ring_e, 1e-6)
        else:
            ring_pol = 0.0

        ed_s = float(es[bmask].mean())
        ed_e = float(ee[bmask].mean())
        edge_pol = (ed_s - ed_e) / max(ed_s + ed_e, 1e-6)
        polarity = 0.72 * ring_pol + 0.28 * edge_pol

        cx_s, cy_s = float(xs_m.mean()), float(ys_m.mean())
        u = cx_s / float(sw)
        v = cy_s / float(sh)
        # Reject extreme outer-margin slivers/reflections unless clearly a strong vacated tabletop object
        near_outer_rim = (u < 0.055) or (u > 0.945) or (v < 0.045) or (v > 0.955)
        if near_outer_rim and (touches_border or polarity < 0.55):
            continue

        # Soft penalty for high-activity robot-arm corridor fragments (640px-equiv units)
        arm_shift_penalty = 0.0
        if neither_ratio > 0.38:
            arm_shift_penalty += min(0.45, (neither_ratio - 0.38) * 1.4)
        if start_flow > 5.0:
            arm_shift_penalty += min(0.45, (start_flow - 5.0) / 16.0)
        if end_flow > 6.5:
            arm_shift_penalty += min(0.45, (end_flow - 6.5) / 18.0)
        if med_flow > 4.0:
            arm_shift_penalty += min(0.35, (med_flow - 4.0) / 14.0)
        if best_split >= (T - 2) or best_split <= 2:
            arm_shift_penalty += 0.16
        if touches_border:
            arm_shift_penalty += 0.08

        depth_val: float | None = None
        if depth_s is not None:
            dv = depth_s[bmask]
            dv = dv[np.isfinite(dv) & (dv > 0.02) & (dv < 20.0)]
            if dv.size >= 4:
                depth_val = float(np.median(dv))

        candidates.append(
            {
                "id": int(cid),
                "area_px_work": area_px * sx_to_w * sy_to_w,
                "area_frac": area_frac,
                "bbox_uv": [x / float(sw), y / float(sh), (x + bw) / float(sw), (y + bh) / float(sh)],
                "uv": [u, v],
                "px_work": [cx_s * sx_to_w, cy_s * sy_to_w],
                "d_se": d_se_mean,
                "t_split": best_split,
                "step_fit": step_fit,
                "neither_ratio": neither_ratio,
                "polarity": polarity,
                "ring_pol": ring_pol,
                "edge_pol": edge_pol,
                "split_flow": split_flow,
                "nbr_peak_flow": nbr_peak_flow,
                "start_flow": start_flow,
                "end_flow": end_flow,
                "med_flow": med_flow,
                "motion_duty": motion_duty,
                "robot_ov": robot_ov,
                "touches_border": touches_border,
                "arm_shift_penalty": arm_shift_penalty,
                "hist_start": _compute_lab_hist(ls_n, bmask),
                "hist_end": _compute_lab_hist(le_n, bmask),
                "mean_lab_start": ls_n[bmask].mean(axis=0),
                "mean_lab_end": le_n[bmask].mean(axis=0),
                "depth_m": depth_val,
            }
        )

    # Joint physical transport-pair scoring over ordered (vacated=ca, arrived=cb) pairs
    best_pair: tuple[float, dict[str, Any], dict[str, Any], dict[str, float]] | None = None
    diag_w = math.hypot(ww, wh)
    min_sep_w = 0.055 * diag_w

    del arm_info  # Arm side does not restrict cross-body object transport locations
    video_max_nbr_flow = max((c["nbr_peak_flow"] for c in candidates), default=10.0)

    for ca in candidates:
        # Strict physical vacated preconditions: object was initially present and not a non-stop moving arm link
        if ca["robot_ov"] > 0.65:
            continue
        if ca["polarity"] < 0.04:
            continue
        # A genuine object departure cannot happen only in the final 2-3 frames when T >= 10
        if T >= 10 and ca["t_split"] >= (T - 3):
            continue
        elif ca["t_split"] >= (T - 1):
            continue
        if ca["start_flow"] > 11.5:
            continue
        for cb in candidates:
            if ca["id"] == cb["id"]:
                continue
            # Strict physical arrived preconditions: landing zone was quiet at start AND settled at end
            if cb["polarity"] > 0.22:
                continue
            if cb["start_flow"] > 7.0 or cb["end_flow"] > 8.5 or cb["med_flow"] > 5.5:
                continue
            pol_diff = ca["polarity"] - cb["polarity"]
            if pol_diff < 0.25:
                continue
            if ca["touches_border"] and cb["touches_border"]:
                continue

            vec_w = np.array(cb["px_work"], dtype=np.float64) - np.array(ca["px_work"], dtype=np.float64)
            dist_w = float(np.linalg.norm(vec_w))
            if dist_w < min_sep_w:
                continue

            # 1. Causal temporal ordering: departure must not occur well after arrival
            dt_split = cb["t_split"] - ca["t_split"]
            if dt_split < -1:
                continue
            if dt_split >= 0:
                causal_score = 1.0
            else:
                causal_score = 0.45

            # 2. Temporal step sharpness & physical start/end quiescence
            vac_quiet = 0.65 * max(0.0, 1.0 - ca["start_flow"] / 12.0) + 0.35 * max(0.0, 1.0 - ca["med_flow"] / 12.0)
            arr_quiet = (
                0.40 * max(0.0, 1.0 - cb["start_flow"] / 8.0)
                + 0.40 * max(0.0, 1.0 - cb["end_flow"] / 8.5)
                + 0.20 * max(0.0, 1.0 - cb["med_flow"] / 6.0)
            )
            settled_bonus = 0.5 * (vac_quiet + arr_quiet)
            step_score = (
                0.48 * (ca["step_fit"] + cb["step_fit"])
                - 0.50 * (ca["arm_shift_penalty"] + cb["arm_shift_penalty"])
                + 0.24 * settled_bonus
            )

            # 3. Ring-contrast polarity strength
            pol_score = float(np.clip(pol_diff / 1.15, 0.0, 1.0))

            # 4. Object appearance conservation: I_start[vac] vs I_end[arr]
            hist_bc = float(np.sum(np.sqrt(np.maximum(ca["hist_start"] * cb["hist_end"], 0.0))))
            lab_mean_d = float(np.linalg.norm(ca["mean_lab_start"] - cb["mean_lab_end"]))
            app_sim = 0.60 * hist_bc + 0.40 * math.exp(-lab_mean_d / 55.0)

            # 5. Area scale plausibility (allows foreshortening & partial plate overlap)
            a_ratio = min(ca["area_frac"], cb["area_frac"]) / max(ca["area_frac"], cb["area_frac"], 1e-6)
            area_sim = float(np.clip(a_ratio ** 0.35, 0.15, 1.0))

            # 6. Real connecting motion support (LK tracks + dense flow corridor visitation)
            u_dir = vec_w / max(dist_w, 1e-6)
            t_lo = max(0, min(ca["t_split"], cb["t_split"]) - 2)
            t_hi = min(T - 1, max(ca["t_split"], cb["t_split"]) + 2)
            lk_support = 0
            flow_align = 0.0
            for tr in active_tracks:
                if tr["t_end"] < t_lo or tr["t_start"] > t_hi:
                    continue
                d_tr = tr["pts_w"][-1] - tr["pts_w"][0]
                dn = float(np.linalg.norm(d_tr))
                if dn < 5.0:
                    continue
                cos_a = float(np.dot(d_tr / dn, u_dir))
                if cos_a > 0.25:
                    mid_p = 0.5 * (tr["pts_w"][0] + tr["pts_w"][-1])
                    rel = mid_p - np.array(ca["px_work"])
                    proj = float(np.clip(np.dot(rel, u_dir), 0.0, dist_w))
                    perp = float(np.linalg.norm(rel - proj * u_dir))
                    if perp < max(0.32 * diag_w, 0.85 * dist_w):
                        lk_support += 1
                        flow_align += cos_a
            lk_score = float(min(1.0, flow_align / 6.0)) if lk_support > 0 else 0.0

            # Corridor dense-flow visitation between vac and arr during transport window
            t_f0 = max(0, min(t_lo, mags_s.shape[0] - 1))
            t_f1 = min(mags_s.shape[0], max(t_f0 + 1, t_hi + 1))
            mid_u = 0.5 * (ca["uv"][0] + cb["uv"][0])
            mid_v = 0.5 * (ca["uv"][1] + cb["uv"][1])
            mx = int(np.clip(mid_u * sw, 0, sw - 1))
            my = int(np.clip(mid_v * sh, 0, sh - 1))
            rad_s = max(8, int(0.14 * min(sw, sh)))
            cor_flow = float(
                mags_s[t_f0:t_f1, max(0, my - rad_s) : min(sh, my + rad_s + 1), max(0, mx - rad_s) : min(sw, mx + rad_s + 1)].max()
            )
            cor_score = float(np.clip((cor_flow - 1.5) / 14.0, 0.0, 1.0))
            motion_link = max(lk_score, 0.75 * cor_score)

            # 7. Interior salience & relative interaction strength (prevents weak idle-limb twitches
            #    from beating strong active manipulation regions)
            salience = float(np.clip(min(ca["d_se"], cb["d_se"]) / 38.0, 0.30, 1.0))
            rel_flow_ref = max(10.0, 0.55 * video_max_nbr_flow)
            interact = float(np.clip(min(ca["nbr_peak_flow"], cb["nbr_peak_flow"]) / rel_flow_ref, 0.20, 1.0))

            joint = (
                0.20 * causal_score
                + 0.24 * float(np.clip(step_score, 0.0, 1.0))
                + 0.20 * pol_score
                + 0.14 * app_sim
                + 0.08 * area_sim
                + 0.14 * motion_link
            ) * (0.62 + 0.18 * salience + 0.20 * interact)

            # Cross-body transport is explicitly allowed: never hard-penalize pairs based on
            # image-side position alone; relative motion interaction (`interact`) and temporal
            # causality naturally separate active cross-body transport from weak idle-limb twitches.

            # Bonus when BOTH vac and arr are interior tabletop blobs
            if (not ca["touches_border"]) and (not cb["touches_border"]):
                joint *= 1.06

            if best_pair is None or joint > best_pair[0]:
                best_pair = (
                    float(joint),
                    ca,
                    cb,
                    {
                        "causal": round(causal_score, 3),
                        "step": round(float(np.clip(step_score, 0.0, 1.0)), 3),
                        "polarity": round(pol_score, 3),
                        "appearance": round(app_sim, 3),
                        "area": round(area_sim, 3),
                        "motion_link": round(motion_link, 3),
                    },
                )

    if best_pair is not None and best_pair[0] >= 0.44:
        score, ca, cb, breakdown = best_pair
        vac_conf = float(np.clip(0.50 * score + 0.28 * ca["step_fit"] + 0.22 * max(0.0, min(1.0, 0.5 + 0.5 * ca["polarity"])), 0.0, 0.99))
        arr_conf = float(np.clip(0.50 * score + 0.28 * cb["step_fit"] + 0.22 * max(0.0, min(1.0, 0.5 - 0.5 * cb["polarity"])), 0.0, 0.99))
        return {
            "vacated": ca,
            "arrived": cb,
            "vacated_confidence": round(vac_conf, 4),
            "arrived_confidence": round(arr_conf, 4),
            "pair_confidence": round(float(np.clip(score, 0.0, 0.99)), 4),
            "pair_breakdown": breakdown,
            "candidates_count": len(candidates),
            "lab_frames": lab_frames,
        }

    # Single vacated-only candidate (e.g., object picked up and held in mid-air)
    vac_only = sorted(
        [
            c
            for c in candidates
            if c["robot_ov"] <= 0.65
            and c["step_fit"] >= 0.50
            and c["polarity"] >= 0.20
            and c["arm_shift_penalty"] < 0.25
            and (not c["touches_border"])
            and c["t_split"] < (T - 2)
        ],
        key=lambda c: (c["polarity"] + 0.6 * c["step_fit"] + 0.2 * min(1.0, c["d_se"] / 50.0)),
        reverse=True,
    )
    if vac_only:
        c0 = vac_only[0]
        vc = float(np.clip(0.45 * c0["step_fit"] + 0.35 * (0.5 + 0.5 * c0["polarity"]) + 0.10, 0.0, 0.85))
        return {
            "vacated": c0,
            "arrived": None,
            "vacated_confidence": round(vc, 4),
            "arrived_confidence": 0.0,
            "pair_confidence": 0.0,
            "pair_breakdown": {},
            "candidates_count": len(candidates),
            "lab_frames": lab_frames,
        }

    return {
        "vacated": None,
        "arrived": None,
        "vacated_confidence": 0.0,
        "arrived_confidence": 0.0,
        "pair_confidence": 0.0,
        "pair_breakdown": {},
        "candidates_count": len(candidates),
        "lab_frames": lab_frames,
    }


def _track_transport_path(
    motion: dict[str, Any],
    vac: dict[str, Any],
    arr_blob: dict[str, Any],
    lab_frames: list[np.ndarray],
) -> tuple[np.ndarray, tuple[int, int]]:
    """Trace a motion-coherent, dwell-aware object transport path from `vac` to `arr`.

    Key guarantees:
      1. Dwell / pause fidelity: on quiescent frames with no active flow or fast LK
         support in the transport corridor, the Viterbi tracker holds the previous
         state (zero-velocity dwell) rather than inventing chord advancement.
      2. Physical transition consistency: transitions penalize both step distance and
         disagreement with dense optical-flow advection `prev + v_flow(prev)` while
         rewarding direct frame-to-frame LK track links.
      3. Occlusion-tolerant object appearance matching: uses the 25th-percentile Lab
         distance inside a local 9x9 patch against the vacated/arrived object colors,
         preserving match quality under partial gripper occlusion while resisting
         bare unrelated forearms.
    """
    arr = motion["_arrays"]
    mags_work: np.ndarray = arr["mags_work"]
    flows_small: np.ndarray = arr["flows_small"]  # (T-1, fh, fw, 2) in work-px units
    active_tracks: list[dict[str, Any]] = arr["active_tracks"]
    T = len(arr["frames"])
    wh, ww = arr["frames"][0].shape[:2]
    diag_w = math.hypot(ww, wh)
    fh_s, fw_s = flows_small.shape[1], flows_small.shape[2]

    p_start = np.array(vac["px_work"], dtype=np.float64)
    p_end = np.array(arr_blob["px_work"], dtype=np.float64)
    chord_vec = p_end - p_start
    chord_len = float(np.linalg.norm(chord_vec))
    chord_u = chord_vec / max(chord_len, 1e-6)

    raw_span = int(arr_blob["t_split"]) - int(vac["t_split"])
    if raw_span <= 2:
        t_dep = max(0, min(int(vac["t_split"]) - 2, T - 3))
        t_arr = max(t_dep + 2, min(T - 1, int(arr_blob["t_split"]) + 1))
    else:
        t_dep = max(0, min(int(vac["t_split"]) - 1, T - 3))
        t_arr = max(t_dep + 2, min(T - 1, int(arr_blob["t_split"]) + 1))
    span = t_arr - t_dep
    if span < 2:
        return np.vstack([p_start, p_end]), (t_dep, t_arr)

    # Asymmetric upward-tolerant transport envelope around the vacated->arrived corridor
    margin_x = max(0.18 * ww, 0.35 * chord_len)
    ex0 = max(0, int(min(p_start[0], p_end[0]) - margin_x))
    ex1 = min(ww, int(max(p_start[0], p_end[0]) + margin_x))
    ey0 = max(0, int(min(p_start[1], p_end[1]) - 0.56 * wh))
    ey1 = min(wh, int(max(p_start[1], p_end[1]) + 0.16 * wh))
    max_corridor_perp = max(0.48 * diag_w, 1.35 * chord_len)

    def _within_corridor(pt: np.ndarray) -> bool:
        if not (ex0 <= pt[0] <= ex1 and ey0 <= pt[1] <= ey1):
            return False
        rel = pt - p_start
        proj = float(np.clip(np.dot(rel, chord_u), 0.0, chord_len))
        perp = float(np.linalg.norm(rel - proj * chord_u))
        return perp <= max_corridor_perp

    # Pre-index fast active LK points AND consecutive frame-to-frame LK links
    pts_per_t: list[list[np.ndarray]] = [[] for _ in range(T)]
    spd_per_t: list[list[float]] = [[] for _ in range(T)]
    lk_links_by_t: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(max(1, T - 1))]

    for tr in active_tracks:
        t_ids = tr["t_indices"]
        pts_w_tr = tr["pts_w"]
        n_tr = len(pts_w_tr)
        for k in range(n_tr):
            t_f = int(t_ids[k])
            if not (0 <= t_f < T):
                continue
            p = pts_w_tr[k]
            if not _within_corridor(p):
                continue
            if k + 1 < n_tr:
                t_nxt = int(t_ids[k + 1])
                dt_k = max(1, t_nxt - t_f)
                p_nxt = pts_w_tr[k + 1]
                sp = float(np.linalg.norm(p_nxt - p)) / float(dt_k)
                if dt_k == 1 and 0 <= t_f < (T - 1) and _within_corridor(p_nxt):
                    lk_links_by_t[t_f].append((p.astype(np.float64), p_nxt.astype(np.float64)))
            elif k > 0:
                dt_k = max(1, t_f - int(t_ids[k - 1]))
                sp = float(np.linalg.norm(p - pts_w_tr[k - 1])) / float(dt_k)
            else:
                sp = 0.0
            if sp >= 1.2:
                pts_per_t[t_f].append(p)
                spd_per_t[t_f].append(sp)

    lk_by_t: list[tuple[np.ndarray, np.ndarray]] = [
        (np.asarray(pts_per_t[t], dtype=np.float64), np.asarray(spd_per_t[t], dtype=np.float64))
        if pts_per_t[t]
        else (np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64))
        for t in range(T)
    ]

    obj_lab_s = np.asarray(vac["mean_lab_start"], dtype=np.float32)
    obj_lab_e = np.asarray(arr_blob["mean_lab_end"], dtype=np.float32)

    def _patch_object_col_cost(lf: np.ndarray, px: int, py: int) -> float:
        patch = lf[max(0, py - 4) : min(wh, py + 5), max(0, px - 4) : min(ww, px + 5)]
        if patch.size == 0:
            return 0.5
        flat = patch.reshape(-1, 3)
        d0 = np.linalg.norm(flat - obj_lab_s[None, :], axis=1)
        d1 = np.linalg.norm(flat - obj_lab_e[None, :], axis=1)
        # 25th-percentile match tolerates partial gripper occlusion while rejecting bare unrelated limbs
        best_d = min(float(np.percentile(d0, 25)), float(np.percentile(d1, 25)))
        return min(1.0, best_d / 75.0)

    def _sample_flow_vec(t_flow: int, pts_xy: np.ndarray) -> np.ndarray:
        tf = int(np.clip(t_flow, 0, flows_small.shape[0] - 1))
        xs_f = np.clip(np.rint(pts_xy[:, 0] * (float(fw_s) / float(max(ww, 1)))).astype(int), 0, fw_s - 1)
        ys_f = np.clip(np.rint(pts_xy[:, 1] * (float(fh_s) / float(max(wh, 1)))).astype(int), 0, fh_s - 1)
        return flows_small[tf, ys_f, xs_f, :].astype(np.float64)

    n_steps = span + 1
    cand_pts: list[np.ndarray] = []
    cand_data_cost: list[np.ndarray] = []
    step_is_quiescent: list[bool] = []

    for step_idx in range(n_steps):
        t = t_dep + step_idx
        alpha = float(step_idx) / float(span)
        lin_pt = (1.0 - alpha) * p_start + alpha * p_end
        if step_idx == 0:
            cand_pts.append(p_start[None, :])
            cand_data_cost.append(np.array([0.0], dtype=np.float64))
            step_is_quiescent.append(False)
            continue
        if step_idx == n_steps - 1:
            cand_pts.append(p_end[None, :])
            cand_data_cost.append(np.array([0.0], dtype=np.float64))
            step_is_quiescent.append(False)
            continue

        # Incoming transition t-1 -> t flow determines whether the object actually moved INTO frame t.
        # Using incoming flow prevents outgoing motion on t -> t+1 from causing premature drift during a pause!
        t_in = int(np.clip(t - 1, 0, mags_work.shape[0] - 1))
        in_fmap_s = cv2.GaussianBlur(mags_work[t_in], (11, 11), 0)
        in_env_max = float(in_fmap_s[ey0:ey1, ex0:ex1].max()) if in_fmap_s[ey0:ey1, ex0:ex1].size else 0.0
        has_in_lk = bool(0 <= t_in < len(lk_links_by_t) and any(
            float(np.linalg.norm(b - a)) >= 1.2 for a, b in lk_links_by_t[t_in]
        ))

        # Quiescent / pause transition (t-1 -> t): zero incoming flow AND zero moving LK links!
        # Carry forward previous-step candidate positions as strict identity-only dwell states.
        if in_env_max < 2.2 and (not has_in_lk):
            hold_pts = cand_pts[-1].copy()
            cand_pts.append(hold_pts)
            cand_data_cost.append(np.zeros((hold_pts.shape[0],), dtype=np.float64))
            step_is_quiescent.append(True)
            continue

        if t == 0:
            fmap = mags_work[0]
        elif t >= T - 1:
            fmap = mags_work[T - 2]
        else:
            fmap = np.maximum(mags_work[t - 1], mags_work[t])
        fmap_s = cv2.GaussianBlur(fmap, (11, 11), 0)

        env_fmap = fmap_s[ey0:ey1, ex0:ex1]
        env_max = float(env_fmap.max()) if env_fmap.size else 0.0
        lkp, lksp = lk_by_t[t]
        has_active_flow = env_max >= 2.2
        has_active_lk = lkp.shape[0] > 0

        step_is_quiescent.append(False)
        # Quiescent/pause frames are already handled by strict identity dwell above;
        # on active moving frames, only real motion/LK evidence (plus high-penalty chord fallback) competes.
        cands: list[np.ndarray] = [lin_pt]
        cand_kind: list[str] = ["chord"]

        if has_active_flow:
            f_thr = max(1.8, float(np.percentile(env_fmap, 92)))
            hot = env_fmap >= f_thr
            if int(hot.sum()) >= 6:
                hy, hx = np.nonzero(hot)
                hw_vals = env_fmap[hy, hx]
                cx = float((hx * hw_vals).sum() / hw_vals.sum()) + float(ex0)
                cy = float((hy * hw_vals).sum() / hw_vals.sum()) + float(ey0)
                pt_c = np.array([cx, cy], dtype=np.float64)
                if _within_corridor(pt_c):
                    cands.append(pt_c)
                    cand_kind.append("flow")

                nl_h, _, st_h, cent_h = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
                for ci in range(1, nl_h):
                    if st_h[ci, cv2.CC_STAT_AREA] < 8:
                        continue
                    pt_b = np.array([float(cent_h[ci, 0]) + ex0, float(cent_h[ci, 1]) + ey0], dtype=np.float64)
                    if _within_corridor(pt_b):
                        cands.append(pt_b)
                        cand_kind.append("flow")

            py_e, px_e = np.unravel_index(int(np.argmax(env_fmap)), env_fmap.shape)
            pt_pk = np.array([float(px_e + ex0), float(py_e + ey0)], dtype=np.float64)
            if _within_corridor(pt_pk):
                cands.append(pt_pk)
                cand_kind.append("flow")

        if has_active_lk:
            sp_cut = float(np.percentile(lksp, 50)) if lksp.size >= 4 else 0.0
            fast_m = lksp >= sp_cut
            fast_pts = lkp[fast_m]
            fast_w = lksp[fast_m]
            if fast_pts.shape[0] > 0:
                lk_cent = (fast_pts * fast_w[:, None]).sum(axis=0) / max(float(fast_w.sum()), 1e-6)
                if _within_corridor(lk_cent):
                    cands.append(lk_cent)
                    cand_kind.append("lk")
                top_ord = np.argsort(-fast_w)[:16]
                for p in fast_pts[top_ord]:
                    cands.append(p)
                    cand_kind.append("lk")

        pts_arr = np.asarray(cands, dtype=np.float64)
        xi = np.clip(np.rint(pts_arr[:, 0]).astype(int), 0, ww - 1)
        yi = np.clip(np.rint(pts_arr[:, 1]).astype(int), 0, wh - 1)
        f_vals = fmap_s[yi, xi]
        f_norm = np.clip(f_vals / max(env_max, 1.0), 0.0, 1.0) if has_active_flow else np.zeros_like(f_vals)

        lf = lab_frames[t]
        col_costs = np.array([_patch_object_col_cost(lf, int(px), int(py)) for px, py in zip(xi, yi)], dtype=np.float64)

        horiz_span = max(abs(p_end[0] - p_start[0]), 0.35 * ww)
        x_prog_pen = np.abs(pts_arr[:, 0] - lin_pt[0]) / max(horiz_span, 1.0)

        # Balanced data cost: motion evidence + occlusion-tolerant object appearance + mild progress prior
        data_cost = (1.0 - f_norm) * 1.15 + 0.35 * col_costs + 0.12 * (x_prog_pen ** 2)
        for ci, kind in enumerate(cand_kind):
            if kind == "chord" and f_norm[ci] < 0.25:
                data_cost[ci] += 0.50

        cand_pts.append(pts_arr)
        cand_data_cost.append(data_cost)

    # Viterbi forward pass with dense optical-flow advection consistency + LK link continuity
    dp: list[np.ndarray] = [cand_data_cost[0].copy()]
    back: list[np.ndarray] = [np.zeros((1,), dtype=np.int32)]
    step_scale = max(0.16 * diag_w, 0.45 * chord_len)
    lk_match_r = max(10.0, 0.045 * diag_w)

    for k in range(1, n_steps):
        prev_pts = cand_pts[k - 1]
        cur_pts = cand_pts[k]
        t_prev = t_dep + k - 1
        dmat = np.linalg.norm(prev_pts[:, None, :] - cur_pts[None, :, :], axis=2)

        if step_is_quiescent[k]:
            # Strict identity-only transition during detected quiescence: position is mathematically
            # forbidden from changing (0.0 px displacement) while no motion evidence exists.
            n_cur = cur_pts.shape[0]
            best_prev = np.arange(n_cur, dtype=np.int32)
            best_val = dp[k - 1] + cand_data_cost[k]
            dp.append(best_val)
            back.append(best_prev)
            continue
        else:
            # Dense optical-flow advection consistency: predicted next position = prev_pt + flow(t_prev, prev_pt)
            v_adv = _sample_flow_vec(t_prev, prev_pts)
            pred_next = prev_pts + v_adv
            adv_err = np.linalg.norm(pred_next[:, None, :] - cur_pts[None, :, :], axis=2)
            trans = 0.20 * (dmat / max(step_scale, 1.0)) ** 2 + 0.28 * (adv_err / max(step_scale, 1.0)) ** 2

            # Direct LK track continuity reward when an active track explicitly connects prev -> cur
            if 0 <= t_prev < len(lk_links_by_t) and lk_links_by_t[t_prev]:
                lk_a = np.asarray([lnk[0] for lnk in lk_links_by_t[t_prev]], dtype=np.float64)
                lk_b = np.asarray([lnk[1] for lnk in lk_links_by_t[t_prev]], dtype=np.float64)
                da = np.linalg.norm(prev_pts[:, None, :] - lk_a[None, :, :], axis=2) <= lk_match_r
                db = np.linalg.norm(cur_pts[:, None, :] - lk_b[None, :, :], axis=2) <= lk_match_r
                linked = (da.astype(np.int32) @ db.astype(np.int32).T) > 0
                trans = np.where(linked, np.maximum(0.0, trans - 0.30), trans)

        tot = dp[k - 1][:, None] + trans
        best_prev = np.argmin(tot, axis=0).astype(np.int32)
        best_val = tot[best_prev, np.arange(cur_pts.shape[0])] + cand_data_cost[k]
        dp.append(best_val)
        back.append(best_prev)

    idx = int(np.argmin(dp[-1]))
    path_w = np.zeros((n_steps, 2), dtype=np.float64)
    for k in range(n_steps - 1, -1, -1):
        path_w[k] = cand_pts[k][idx]
        idx = int(back[k][idx])

    # Gentle smoothing only when there are no pause/dwell intervals (preserve crisp dwell plateaus!)
    if n_steps >= 6 and not any(step_is_quiescent):
        sm_x = gaussian_filter1d(path_w[:, 0], sigma=0.60, mode="nearest")
        sm_y = gaussian_filter1d(path_w[:, 1], sigma=0.60, mode="nearest")
        path_w[1:-1, 0] = sm_x[1:-1]
        path_w[1:-1, 1] = sm_y[1:-1]
    return path_w, (t_dep, t_arr)


def _track_dominant_motion_path(motion: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    """Fallback trajectory when no separated vacated->arrived object pair exists.

    Tracks the dense-flow-weighted centroid across the active temporal window
    (fused with active LK points when available).
    """
    arr = motion["_arrays"]
    active_flow = arr["active_flow_small"]  # (T-1, fh, fw)
    frame_e = arr["frame_motion_energy"]
    T = len(arr["frames"])
    wh, ww = arr["frames"][0].shape[:2]
    Tm1, fh, fw = active_flow.shape
    sx = float(ww) / float(fw)
    sy = float(wh) / float(fh)

    peak_e = float(frame_e.max()) if Tm1 > 0 else 0.0
    if peak_e <= 1e-6:
        c = np.array([[ww * 0.5, wh * 0.5], [ww * 0.5, wh * 0.5]], dtype=np.float64)
        return c, (0, max(1, T - 1))

    active_t = np.flatnonzero(frame_e >= max(0.015, 0.15 * peak_e))
    if active_t.size == 0:
        t0, t1 = 0, max(0, Tm1 - 1)
    else:
        t0, t1 = int(active_t[0]), int(active_t[-1])

    yy, xx = np.mgrid[0:fh, 0:fw]
    pts = []
    for t in range(t0, t1 + 1):
        wmap = active_flow[t]
        wsum = float(wmap.sum())
        if wsum > 1e-6:
            cx = float((wmap * xx).sum() / wsum) * sx
            cy = float((wmap * yy).sum() / wsum) * sy
            pts.append([cx, cy])
        elif pts:
            pts.append(pts[-1])
        else:
            pts.append([ww * 0.5, wh * 0.5])

    if len(pts) == 1:
        # For a 2-frame clip (Tm1 == 1), prefer median start->end of active LK tracks when available
        # (accurate even for large single-step jumps), falling back to flow-weighted mean displacement.
        active_trks = arr.get("active_tracks") or []
        if active_trks:
            p0_med = np.median(np.stack([tr["pts_w"][0] for tr in active_trks], axis=0), axis=0)
            p1_med = np.median(np.stack([tr["pts_w"][-1] for tr in active_trks], axis=0), axis=0)
            pts = [[float(p0_med[0]), float(p0_med[1])], [float(p1_med[0]), float(p1_med[1])]]
        else:
            wmap0 = active_flow[t0]
            wsum0 = float(wmap0.sum())
            if wsum0 > 1e-6:
                f0 = arr["flows_small"][t0]
                mvx = float((wmap0 * f0[:, :, 0]).sum() / wsum0)
                mvy = float((wmap0 * f0[:, :, 1]).sum() / wsum0)
                p1 = [
                    float(np.clip(pts[0][0] + mvx, 0.0, float(ww - 1))),
                    float(np.clip(pts[0][1] + mvy, 0.0, float(wh - 1))),
                ]
                pts.append(p1)
            else:
                pts.append(pts[0])
    path_w = np.asarray(pts, dtype=np.float64)
    if path_w.shape[0] >= 5:
        path_w[:, 0] = gaussian_filter1d(path_w[:, 0], sigma=0.8, mode="nearest")
        path_w[:, 1] = gaussian_filter1d(path_w[:, 1], sigma=0.8, mode="nearest")
    return path_w, (t0, min(T - 1, t1 + 1))


def _resample_path_6pt(path_w: np.ndarray) -> np.ndarray:
    """Uniformly resample a 2D polyline in normalized time t = 0%, 20%, 40%, 60%, 80%, 100%."""
    pts = np.asarray(path_w, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((6, 2), dtype=np.float64)
    if pts.shape[0] == 1:
        return np.repeat(pts, 6, axis=0)
    t_orig = np.linspace(0.0, 1.0, pts.shape[0])
    t_new = np.linspace(0.0, 1.0, 6)
    ux = np.interp(t_new, t_orig, pts[:, 0])
    uy = np.interp(t_new, t_orig, pts[:, 1])
    return np.stack([ux, uy], axis=1)


def _compute_path_geometry(path_orig_px: np.ndarray) -> dict[str, float]:
    """Compute exact net displacement, path length, upward arc height ratio, and perp deviation.

    Uses orthogonal projection onto the geometric chord `p_0 -> p_end` (NOT time
    parameterization) so straight-line planar pushes with arbitrary acceleration
    profiles yield exact zero `arc_height_ratio` and `perp_arc_ratio`.
    """
    pts = np.asarray(path_orig_px, dtype=np.float64)
    if pts.shape[0] < 2:
        return {
            "net_disp_px": 0.0,
            "path_len_px": 0.0,
            "upward_lift_px": 0.0,
            "perp_dev_px": 0.0,
            "arc_height_ratio": 0.0,
            "perp_arc_ratio": 0.0,
            "path_tortuosity": 1.0,
        }
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    path_len = float(segs.sum())
    chord = pts[-1] - pts[0]
    net_disp = float(np.linalg.norm(chord))

    if net_disp < 1e-6:
        # Pure closed loop / in-place motion: report upward excursion above start if any
        up_exc = float(max(0.0, float(pts[0, 1] - pts[:, 1].min())))
        rad_exc = float(np.linalg.norm(pts - pts[0:1], axis=1).max())
        return {
            "net_disp_px": round(net_disp, 3),
            "path_len_px": round(path_len, 3),
            "upward_lift_px": round(up_exc, 3),
            "perp_dev_px": round(rad_exc, 3),
            "arc_height_ratio": 0.0,
            "perp_arc_ratio": 0.0,
            "path_tortuosity": round(path_len / 1.0, 4) if path_len > 0 else 1.0,
        }

    rel = pts - pts[0:1]
    s = np.clip((rel @ chord) / (net_disp * net_disp), 0.0, 1.0)
    proj = pts[0:1] + s[:, None] * chord[None, :]
    # In image coords, +y is downward -> upward lift above chord = proj_y - pt_y
    upward_lifts = proj[:, 1] - pts[:, 1]
    upward_lift_px = float(max(0.0, float(upward_lifts.max())))
    perp_devs = np.linalg.norm(pts - proj, axis=1)
    perp_dev_px = float(perp_devs.max())

    return {
        "net_disp_px": round(net_disp, 3),
        "path_len_px": round(path_len, 3),
        "upward_lift_px": round(upward_lift_px, 3),
        "perp_dev_px": round(perp_dev_px, 3),
        "arc_height_ratio": round(upward_lift_px / net_disp, 4),
        "perp_arc_ratio": round(perp_dev_px / net_disp, 4),
        "path_tortuosity": round(path_len / net_disp, 4),
    }


def extract_action_trajectory_summary(
    video_mp4: str | Path,
    *,
    n_frames: int = 28,
    grid_step_px: int = 16,
    fb_err_thresh_px: float = 2.0,
    backend: str = "lk_cpu",
    allow_backend_fallback: bool = True,
    max_work_width: int = 320,
    frame0_depth: np.ndarray | None = None,
    frame0_robot_mask: np.ndarray | None = None,
    frame0_foreground_mask: np.ndarray | None = None,
    stabilize_camera: bool = False,
    return_internal: bool = False,
) -> dict[str, Any]:
    """End-to-end dense trajectory, active-arm, vacated/arrived & action-primitive extraction."""
    t_total0 = time.perf_counter()
    motion = track_dense_video_motion(
        video_mp4,
        n_frames=n_frames,
        grid_step_px=grid_step_px,
        fb_err_thresh_px=fb_err_thresh_px,
        backend=backend,
        allow_backend_fallback=allow_backend_fallback,
        max_work_width=max_work_width,
        frame0_depth=frame0_depth,
        frame0_robot_mask=frame0_robot_mask,
        frame0_foreground_mask=frame0_foreground_mask,
        stabilize_camera=stabilize_camera,
    )
    meta = motion["video_meta"]
    arr = motion["_arrays"]
    wh, ww = meta["work_height"], meta["work_width"]
    orig_w, orig_h = meta["width"], meta["height"]
    scale_x, scale_y = meta["scale_x_to_orig"], meta["scale_y_to_orig"]
    orig_diag = math.hypot(orig_w, orig_h)
    T = meta["sampled_frames"]

    arm_info = detect_active_arm_side(motion)
    va_info = _detect_vacated_and_arrived(motion, arm_info=arm_info)

    frame_e = arr["frame_motion_energy"]
    peak_frame_e = float(frame_e.max()) if frame_e.size else 0.0
    total_e = float(arr["active_flow_small"].sum())
    n_active_tracks = int(motion["tracking"]["tracks_active"])
    active_tracks = arr["active_tracks"]
    max_track_disp_px = float(max((tr["net_disp_px"] for tr in active_tracks), default=0.0))
    max_track_path_px = float(max((tr["path_len_px"] for tr in active_tracks), default=0.0))

    # Motion detection gate (strictly separates static/noisy videos from real motion)
    motion_detected = bool(
        (peak_frame_e >= 0.025 and total_e >= 45.0)
        or (n_active_tracks >= 6 and max_track_disp_px >= 0.025 * orig_diag and peak_frame_e >= 0.005)
    )

    vac = va_info["vacated"]
    arr_blob = va_info["arrived"]
    pair_conf = float(va_info["pair_confidence"])
    object_transport_detected = bool(motion_detected and vac is not None and arr_blob is not None and pair_conf >= 0.44)

    if not motion_detected:
        path_w = np.array([[ww * 0.5, wh * 0.5], [ww * 0.5, wh * 0.5]], dtype=np.float64)
        win_idx = (0, max(1, T - 1))
        path_source = "none_static"
    elif object_transport_detected:
        path_w, win_idx = _track_transport_path(motion, vac, arr_blob, va_info["lab_frames"])
        path_source = "vacated_to_arrived_viterbi"
    else:
        path_w, win_idx = _track_dominant_motion_path(motion)
        path_source = "dominant_motion_centroid"

    # Full-resolution geometry from full un-decimated path_w, plus 6-pt resampled path
    path_full_orig = np.stack([path_w[:, 0] * scale_x, path_w[:, 1] * scale_y], axis=1)
    geom = _compute_path_geometry(path_full_orig)

    path_6_w = _resample_path_6pt(path_w)
    path_6_uv = [
        [
            round(float(np.clip(p[0] / float(ww), 0.0, 1.0)), 4),
            round(float(np.clip(p[1] / float(wh), 0.0, 1.0)), 4),
        ]
        for p in path_6_w
    ]
    path_6_px = [
        [
            round(float(np.clip(p[0] * scale_x, 0.0, float(orig_w))), 2),
            round(float(np.clip(p[1] * scale_y, 0.0, float(orig_h))), 2),
        ]
        for p in path_6_w
    ]

    net_disp_px = geom["net_disp_px"]
    path_len_px = geom["path_len_px"]
    arc_ratio = geom["arc_height_ratio"]
    perp_ratio = geom["perp_arc_ratio"]
    tortuosity = geom["path_tortuosity"]
    net_disp_norm = net_disp_px / max(orig_diag, 1e-6)
    path_len_norm = path_len_px / max(orig_diag, 1e-6)

    # Optional depth cues at vacated & arrived regions
    vac_depth_m = vac["depth_m"] if (vac is not None and vac.get("depth_m") is not None) else None
    arr_depth_m = arr_blob["depth_m"] if (arr_blob is not None and arr_blob.get("depth_m") is not None) else None
    depth_delta_m = (
        round(float(arr_depth_m - vac_depth_m), 4)
        if (vac_depth_m is not None and arr_depth_m is not None)
        else None
    )

    # Action primitive classification (4 general physical regimes, zero video/object hardcoding)
    min_transport_norm = 0.055  # ~44 px on 640x480
    # Normalized active-frame motion density (peak mean flow energy / work_diag)
    work_diag = math.hypot(ww, wh)
    peak_flow_norm = peak_frame_e / max(work_diag, 1.0)
    active_e_frames = int(np.sum(frame_e > max(0.35, 0.002 * work_diag)))

    if not motion_detected:
        primitive = "static_no_motion"
        prim_conf = 0.96
        prim_reason = "no_coherent_foreground_motion_above_noise_floor"
    elif (not object_transport_detected) and (
        (
            T >= 4
            and vac is None
            and arr_blob is None
            and peak_flow_norm < 0.0038
            and active_e_frames <= 6
            and arm_info["active_arm_side"] != "bimanual"
        )
        or (path_len_norm < 0.035 and net_disp_norm < 0.030)
    ):
        # Intercepts zero-displacement false targets (e.g. minor corner arm entry without object move)
        primitive = "static_no_motion"
        prim_conf = round(float(np.clip(0.88 - peak_flow_norm * 40.0, 0.62, 0.93)), 4)
        prim_reason = "no_object_transport_and_minimal_workspace_motion"
    elif not object_transport_detected:
        # Active sustained manipulation without separated object relocation (e.g. lid open, twist, pour)
        primitive = "in_place_articulate"
        prim_conf = round(
            float(np.clip(0.64 + 0.18 * min(1.0, peak_flow_norm / 0.015) + (0.10 if vac is not None else 0.0), 0.58, 0.94)),
            4,
        )
        prim_reason = "active_manipulation_without_separated_object_relocation"
    elif net_disp_norm < min_transport_norm:
        primitive = "in_place_articulate" if path_len_norm >= 0.06 else "static_no_motion"
        prim_conf = 0.72
        prim_reason = "short_net_displacement_relative_to_frame"
    else:
        # Clear separated object transport: distinguish lift_and_place vs planar_push
        lifted = (
            (arc_ratio >= 0.13)
            or (perp_ratio >= 0.19 and arc_ratio >= 0.06)
            or (perp_ratio >= 0.28 and tortuosity >= 1.18)
        )
        if lifted:
            primitive = "lift_and_place"
            strength = max(arc_ratio / 0.25, perp_ratio / 0.30)
            prim_conf = round(float(np.clip(0.60 + 0.35 * min(1.0, strength), 0.60, 0.96)), 4)
            prim_reason = f"arched_transport_arc={arc_ratio:.3f}_perp={perp_ratio:.3f}"
        else:
            primitive = "planar_push"
            flatness = 1.0 - min(1.0, max(arc_ratio / 0.13, perp_ratio / 0.19))
            prim_conf = round(float(np.clip(0.62 + 0.33 * flatness, 0.60, 0.95)), 4)
            prim_reason = f"low_arc_planar_transport_arc={arc_ratio:.3f}_perp={perp_ratio:.3f}"

    if primitive == "static_no_motion":
        # Guarantee zero-displacement contract for downstream stages whenever static_no_motion is declared
        anchor_uv = [0.5, 0.5]
        anchor_px = [round(0.5 * float(orig_w), 2), round(0.5 * float(orig_h), 2)]
        path_6_uv = [list(anchor_uv) for _ in range(6)]
        path_6_px = [list(anchor_px) for _ in range(6)]
        net_disp_px = 0.0
        net_disp_norm = 0.0
        path_len_px = 0.0
        path_len_norm = 0.0
        arc_ratio = 0.0
        perp_ratio = 0.0
        tortuosity = 1.0
        geom["upward_lift_px"] = 0.0
        path_source = "none_static"

    active_win_frac = [
        round(float(win_idx[0]) / float(max(T - 1, 1)), 4),
        round(float(win_idx[1]) / float(max(T - 1, 1)), 4),
    ]

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "video_meta": {k: v for k, v in meta.items() if k != "sampled_indices"},
        "sampled_indices": meta["sampled_indices"],
        "tracking": motion["tracking"],
        "motion_detected": bool(motion_detected),
        "object_transport_detected": bool(object_transport_detected),
        "active_arm_side": arm_info["active_arm_side"],
        "active_arm_confidence": arm_info["active_arm_confidence"],
        "arm_motion_breakdown": arm_info["arm_motion_breakdown"],
        "action_primitive": primitive,
        "primitive_confidence": float(prim_conf),
        "primitive_reason": prim_reason,
        "path_source": path_source,
        "active_window_frac": active_win_frac,
        "path_uv_6pt": path_6_uv,
        "path_px_6pt": path_6_px,
        "net_disp_px": float(net_disp_px),
        "net_disp_norm": round(float(net_disp_norm), 4),
        "path_len_px": float(path_len_px),
        "path_len_norm": round(float(path_len_norm), 4),
        "upward_lift_px": float(geom["upward_lift_px"]),
        "arc_height_ratio": float(arc_ratio),
        "perp_arc_ratio": float(perp_ratio),
        "path_tortuosity": float(tortuosity),
        "vacated_uv": [round(float(vac["uv"][0]), 4), round(float(vac["uv"][1]), 4)] if vac is not None else None,
        "vacated_bbox_uv": [round(float(v), 4) for v in vac["bbox_uv"]] if vac is not None else None,
        "vacated_confidence": float(va_info["vacated_confidence"]),
        "arrived_uv": [round(float(arr_blob["uv"][0]), 4), round(float(arr_blob["uv"][1]), 4)] if arr_blob is not None else None,
        "arrived_bbox_uv": [round(float(v), 4) for v in arr_blob["bbox_uv"]] if arr_blob is not None else None,
        "arrived_confidence": float(va_info["arrived_confidence"]),
        "transport_pair_confidence": float(va_info["pair_confidence"]),
        "transport_pair_breakdown": va_info.get("pair_breakdown", {}),
        "change_candidates_count": int(va_info["candidates_count"]),
        "optional_scene_cues": {
            "robot_mask_applied": arr["robot_mask"] is not None,
            "foreground_mask_applied": arr["foreground_mask"] is not None,
            "foreground_mask_effective": bool(arr["foreground_mask_effective"]),
            "workspace_mask_effective": bool(arr["workspace_mask_effective"]),
            "depth_applied": arr["depth_map"] is not None,
            "vacated_depth_m": round(float(vac_depth_m), 4) if vac_depth_m is not None else None,
            "arrived_depth_m": round(float(arr_depth_m), 4) if arr_depth_m is not None else None,
            "depth_delta_m": depth_delta_m,
        },
        "projection_note": "2d_image_plane_trajectory_without_3d_object_height",
        "peak_frame_motion_energy": round(float(peak_frame_e), 4),
        "max_track_disp_px": round(float(max_track_disp_px), 2),
        "runtime_total_s": round(float(time.perf_counter() - t_total0), 4),
    }

    if return_internal:
        summary["_internal"] = {
            "frame0_work": arr["frames"][0],
            "frame_end_work": arr["frames"][-1],
            "active_tracks": active_tracks[:40],
            "path_work": path_w,
        }
    return summary


def render_trajectory_overlay(
    frame_bgr: np.ndarray,
    summary: dict[str, Any],
    *,
    active_tracks: list[dict[str, Any]] | None = None,
    title: str | None = None,
) -> np.ndarray:
    """Draw dense LK tracks, vacated/arrived regions, 6-pt trajectory arc, and summary HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Faint cyan/orange sample of top active LK trajectories
    if active_tracks:
        for tr in active_tracks[:30]:
            pts_uv = tr.get("pts_uv")
            if pts_uv is None or len(pts_uv) < 2:
                continue
            pts_i = np.stack([pts_uv[:, 0] * w, pts_uv[:, 1] * h], axis=1).astype(np.int32)
            cv2.polylines(vis, [pts_i], isClosed=False, color=(200, 180, 60), thickness=1, lineType=cv2.LINE_AA)

    # 2. Vacated (red dashed-style box + circle) & Arrived (green box + circle)
    vac_bb = summary.get("vacated_bbox_uv")
    vac_uv = summary.get("vacated_uv")
    if vac_bb is not None:
        cv2.rectangle(
            vis,
            (int(vac_bb[0] * w), int(vac_bb[1] * h)),
            (int(vac_bb[2] * w), int(vac_bb[3] * h)),
            (40, 60, 255), 2, cv2.LINE_AA,
        )
    if vac_uv is not None:
        vx, vy = int(vac_uv[0] * w), int(vac_uv[1] * h)
        cv2.circle(vis, (vx, vy), 8, (40, 60, 255), 2, cv2.LINE_AA)
        cv2.putText(
            vis, f"VAC({summary.get('vacated_confidence', 0):.2f})",
            (min(w - 95, max(4, vx - 28)), max(18, vy - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 80, 255), 1, cv2.LINE_AA,
        )

    arr_bb = summary.get("arrived_bbox_uv")
    arr_uv = summary.get("arrived_uv")
    if arr_bb is not None:
        cv2.rectangle(
            vis,
            (int(arr_bb[0] * w), int(arr_bb[1] * h)),
            (int(arr_bb[2] * w), int(arr_bb[3] * h)),
            (40, 230, 80), 2, cv2.LINE_AA,
        )
    if arr_uv is not None:
        ax, ay = int(arr_uv[0] * w), int(arr_uv[1] * h)
        cv2.circle(vis, (ax, ay), 8, (40, 230, 80), 2, cv2.LINE_AA)
        cv2.putText(
            vis, f"ARR({summary.get('arrived_confidence', 0):.2f})",
            (min(w - 95, max(4, ax - 28)), min(h - 8, ay + 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 240, 90), 1, cv2.LINE_AA,
        )

    # 3. Primary 6-point trajectory arc (yellow -> magenta gradient + chord)
    p6 = summary.get("path_uv_6pt") or []
    if len(p6) == 6 and summary.get("motion_detected") and summary.get("action_primitive") != "static_no_motion":
        pts6 = np.array([[int(p[0] * w), int(p[1] * h)] for p in p6], dtype=np.int32)
        # Straight chord reference line
        cv2.line(vis, tuple(pts6[0]), tuple(pts6[-1]), (170, 170, 170), 1, cv2.LINE_AA)
        for k in range(5):
            frac = k / 4.0
            col = (int(40 + 215 * frac), int(255 * (1.0 - 0.65 * frac)), 255)
            cv2.line(vis, tuple(pts6[k]), tuple(pts6[k + 1]), col, 3, cv2.LINE_AA)
        for k, pt in enumerate(pts6):
            rad = 6 if k in (0, 5) else 4
            col = (40, 60, 255) if k == 0 else ((40, 230, 80) if k == 5 else (0, 235, 255))
            cv2.circle(vis, tuple(pt), rad, col, -1, cv2.LINE_AA)
            cv2.circle(vis, tuple(pt), rad, (20, 20, 20), 1, cv2.LINE_AA)

    # 4. Compact translucent HUD header
    bar_h = 46
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0.0, vis)
    tag = title or Path(summary["video_meta"]["path"]).stem
    l1 = f"{tag} | {summary['action_primitive']} | arm={summary['active_arm_side']} ({summary['active_arm_confidence']:.2f})"
    l2 = (
        f"disp={summary['net_disp_px']:.0f}px len={summary['path_len_px']:.0f}px "
        f"arc={summary['arc_height_ratio']:.2f} trk={summary['tracking']['tracks_active']} "
        f"t={summary['runtime_total_s']:.2f}s"
    )
    cv2.putText(vis, l1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(vis, l2, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 230, 200), 1, cv2.LINE_AA)
    return vis


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract dense video motion trajectory & action primitive.")
    ap.add_argument("video", type=Path, help="Input real demonstration MP4 video")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
    ap.add_argument("--overlay", type=Path, default=None, help="Optional trajectory overlay JPG/PNG path")
    ap.add_argument("--n-frames", type=int, default=28)
    ap.add_argument("--grid-step", type=int, default=16)
    ap.add_argument("--fb-err", type=float, default=2.0)
    ap.add_argument("--backend", default="lk_cpu")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--stabilize-camera", action="store_true")
    args = ap.parse_args()

    res = extract_action_trajectory_summary(
        args.video,
        n_frames=args.n_frames,
        grid_step_px=args.grid_step,
        fb_err_thresh_px=args.fb_err,
        backend=args.backend,
        allow_backend_fallback=not args.no_fallback,
        stabilize_camera=bool(args.stabilize_camera),
        return_internal=(args.overlay is not None),
    )
    internal = res.pop("_internal", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.overlay is not None and internal is not None:
        ov = render_trajectory_overlay(internal["frame0_work"], res, active_tracks=internal["active_tracks"])
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), ov)
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
