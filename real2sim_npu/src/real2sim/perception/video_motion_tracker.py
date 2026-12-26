"""Universal multi-frame visual motion tracker & initial-state drift detector.

Zero dataset priors, zero object-name hardcoding, zero simulation ground-truth access.
Operates strictly on an anonymous input video (RGB) and rendered simulation camera RGB-D
(camera intrinsics/extrinsics + depth buffer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_keyframes(video_path: Path, n_samples: int = 16) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode exact frame 0, evenly spaced intermediate frames, and last decodable frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total < 2:
        cap.release()
        raise RuntimeError(f"Video too short: {total} frames")

    indices = sorted(set(np.rint(np.linspace(0, total - 1, max(2, n_samples))).astype(int).tolist()))
    frames: list[np.ndarray] = []
    kept_indices: list[int] = []
    idx_set = set(indices)
    max_idx = indices[-1]
    for i in range(max_idx + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if i in idx_set:
            frames.append(frame)
            kept_indices.append(i)
    cap.release()
    if len(frames) < 2:
        raise RuntimeError("Failed to decode at least 2 frames")
    meta = {
        "source_sha256": sha256_file(video_path),
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": total,
        "sampled_indices": kept_indices,
    }
    return frames, meta


def estimate_camera_homography(frame_a: np.ndarray, frame_b: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate static background homography H mapping frame_b -> frame_a using ORB + RANSAC."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=1500)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 12 or len(kp_b) < 12:
        return np.eye(3, dtype=np.float64), 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des_b, des_a), key=lambda m: m.distance)[:300]
    if len(matches) < 12:
        return np.eye(3, dtype=np.float64), 0.0
    pts_b = np.float32([kp_b[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_a = np.float32([kp_a[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        return np.eye(3, dtype=np.float64), 0.0
    inlier_ratio = float(mask.ravel().mean())
    if inlier_ratio < 0.25:
        return np.eye(3, dtype=np.float64), inlier_ratio
    return H, inlier_ratio


def detect_net_displacement_regions(
    frame0: np.ndarray,
    frame_end: np.ndarray,
    min_area_frac: float = 0.002,
    max_area_frac: float = 0.25,
) -> dict[str, Any]:
    """Compare frame 0 and stabilized final frame to find net-displaced object regions."""
    h, w = frame0.shape[:2]
    H, inlier_ratio = estimate_camera_homography(frame0, frame_end)
    warped_end = cv2.warpPerspective(frame_end, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    lab0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab1 = cv2.cvtColor(warped_end, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab1 - lab0, axis=2)
    # Suppress border warp artifacts
    border = max(4, min(h, w) // 40)
    diff[:border, :] = 0
    diff[-border:, :] = 0
    diff[:, :border] = 0
    diff[:, -border:] = 0

    thr = max(16.0, float(np.percentile(diff, 92)))
    mask = (diff > thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    img_area = float(h * w)
    regions = []
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        frac = area / img_area
        if frac < min_area_frac or frac > max_area_frac:
            continue
        x, y, bw, bh = [int(stats[i, k]) for k in (
            cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
        )]
        cx, cy = float(centroids[i, 0]), float(centroids[i, 1])
        regions.append({
            "bbox_xywh": [x, y, bw, bh],
            "centroid_px": [round(cx, 2), round(cy, 2)],
            "area_frac": round(frac, 5),
            "mean_lab_diff": round(float(diff[labels == i].mean()), 2),
        })
    regions.sort(key=lambda r: r["area_frac"], reverse=True)
    return {
        "homography_inlier_ratio": round(inlier_ratio, 4),
        "change_regions": regions[:12],
    }


def check_sim_temporal_alignment(
    real_frame0: np.ndarray,
    real_frame_end: np.ndarray,
    sim_frame0: np.ndarray,
) -> dict[str, Any]:
    """Zero-oracle check whether a compiled simulation frame 0 matches real frame 0 vs real final frame.

    Computes edge-structure IoU / correlation and Lab similarity against both real t0 and real t_end.
    If sim_frame0 is significantly closer to real_frame_end than real_frame0 in changed regions,
    flags temporal_drift_to_end=True.
    """
    h, w = real_frame0.shape[:2]
    sim_resized = cv2.resize(sim_frame0, (w, h), interpolation=cv2.INTER_AREA)

    def edge_score(a: np.ndarray, b: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
        ea = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 60, 150)
        eb = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 60, 150)
        k = np.ones((5, 5), np.uint8)
        da = (cv2.dilate(ea, k) > 0)
        db = (cv2.dilate(eb, k) > 0)
        if roi_mask is not None and roi_mask.any():
            da = da & roi_mask
            db = db & roi_mask
        inter = float(np.logical_and(da, db).sum())
        union = float(np.logical_or(da, db).sum()) + 1e-6
        return inter / union

    def lab_dist(a: np.ndarray, b: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
        la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
        lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
        d = np.linalg.norm(la - lb, axis=2)
        if roi_mask is not None and roi_mask.any():
            return float(d[roi_mask].mean())
        return float(d.mean())

    # Compensate camera drift on real_frame_end before comparing ROI
    H, _ = estimate_camera_homography(real_frame0, real_frame_end)
    warped_end = cv2.warpPerspective(real_frame_end, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Focus ROI on regions that actually changed between real t0 and stabilized real t_end
    lab0 = cv2.cvtColor(real_frame0, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab1 = cv2.cvtColor(warped_end, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab1 - lab0, axis=2)
    roi = diff > max(16.0, float(np.percentile(diff, 90)))

    e0 = edge_score(sim_resized, real_frame0, roi)
    e1 = edge_score(sim_resized, warped_end, roi)
    l0 = lab_dist(sim_resized, real_frame0, roi)
    l1 = lab_dist(sim_resized, warped_end, roi)

    drift_flag = bool((e1 > e0 + 0.04) and (l1 < l0 - 1.5))
    return {
        "roi_edge_iou_vs_t0": round(e0, 4),
        "roi_edge_iou_vs_tend": round(e1, 4),
        "roi_lab_dist_vs_t0": round(l0, 3),
        "roi_lab_dist_vs_tend": round(l1, 3),
        "temporal_drift_to_end": drift_flag,
    }


def classify_motion_primitive(
    source_xyz: list[float],
    goal_xyz: list[float],
    extent_xyz: list[float],
    max_gripper_aperture: float,
    lifted_evidence: bool = False,
) -> dict[str, Any]:
    """Classify manipulation primitive purely from 3D geometry and kinematics (zero object-name rules)."""
    src = np.asarray(source_xyz, dtype=np.float64)
    dst = np.asarray(goal_xyz, dtype=np.float64)
    ext = np.asarray(extent_xyz, dtype=np.float64)
    delta = dst - src
    horiz_dist = float(np.linalg.norm(delta[:2]))
    vert_delta = float(delta[2])
    min_horiz_dim = float(min(ext[0], ext[1]))
    graspable_by_width = bool(min_horiz_dim <= max(0.005, max_gripper_aperture - 0.006))

    if (not lifted_evidence) and (abs(vert_delta) < 0.025) and (horiz_dist >= 0.025):
        if not graspable_by_width:
            primitive = "push_slide"
            reason = "planar_displacement_and_exceeds_gripper_aperture"
        else:
            primitive = "push_slide"
            reason = "planar_displacement_without_lift_evidence"
    elif lifted_evidence and graspable_by_width:
        primitive = "pick_place"
        reason = "lift_evidence_and_within_gripper_aperture"
    elif graspable_by_width:
        primitive = "pick_place"
        reason = "within_gripper_aperture_default"
    else:
        primitive = "push_slide"
        reason = "exceeds_gripper_aperture_fallback_to_push"

    return {
        "primitive": primitive,
        "reason": reason,
        "horiz_dist_m": round(horiz_dist, 4),
        "vert_delta_m": round(vert_delta, 4),
        "min_horiz_dim_m": round(min_horiz_dim, 4),
        "max_gripper_aperture_m": round(float(max_gripper_aperture), 4),
        "graspable_by_width": graspable_by_width,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--sim-frame0", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frames, meta = decode_keyframes(args.video, n_samples=16)
    motion = detect_net_displacement_regions(frames[0], frames[-1])
    report: dict[str, Any] = {"video": meta, "motion": motion}
    if args.sim_frame0 is not None and args.sim_frame0.is_file():
        sim_img = cv2.imread(str(args.sim_frame0))
        if sim_img is not None:
            report["sim_temporal_alignment"] = check_sim_temporal_alignment(frames[0], frames[-1], sim_img)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
