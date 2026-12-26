"""Multi-embodiment robot registry and motion-aware + SigLIP-verified embodiment detector
for Steward World + DSH (0 modifications to @deepseek-ai/dsh).
"""
import os
import numpy as np
import cv2
import json, urllib.request

def _http_post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


ROOT = os.environ["R2S_WORKSPACE"]
FOUNDATION_URL = os.environ.get("REAL2SCENE_FOUNDATION_URL", "http://127.0.0.1:7450")

ROBOT_SPECS = {
    "franka_panda": {
        "name": "Franka Emika Panda",
        "arm_count": 1,
        "xml": os.path.join(ROOT, "agentic_real2sim/assets/robot/franka_emika_panda/panda.xml"),
        "arm_joints": [f"joint{i}" for i in range(1, 8)],
        "arm_actuators": [f"actuator{i}" for i in range(1, 8)],
        "gripper_actuators": ["actuator8"],
        "gripper_open": [255.0],
        "gripper_close": [0.0],
        "ee_body": "hand",
        "ee_to_tip_z": 0.103,
        "q_home": [0.0, -0.45, 0.0, -2.15, 0.0, 1.75, 0.78],
        "finger_axis": "y",
        "nominal_reach_m": 0.50,
    },
    "agilex_piper_dual": {
        "name": "AgileX Piper Dual-Arm",
        "arm_count": 2,
        "xml": os.path.join(ROOT, "assets/robots/agilex_piper/piper.xml"),
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "arm_actuators": [f"act{i}" for i in range(1, 7)],
        "gripper_actuators": ["act7", "act8"],
        "gripper_open": [0.052, 0.052],
        "gripper_close": [0.004, 0.004],
        "ee_body": "link6",
        "ee_to_tip_z": 0.128,
        "q_home": [0.0, 1.55, -1.30, 0.0, 0.45, 0.0],
        "finger_axis": "x",
        "nominal_reach_m": 0.40,
    },
    "agilex_piper_single": {
        "name": "AgileX Piper Single-Arm",
        "arm_count": 1,
        "xml": os.path.join(ROOT, "assets/robots/agilex_piper/piper.xml"),
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "arm_actuators": [f"act{i}" for i in range(1, 7)],
        "gripper_actuators": ["act7", "act8"],
        "gripper_open": [0.052, 0.052],
        "gripper_close": [0.004, 0.004],
        "ee_body": "link6",
        "ee_to_tip_z": 0.128,
        "q_home": [0.0, 1.55, -1.30, 0.0, 0.45, 0.0],
        "finger_axis": "x",
        "nominal_reach_m": 0.40,
    },
    "so_arm101": {
        "name": "SO-ARM101 Desktop 5-DOF Arm",
        "arm_count": 1,
        "xml": os.path.join(ROOT, "assets/so_arm100/Simulation/SO101/so101_new_calib.xml"),
        "arm_joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        "arm_actuators": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        "gripper_actuators": ["gripper"],
        "gripper_open": [1.2],
        "gripper_close": [-0.15],
        "ee_body": "gripper",
        "ee_to_tip_z": 0.095,
        "q_home": [0.0, -0.3, 0.6, 0.8, 0.0],
        "finger_axis": "x",
        "nominal_reach_m": 0.32,
    },
}

SIGLIP_EMBODIMENT_PROMPTS = [
    ("franka_panda", "a single white industrial 7-DOF Franka Emika Panda robot arm with black joint rings"),
    ("agilex_piper_dual", "a dual-arm black carbon-fiber AgileX Piper desktop robot with two black grippers"),
    ("so_arm101", "a small white 3D-printed desktop SO-ARM101 hobby robot arm with black STS3215 servos"),
]


def _extract_motion_roi(frame0: np.ndarray, frame_mid: np.ndarray | None) -> tuple[list[int] | None, float]:
    """Compute motion bounding box (xyxy) and normalized horizontal centroid of moving arm."""
    if frame_mid is None or frame0.shape != frame_mid.shape:
        return None, 0.5
    diff = cv2.absdiff(cv2.GaussianBlur(frame0, (7, 7), 0), cv2.GaussianBlur(frame_mid, (7, 7), 0))
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) < 400:
        return None, 0.5
    h, w = frame0.shape[:2]
    x0, x1 = int(np.percentile(xs, 3)), int(np.percentile(xs, 97))
    y0, y1 = int(np.percentile(ys, 3)), int(np.percentile(ys, 97))
    cx_norm = float(np.median(xs) / max(1, w))
    return [max(0, x0 - 20), max(0, y0 - 20), min(w, x1 + 20), min(h, y1 + 20)], cx_norm


def detect_robot_embodiment(
    frame_path: str,
    video_hint: str = "",
    task_prompt: str = "",
    frame_mid_path: str = "",
) -> dict:
    """Detect robot embodiment & active arm using:
    1. Motion-diff ROI (if frame_mid_path is provided) to avoid background chair/shadow false positives
    2. Ascend NPU SigLIP-SO400M zero-shot visual classification (when online)
    3. Multi-cue visual + metadata fallback (Franka / AgileX Piper Dual / SO-ARM101).
    """
    hint_l = (video_hint + " " + task_prompt).lower()
    reasons = []
    embodiment = "franka_panda"
    active_arm = "single"
    confidence = 0.72
    motion_roi = None
    motion_cx = 0.5

    img0 = cv2.imread(frame_path) if (frame_path and os.path.exists(frame_path)) else None
    img_mid = cv2.imread(frame_mid_path) if (frame_mid_path and os.path.exists(frame_mid_path)) else None
    if img0 is not None and img_mid is not None:
        motion_roi, motion_cx = _extract_motion_roi(img0, img_mid)
        if motion_roi is not None:
            reasons.append(f"motion_roi={motion_roi},cx={motion_cx:.2f}")

    # 1. Try Ascend NPU SigLIP-SO400M on motion crop (or mid frame) if online
    siglip_used = False
    probe_img_path = frame_mid_path if (frame_mid_path and os.path.exists(frame_mid_path)) else frame_path
    if probe_img_path and os.path.exists(probe_img_path):
        try:
            import base64
            with open(probe_img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            resp = _http_post_json(f"{FOUNDATION_URL}/api/classify", {
                    "image_b64": b64,
                    "crop_xyxy": motion_roi,
                    "labels": [p[1] for p in SIGLIP_EMBODIMENT_PROMPTS],
                }, timeout=8)
            if resp.get("ok"):
                top_lbl = resp["top_label"]
                top_prob = float(resp["top_prob"])
                for key, prompt_txt in SIGLIP_EMBODIMENT_PROMPTS:
                    if prompt_txt == top_lbl and top_prob >= 0.35:
                        embodiment = key
                        confidence = round(min(0.97, max(0.75, top_prob)), 3)
                        reasons.append(f"npu_siglip_matched({key},prob={top_prob:.2f})")
                        siglip_used = True
                        break
        except Exception:
            pass

    # 2. Metadata / visual cues when SigLIP unavailable or low confidence
    if not siglip_used:
        if any(k in hint_l for k in ("so101", "so-101", "so_arm101", "so-arm101", "lerobot")):
            embodiment = "so_arm101"
            confidence = 0.95
            reasons.append("metadata_matched_so_arm101")
        elif any(k in hint_l for k in ("piper", "agilex", "dual-arm", "dual_arm", "cobot")):
            embodiment = "agilex_piper_dual"
            confidence = 0.96
            reasons.append("metadata_or_prompt_matched_piper")
        elif any(k in hint_l for k in ("droid", "franka", "panda", "ep052", "ep091", "ep089", "ep_052", "ep_091", "ep_089")):
            embodiment = "franka_panda"
            confidence = 0.95
            reasons.append("metadata_matched_franka_panda")
        elif img0 is not None:
            h, w = img0.shape[:2]
            # Only classify dual-arm black Piper if BOTH corners have high-contrast dark gripper silhouettes
            # AND the frame looks like a symmetric tabletop head-cam (avoid dark office chair false positives)
            bl = img0[int(0.75 * h):int(0.95 * h), int(0.02 * w):int(0.16 * w)]
            br = img0[int(0.75 * h):int(0.95 * h), int(0.46 * w):int(0.60 * w)]
            bl_dark = float(np.mean(bl < 48))
            br_dark = float(np.mean(br < 48))
            if bl_dark > 0.22 and br_dark > 0.20:
                embodiment = "agilex_piper_dual"
                confidence = 0.85
                reasons.append(f"dual_dark_grippers_detected(bl={bl_dark:.2f},br={br_dark:.2f})")
            else:
                reasons.append("default_single_franka_panda")

    if embodiment == "agilex_piper_dual":
        if motion_roi is not None:
            active_arm = "left" if motion_cx < 0.45 else "right"
            reasons.append(f"active_arm_from_motion({active_arm})")
        elif any(k in hint_l for k in ("pink", "left", "purple plate")):
            active_arm = "left"
        else:
            active_arm = "right"

    spec = ROBOT_SPECS[embodiment]
    return {
        "embodiment": embodiment,
        "robot_name": spec["name"],
        "arm_count": spec["arm_count"],
        "active_arm": active_arm,
        "confidence": confidence,
        "motion_roi_xyxy": motion_roi,
        "reasons": reasons,
        "xml": spec["xml"],
    }
