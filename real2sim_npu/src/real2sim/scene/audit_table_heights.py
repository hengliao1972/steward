"""Generic, read-only metric support-surface height audit across MuJoCo Real2Sim scenes.

Zero per-scene/video/task hardcoding, zero legacy agent parameters, and strictly
read-only with respect to all input scene XMLs, asset directories, and videos.

Combines:
  1. Pure-kinematic & AABB extraction from compiled MjModel/MjData at t=0 keyframe:
     floor_z, robot pelvis/base height, foot min Z, CAD head/shoulder/link-radius ruler,
     upper-chain distal hand_min_z & clearance, main_cam pose/FOV, and primary support
     surface cluster (table_z, width x depth, supported free-joint objects).
  2. Optional real-frame metric depth estimation (`Depth-Anything-V2-Metric-Indoor-Large-hf`)
     and generic robot-only segmentation (`SAM3` with task-agnostic robot prompts) via
     built-in batch worker subcommands (no MuJoCo required inside NPU worker processes).
  3. Multiple independent metric support-height estimators anchored to robot CAD geometry:
     - `est_da2_cam_z`: native DA2-Metric (s=1.0) plane drop below scene `main_cam.z`.
     - `est_da2_cad_head_z`: native DA2-Metric drop below humanoid CAD standing head height
       (isolates scenes where monocular scale inflated `main_cam.z` above the robot's head).
     - `est_floor_ratio_z`: scale-invariant floor-to-table vertical drop ratio (when floor
       is visible in `main_cam`).
     - `est_cad_anchored_z`: DA2-Metric scaled by robot-CAD anchor `s_cad` (overlap depth
       ratio, apparent arm-link tube radius vs CAD mesh radius, bilateral shoulder/arm span).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Generic, strictly task-agnostic robot-only prompts (zero object/scene nouns).
GENERIC_ROBOT_PROMPTS = [
    "robot",
    "robotic arm",
    "robot gripper",
    "mechanical arm",
]

DEFAULT_DA2_MODEL = os.environ.get("REAL2SIM_DA2_MODEL", "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf")
DEFAULT_SAM3_CKPT = os.environ.get("SAM3_CKPT", "models/sam3/sam3.pt")
DEFAULT_NPU_PYTHON = os.environ.get("REAL2SIM_NPU_PYTHON", sys.executable)
DEFAULT_SAM3_PYTHON = os.environ.get("REAL2SIM_SAM3_PYTHON", sys.executable)
DEFAULT_CANN_ENV = os.environ.get("CANN_SET_ENV", "/usr/local/Ascend/ascend-toolkit/set_env.sh")


# ---------------------------------------------------------------------------
# Built-in NPU batch workers (imported lazily so MuJoCo env needs no torch)
# ---------------------------------------------------------------------------
def _run_worker_da2(req_path: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass

    req = json.loads(req_path.read_text(encoding="utf-8"))
    model_id = req.get("model_id", DEFAULT_DA2_MODEL)
    local_only = bool(req.get("local_files_only", True))
    has_npu = hasattr(torch, "npu") and bool(torch.npu.is_available())
    has_cuda = bool(torch.cuda.is_available())
    req_dev = req.get("device", "auto")
    if req_dev == "auto":
        device = "npu:0" if has_npu else ("cuda:0" if has_cuda else "cpu")
    else:
        device = req_dev

    t0 = time.monotonic()
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_only)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=local_only).to(device).eval()
    load_s = round(time.monotonic() - t0, 2)

    results = []
    for item in req["items"]:
        img_p = Path(item["image_path"])
        out_p = Path(item["out_npy"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.is_file() and not req.get("overwrite", False):
            results.append({"key": item["key"], "ok": True, "cached": True})
            continue
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        t1 = time.monotonic()
        inputs = processor(images=im, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            pred = model(**inputs).predicted_depth
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred_up = torch.nn.functional.interpolate(
                pred.float(), size=(h, w), mode="bilinear", align_corners=False,
            )[0, 0]
            depth_np = pred_up.detach().cpu().numpy().astype(np.float32)
        np.save(out_p, depth_np)
        results.append({
            "key": item["key"],
            "ok": True,
            "cached": False,
            "shape": [int(h), int(w)],
            "min_m": round(float(np.nanmin(depth_np)), 4),
            "med_m": round(float(np.nanmedian(depth_np)), 4),
            "max_m": round(float(np.nanmax(depth_np)), 4),
            "infer_s": round(time.monotonic() - t1, 3),
        })
        print(f"[DA2] {item['key']} med={results[-1]['med_m']}m ({results[-1]['infer_s']}s)", flush=True)

    summary = {"model_id": model_id, "device": device, "load_s": load_s, "count": len(results), "results": results}
    Path(req["out_summary"]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _run_worker_sam3(req_path: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    req = json.loads(req_path.read_text(encoding="utf-8"))
    ckpt = req.get("ckpt", DEFAULT_SAM3_CKPT)
    prompts = req.get("prompts", GENERIC_ROBOT_PROMPTS)
    score_thr = float(req.get("score_threshold", 0.35))
    max_area_frac = float(req.get("max_area_frac", 0.72))
    has_npu = hasattr(torch, "npu") and bool(torch.npu.is_available())
    has_cuda = bool(torch.cuda.is_available())
    req_dev = req.get("device", "auto")
    device = ("npu:0" if has_npu else ("cuda:0" if has_cuda else "cpu")) if req_dev == "auto" else req_dev

    t0 = time.monotonic()
    try:
        model = build_sam3_image_model(checkpoint_path=ckpt, device=device, eval_mode=True, load_from_HF=False)
    except TypeError:
        model = build_sam3_image_model(checkpoint_path=ckpt, device=device, eval_mode=True)
    model = model.to(device).eval()
    processor = Sam3Processor(model, device=device, confidence_threshold=score_thr)
    load_s = round(time.monotonic() - t0, 2)

    results = []
    for item in req["items"]:
        img_p = Path(item["image_path"])
        out_p = Path(item["out_png"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.is_file() and not req.get("overwrite", False):
            results.append({"key": item["key"], "ok": True, "cached": True})
            continue
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        union = np.zeros((h, w), dtype=np.uint8)
        t1 = time.monotonic()
        with torch.no_grad():
            state = processor.set_image(im)
            for pr in prompts:
                out = processor.set_text_prompt(state=state, prompt=pr)
                masks = out.get("masks")
                scores = out.get("scores")
                if masks is None or scores is None or len(scores) == 0:
                    continue
                m_np = masks.detach().float().cpu().numpy()
                s_np = scores.detach().float().cpu().numpy().reshape(-1)
                for mi, sc in zip(m_np, s_np):
                    if float(sc) < score_thr:
                        continue
                    mb = np.squeeze(mi) > 0.5
                    if mb.shape != (h, w):
                        mb = np.asarray(Image.fromarray(mb.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
                    if float(mb.mean()) > max_area_frac:
                        continue
                    union[mb] = 255
        Image.fromarray(union).save(out_p)
        cov = round(float((union > 0).mean()), 4)
        results.append({"key": item["key"], "ok": True, "cached": False, "coverage": cov, "infer_s": round(time.monotonic() - t1, 3)})
        print(f"[SAM3] {item['key']} cov={cov:.3f} ({results[-1]['infer_s']}s)", flush=True)

    summary = {"ckpt": ckpt, "device": device, "load_s": load_s, "count": len(results), "results": results}
    Path(req["out_summary"]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pure-geometry MuJoCo inspection helpers (shared with metric_height_calibrator)
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_keyframe_id(m: Any, preferred: str | None = None) -> tuple[int, str | None]:
    import mujoco as mj

    if preferred:
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, preferred)
        if kid >= 0:
            return int(kid), preferred
    for cand in ("stand", "arm_home", "home"):
        kid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, cand)
        if kid >= 0:
            return int(kid), cand
    if m.nkey > 0:
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, 0) or "key_0"
        return 0, nm
    return -1, None


def reset_to_keyframe(m: Any, d: Any, keyframe: str | None = None) -> str | None:
    import mujoco as mj

    kid, used = select_keyframe_id(m, keyframe)
    if kid >= 0:
        mj.mj_resetDataKeyframe(m, d, kid)
    else:
        mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return used


def classify_scene_bodies(m: Any) -> dict[str, Any]:
    """Classify bodies purely from kinematic tree & actuators (zero name hardcoding)."""
    import mujoco as mj

    children: dict[int, list[int]] = {bi: [] for bi in range(m.nbody)}
    for bi in range(1, m.nbody):
        children[int(m.body_parentid[bi])].append(bi)

    def _subtree(root_b: int) -> set[int]:
        out: set[int] = set()
        stack = [root_b]
        while stack:
            cur = stack.pop()
            if cur in out:
                continue
            out.add(cur)
            stack.extend(children.get(cur, ()))
        return out

    actuated_jnts: set[int] = set()
    for ai in range(m.nu):
        trntype = int(m.actuator_trntype[ai])
        if trntype in (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_JOINTINPARENT)):
            jid = int(m.actuator_trnid[ai, 0])
            if 0 <= jid < m.njnt:
                actuated_jnts.add(jid)

    articulated_bodies: set[int] = set()
    actuated_bodies: set[int] = set()
    mount_ancestors: set[int] = set()
    free_roots: set[int] = set()
    for ji in range(m.njnt):
        jtype = int(m.jnt_type[ji])
        bi = int(m.jnt_bodyid[ji])
        if bi <= 0:
            continue
        if jtype == int(mj.mjtJoint.mjJNT_FREE):
            free_roots.add(bi)
        elif jtype in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_BALL)):
            articulated_bodies.add(bi)
            if ji in actuated_jnts:
                actuated_bodies.add(bi)
                parent = int(m.body_parentid[bi])
                if parent > 0:
                    mount_ancestors.add(parent)

    robot_bodies: set[int] = set(mount_ancestors)
    for rb in articulated_bodies:
        robot_bodies.update(_subtree(rb))

    floating_robot_roots: set[int] = set()
    for fb in list(free_roots):
        if _subtree(fb) & robot_bodies:
            floating_robot_roots.add(fb)
            robot_bodies.update(_subtree(fb))

    free_bodies: set[int] = set()
    object_free_roots: list[int] = []
    for fb in sorted(free_roots):
        if fb not in floating_robot_roots:
            object_free_roots.append(fb)
            free_bodies.update(_subtree(fb))

    static_bodies = {bi for bi in range(m.nbody) if bi not in robot_bodies and bi not in free_bodies}

    # Robot root(s): highest-level bodies inside robot_bodies whose parent is NOT in robot_bodies
    robot_roots = sorted(bi for bi in robot_bodies if int(m.body_parentid[bi]) not in robot_bodies)

    if floating_robot_roots and len(actuated_jnts) >= 12:
        family = "unitree_g1"
    elif len(articulated_bodies) >= 4:
        family = "single_arm"
    else:
        family = "unknown"

    return {
        "family": family,
        "robot_bodies": robot_bodies,
        "robot_roots": robot_roots,
        "floating_robot_roots": sorted(floating_robot_roots),
        "articulated_bodies": articulated_bodies,
        "actuated_bodies": actuated_bodies,
        "actuated_jnts": actuated_jnts,
        "free_bodies": free_bodies,
        "object_free_roots": object_free_roots,
        "static_bodies": static_bodies,
        "children": children,
    }


def geom_world_aabb(m: Any, d: Any, gi: int) -> tuple[Any, Any]:
    """Compute exact world-space AABB (lo, hi) for a MuJoCo geom."""
    import mujoco as mj
    import numpy as np

    t = int(m.geom_type[gi])
    pos = d.geom_xpos[gi]
    R = d.geom_xmat[gi].reshape(3, 3)
    sz = m.geom_size[gi]
    if t == int(mj.mjtGeom.mjGEOM_BOX):
        ext = np.abs(R) @ sz
        return (pos - ext).copy(), (pos + ext).copy()
    if t == int(mj.mjtGeom.mjGEOM_SPHERE):
        ext = np.full(3, float(sz[0]))
        return (pos - ext).copy(), (pos + ext).copy()
    if t == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        # Extent along world axis i is sqrt(sum_j (R[i,j] * sz[j])^2)
        ext = np.sqrt(np.sum((R * sz[None, :]) ** 2, axis=1))
        return (pos - ext).copy(), (pos + ext).copy()
    if t in (int(mj.mjtGeom.mjGEOM_CAPSULE), int(mj.mjtGeom.mjGEOM_CYLINDER)):
        rad, half = float(sz[0]), float(sz[1])
        axis = R[:, 2]
        if t == int(mj.mjtGeom.mjGEOM_CAPSULE):
            ext = np.abs(axis) * half + rad
        else:
            ext = np.abs(axis) * half + rad * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
        return (pos - ext).copy(), (pos + ext).copy()
    if t == int(mj.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[gi])
        if 0 <= mid < m.nmesh:
            va = int(m.mesh_vertadr[mid])
            vn = int(m.mesh_vertnum[mid])
            if vn > 0:
                verts = m.mesh_vert[va:va + vn] @ R.T + pos
                return verts.min(axis=0).copy(), verts.max(axis=0).copy()
    rb = float(m.geom_rbound[gi])
    return (pos - rb).copy(), (pos + rb).copy()


def is_colliding_geom(m: Any, gi: int) -> bool:
    return bool(int(m.geom_contype[gi]) != 0 or int(m.geom_conaffinity[gi]) != 0)


def detect_floor_z(m: Any, d: Any, static_bodies: set[int]) -> float:
    import mujoco as mj

    plane_zs: list[float] = []
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) not in static_bodies:
            continue
        if int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE):
            normal = d.geom_xmat[gi].reshape(3, 3)[:, 2]
            if abs(float(normal[2])) > 0.98:
                plane_zs.append(float(d.geom_xpos[gi, 2]))
    if plane_zs:
        return min(plane_zs)
    box_zs: list[float] = []
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) not in static_bodies:
            continue
        if int(m.geom_type[gi]) != int(mj.mjtGeom.mjGEOM_BOX):
            continue
        lo, hi = geom_world_aabb(m, d, gi)
        dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        if dx * dy >= 6.0 and float(hi[2]) <= 0.25:
            box_zs.append(float(hi[2]))
    return min(box_zs) if box_zs else 0.0


def body_subtree_aabb(m: Any, d: Any, body_id: int, children: dict[int, list[int]]) -> tuple[Any, Any] | None:
    import numpy as np

    stack = [body_id]
    los, his = [], []
    while stack:
        cur = stack.pop()
        for gi in range(int(m.body_geomadr[cur]), int(m.body_geomadr[cur]) + int(m.body_geomnum[cur])):
            lo, hi = geom_world_aabb(m, d, gi)
            los.append(lo)
            his.append(hi)
        stack.extend(children.get(cur, ()))
    if not los:
        return None
    return np.min(np.stack(los, axis=0), axis=0), np.max(np.stack(his, axis=0), axis=0)


def measure_robot_cad(m: Any, d: Any, cls: dict[str, Any], floor_z: float) -> dict[str, Any]:
    """Extract robot CAD heights, shoulder width, link radius, and distal hand_min_z from MjModel."""
    import mujoco as mj
    import numpy as np

    robot_bodies = cls["robot_bodies"]
    if not robot_bodies:
        return {
            "family": cls["family"],
            "base_z": None,
            "pelvis_z": None,
            "foot_min_z": None,
            "head_top_z": None,
            "cad_head_cam_z": None,
            "cad_shoulder_z": None,
            "cad_shoulder_width": None,
            "cad_arm_link_radius": None,
            "hand_min_z": None,
            "n_actuated_jnts": 0,
        }

    if cls["floating_robot_roots"]:
        root_b = cls["floating_robot_roots"][0]
    else:
        root_b = min(cls["robot_roots"], key=lambda b: float(d.xpos[b, 2]))
    base_z = float(d.xpos[root_b, 2])
    pelvis_z = base_z if cls["floating_robot_roots"] else None

    r_zmins, r_zmaxs = [], []
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in robot_bodies:
            lo, hi = geom_world_aabb(m, d, gi)
            r_zmins.append(float(lo[2]))
            r_zmaxs.append(float(hi[2]))
    foot_min_z = min(r_zmins) if r_zmins else None
    head_top_z = max(r_zmaxs) if r_zmaxs else None

    # Identify actuated-chain distal leaves for hand_min_z
    children = cls["children"]
    act_bodies = cls["actuated_bodies"] | cls["articulated_bodies"]

    def _has_act_desc(bi: int) -> bool:
        for ch in children.get(bi, ()):
            if ch in act_bodies or _has_act_desc(ch):
                return True
        return False

    distal_bodies = [bi for bi in act_bodies if not _has_act_desc(bi)]
    # Also include any non-articulated static child of a distal body (e.g., fixed gripper pad)
    hand_candidates: list[int] = []
    for db in distal_bodies:
        if cls["family"] == "unitree_g1":
            # Exclude feet/ankles close to floor
            if float(d.xpos[db, 2]) <= floor_z + 0.30:
                continue
        hand_candidates.append(db)
        stack = list(children.get(db, ()))
        while stack:
            cur = stack.pop()
            if cur in robot_bodies:
                hand_candidates.append(cur)
                stack.extend(children.get(cur, ()))

    hand_zmins: list[float] = []
    for bi in set(hand_candidates):
        for gi in range(int(m.body_geomadr[bi]), int(m.body_geomadr[bi]) + int(m.body_geomnum[bi])):
            # Prefer colliding geoms if available, skip huge stray visual bounds
            lo, hi = geom_world_aabb(m, d, gi)
            if float(np.max(hi - lo)) < 0.6:
                hand_zmins.append(float(lo[2]))
    hand_min_z = min(hand_zmins) if hand_zmins else None

    # CAD shoulder span & height + typical arm-link tube radius (purely geometric)
    cad_shoulder_z = None
    cad_shoulder_width = None
    cad_head_cam_z = None
    arm_radii: list[float] = []

    if cls["family"] == "unitree_g1":
        # Upper-body branching joints attached to torso (z near base_z + 0.20..0.38)
        shoulder_pts = []
        for ji in cls["actuated_jnts"]:
            anc = d.xanchor[ji]
            if base_z + 0.20 <= float(anc[2]) <= base_z + 0.38:
                # Lateral offset from pelvis in torso/root frame
                R_root = d.xmat[root_b].reshape(3, 3)
                rel = R_root.T @ (anc - d.xpos[root_b])
                if abs(float(rel[1])) >= 0.08 or abs(float(rel[0])) >= 0.08:
                    shoulder_pts.append(anc.copy())
        if len(shoulder_pts) >= 2:
            pts = np.stack(shoulder_pts, axis=0)
            cad_shoulder_z = float(np.median(pts[:, 2]))
            # Pairwise distance between left & right clusters (use 2 farthest points -> outer shoulder width)
            dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            # Median upper-arm lateral span (~0.30-0.40 m between shoulder_roll/elbow entries)
            cad_shoulder_width = float(np.max(dmat))

        # Standing head camera sits ~0.06 m below crown (or pelvis + 0.48 m when torso mesh is present)
        if head_top_z is not None:
            cad_head_cam_z = float(head_top_z - 0.07)
            # Guard against scenes where arms are raised straight above the head
            if cad_head_cam_z > base_z + 0.60:
                cad_head_cam_z = float(base_z + 0.48)
        else:
            cad_head_cam_z = float(base_z + 0.48)

    # Estimate typical arm-link cross-sectional radius from articulated bodies' mesh/geom extents
    for bi in cls["articulated_bodies"]:
        if cls["family"] == "unitree_g1" and float(d.xpos[bi, 2]) < base_z:
            continue
        for gi in range(int(m.body_geomadr[bi]), int(m.body_geomadr[bi]) + int(m.body_geomnum[bi])):
            t = int(m.geom_type[gi])
            if t == int(mj.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gi])
                if 0 <= mid < m.nmesh:
                    va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                    if vn > 10:
                        verts = m.mesh_vert[va:va + vn]
                        ext = np.sort(verts.max(axis=0) - verts.min(axis=0))
                        rad = 0.25 * float(ext[0] + ext[1])
                        if 0.025 <= rad <= 0.075 and float(ext[2]) >= 0.08:
                            arm_radii.append(rad)
            elif t in (int(mj.mjtGeom.mjGEOM_CYLINDER), int(mj.mjtGeom.mjGEOM_CAPSULE)):
                rad = float(m.geom_size[gi, 0])
                half = float(m.geom_size[gi, 1])
                if 0.025 <= rad <= 0.075 and half >= 0.04:
                    arm_radii.append(rad)
    cad_arm_link_radius = float(np.median(arm_radii)) if arm_radii else None

    return {
        "family": cls["family"],
        "base_body": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, root_b) or f"body_{root_b}",
        "base_z": round(base_z, 4),
        "pelvis_z": round(pelvis_z, 4) if pelvis_z is not None else None,
        "foot_min_z": round(foot_min_z, 4) if foot_min_z is not None else None,
        "head_top_z": round(head_top_z, 4) if head_top_z is not None else None,
        "cad_head_cam_z": round(cad_head_cam_z, 4) if cad_head_cam_z is not None else None,
        "cad_shoulder_z": round(cad_shoulder_z, 4) if cad_shoulder_z is not None else None,
        "cad_shoulder_width": round(cad_shoulder_width, 4) if cad_shoulder_width is not None else None,
        "cad_arm_link_radius": round(cad_arm_link_radius, 4) if cad_arm_link_radius is not None else None,
        "hand_min_z": round(hand_min_z, 4) if hand_min_z is not None else None,
        "n_actuated_jnts": int(len(cls["actuated_jnts"])),
    }


def detect_primary_support(
    m: Any,
    d: Any,
    cls: dict[str, Any],
    floor_z: float,
    seg_gids: Any | None = None,
) -> dict[str, Any]:
    """Detect primary horizontal support surface cluster purely from geometry, objects, & visibility."""
    import mujoco as mj
    import numpy as np

    static_bodies = cls["static_bodies"]
    children = cls["children"]

    # Free-joint movable object AABBs
    free_objs: list[dict[str, Any]] = []
    for fb in cls["object_free_roots"]:
        ab = body_subtree_aabb(m, d, fb, children)
        if ab is None:
            continue
        lo, hi = ab
        free_objs.append({
            "body_id": fb,
            "name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, fb) or f"body_{fb}",
            "lo": lo,
            "hi": hi,
            "cx": 0.5 * float(lo[0] + hi[0]),
            "cy": 0.5 * float(lo[1] + hi[1]),
            "z_min": float(lo[2]),
            "z_max": float(hi[2]),
        })

    # Per-geom visibility fraction from segmentation mask (if available)
    vis_frac: dict[int, float] = {}
    if seg_gids is not None:
        tot = float(seg_gids.size)
        ug, cnts = np.unique(seg_gids[seg_gids >= 0], return_counts=True)
        for g_raw, c_raw in zip(ug, cnts):
            vis_frac[int(g_raw)] = float(c_raw) / max(tot, 1.0)

    # Candidate horizontal static geoms (exclude planes, walls, ceilings, tiny strips)
    cands: list[dict[str, Any]] = []
    for gi in range(m.ngeom):
        bi = int(m.geom_bodyid[gi])
        if bi not in static_bodies:
            continue
        gt = int(m.geom_type[gi])
        if gt == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        lo, hi = geom_world_aabb(m, d, gi)
        dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
        area = dx * dy
        z_top = float(hi[2])
        z_bot = float(lo[2])
        if dx < 0.25 or dy < 0.25 or area < 0.10:
            continue
        if dx > 4.2 or dy > 4.2 or area > 10.0:
            continue
        if z_top < floor_z + 0.18 or z_top > floor_z + 1.45:
            continue
        # Exclude tall thin walls / vertical panels
        if dz > 1.05 or (dz > 0.50 and dz > 1.15 * min(dx, dy)):
            continue
        # For boxes, require a nearly horizontal top face (normal Z > 0.92)
        if gt == int(mj.mjtGeom.mjGEOM_BOX):
            R = d.geom_xmat[gi].reshape(3, 3)
            if float(np.max(np.abs(R[2, :]))) < 0.92:
                continue
        cands.append({
            "gid": gi,
            "name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gi) or f"geom_{gi}",
            "body_id": bi,
            "body_name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bi) or f"body_{bi}",
            "lo": lo,
            "hi": hi,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "area": area,
            "z_top": z_top,
            "z_bot": z_bot,
            "colliding": is_colliding_geom(m, gi),
            "vis": vis_frac.get(gi, 0.0),
        })

    if not cands:
        return {"found": False}

    # Filter out geoms strictly buried underneath a larger/matching higher slab
    def _is_buried(c: dict[str, Any]) -> bool:
        for o in cands:
            if o["gid"] == c["gid"]:
                continue
            if o["z_top"] <= c["z_top"] + 0.008:
                continue
            if o["z_bot"] > c["z_top"] + 0.02:
                continue
            ox = max(0.0, min(float(c["hi"][0]), float(o["hi"][0])) - max(float(c["lo"][0]), float(o["lo"][0])))
            oy = max(0.0, min(float(c["hi"][1]), float(o["hi"][1])) - max(float(c["lo"][1]), float(o["lo"][1])))
            if ox * oy >= 0.70 * c["area"]:
                return True
        return False

    # Keep buried colliding slabs only when they back a thin non-colliding top visual sheet/mat
    top_cands = [c for c in cands if (not _is_buried(c)) or (c["vis"] >= 0.03)]
    if not top_cands:
        top_cands = cands

    # Connected-component clustering: co-planar (|dz_top| <= 0.035) and XY gap <= 0.12 m
    n = len(top_cands)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _xy_gap(a: dict[str, Any], b: dict[str, Any]) -> float:
        gx = max(0.0, max(float(a["lo"][0]) - float(b["hi"][0]), float(b["lo"][0]) - float(a["hi"][0])))
        gy = max(0.0, max(float(a["lo"][1]) - float(b["hi"][1]), float(b["lo"][1]) - float(a["hi"][1])))
        return math.hypot(gx, gy)

    for i in range(n):
        for j in range(i + 1, n):
            if abs(top_cands[i]["z_top"] - top_cands[j]["z_top"]) <= 0.035 and _xy_gap(top_cands[i], top_cands[j]) <= 0.12:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    clusters: dict[int, list[dict[str, Any]]] = {}
    for i in range(n):
        clusters.setdefault(_find(i), []).append(top_cands[i])

    # Score clusters: visibility + supported free objects + colliding presence + reasonable size
    best_cluster: list[dict[str, Any]] | None = None
    best_score = -1e9
    best_meta: dict[str, Any] = {}
    for members in clusters.values():
        x_lo = min(float(c["lo"][0]) for c in members)
        x_hi = max(float(c["hi"][0]) for c in members)
        y_lo = min(float(c["lo"][1]) for c in members)
        y_hi = max(float(c["hi"][1]) for c in members)
        # Prefer colliding slabs for slab z_top; fall back to area-weighted max if visual-only
        col_members = [c for c in members if c["colliding"]]
        ref_members = col_members if col_members else members
        # Exclude thin mats (dz <= 0.015) from slab thickness while recording top working height
        z_top_work = max(float(c["z_top"]) for c in ref_members)
        thick = [c for c in ref_members if c["dz"] > 0.015]
        z_bot_slab = min(float(c["z_bot"]) for c in (thick if thick else ref_members))
        vis_sum = sum(float(c["vis"]) for c in members)

        supported = []
        for fo in free_objs:
            if (x_lo - 0.05 <= fo["cx"] <= x_hi + 0.05) and (y_lo - 0.05 <= fo["cy"] <= y_hi + 0.05):
                if z_top_work - 0.05 <= fo["z_min"] <= z_top_work + 0.12:
                    supported.append(fo)

        area_u = (x_hi - x_lo) * (y_hi - y_lo)
        score = (
            18.0 * vis_sum
            + 2.5 * len(supported)
            + (1.5 if col_members else 0.0)
            + 0.4 * min(area_u, 2.0)
        )
        # Mild preference for surfaces in standard reach distance of robot
        if score > best_score:
            best_score = score
            best_cluster = members
            best_meta = {
                "x_lo": x_lo, "x_hi": x_hi, "y_lo": y_lo, "y_hi": y_hi,
                "z_top": z_top_work, "z_bot": z_bot_slab,
                "vis_sum": vis_sum, "supported": supported,
            }

    assert best_cluster is not None
    # Also attach any thin non-colliding visual sheet/mat sitting flush on top of the cluster
    # (for accurate segmentation mask coverage when matching DA2 depth)
    member_gids = {c["gid"] for c in best_cluster}
    for c in cands:
        if c["gid"] in member_gids:
            continue
        if abs(c["z_top"] - best_meta["z_top"]) <= 0.025 and (
            c["lo"][0] >= best_meta["x_lo"] - 0.04 and c["hi"][0] <= best_meta["x_hi"] + 0.04
            and c["lo"][1] >= best_meta["y_lo"] - 0.04 and c["hi"][1] <= best_meta["y_hi"] + 0.04
        ):
            best_cluster.append(c)
            member_gids.add(c["gid"])

    dx_u = best_meta["x_hi"] - best_meta["x_lo"]
    dy_u = best_meta["y_hi"] - best_meta["y_lo"]
    slab_th = float(best_meta["z_top"]) - float(best_meta["z_bot"])
    return {
        "found": True,
        "table_z": round(float(best_meta["z_top"]), 4),
        "slab_z_bot": round(float(best_meta["z_bot"]), 4),
        "slab_thickness_m": round(slab_th, 4),
        "table_h_above_floor_m": round(float(best_meta["z_top"]) - floor_z, 4),
        "table_width": round(float(max(dx_u, dy_u)), 4),
        "table_depth": round(float(min(dx_u, dy_u)), 4),
        "table_area_m2": round(float(dx_u * dy_u), 4),
        "table_dx": round(float(dx_u), 4),
        "table_dy": round(float(dy_u), 4),
        "bbox": [
            round(float(best_meta["x_lo"]), 4),
            round(float(best_meta["y_lo"]), 4),
            round(float(best_meta["z_bot"]), 4),
            round(float(best_meta["x_hi"]), 4),
            round(float(best_meta["y_hi"]), 4),
            round(float(best_meta["z_top"]), 4),
        ],
        "geom_ids": sorted(member_gids),
        "geom_names": [c["name"] for c in sorted(best_cluster, key=lambda x: -x["area"])],
        "body_ids": sorted({c["body_id"] for c in best_cluster}),
        "vis_frac": round(float(sum(c["vis"] for c in best_cluster)), 4),
        "n_free_objects": len(best_meta["supported"]),
        "free_object_names": [fo["name"] for fo in best_meta["supported"]],
        "score": round(float(best_score), 3),
    }


# ---------------------------------------------------------------------------
# RANSAC plane fitting & metric height estimation
# ---------------------------------------------------------------------------
def _ransac_plane(pts: Any, thr: float = 0.03, iters: int = 250, seed: int = 0) -> tuple[Any, Any, float]:
    """Fit 3D plane n . x + d = 0 (||n||=1) via deterministic RANSAC + SVD refinement."""
    import numpy as np

    n_pts = len(pts)
    if n_pts < 20:
        return None, np.zeros(n_pts, dtype=bool), 0.0
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_cnt = 0
    # Subsample for fast trial scoring if huge
    sub_idx = np.linspace(0, n_pts - 1, min(n_pts, 4000), dtype=int)
    pts_s = pts[sub_idx]
    ns = len(pts_s)

    for _ in range(iters):
        tri = rng.choice(ns, size=3, replace=False)
        p0, p1, p2 = pts_s[tri[0]], pts_s[tri[1]], pts_s[tri[2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-6:
            continue
        nrm = nrm / ln
        dist = np.abs((pts_s - p0) @ nrm)
        cnt = int(np.sum(dist <= thr))
        if cnt > best_cnt:
            best_cnt = cnt
            best_p0 = p0
            best_n = nrm

    if best_cnt < 10:
        return None, np.zeros(n_pts, dtype=bool), 0.0

    # Refine normal via SVD on full-set inliers
    dist_all = np.abs((pts - best_p0) @ best_n)
    inliers = dist_all <= thr
    if int(inliers.sum()) >= 10:
        pin = pts[inliers]
        mu = pin.mean(axis=0)
        _, _, vt = np.linalg.svd(pin - mu, full_matrices=False)
        n_ref = vt[-1]
        n_ref = n_ref / max(float(np.linalg.norm(n_ref)), 1e-9)
        dist_all = np.abs((pts - mu) @ n_ref)
        inliers = dist_all <= thr
        best_n = n_ref
    mad = float(np.median(dist_all[inliers])) if inliers.any() else 0.0
    return best_n, inliers, mad


def estimate_metric_table_height(
    depth_da2: Any,
    depth_sim: Any,
    seg_gids: Any,
    seg_types: Any,
    robot_mask_real: Any | None,
    support: dict[str, Any],
    robot_cad: dict[str, Any],
    robot_gids: set[int],
    floor_gids: set[int],
    floor_z: float,
    cam_pos: Any,
    cam_R: Any,
    cam_fovy: float,
) -> dict[str, Any]:
    """Compute DA2-raw, floor-ratio, and robot-CAD anchored metric table_z estimates."""
    import cv2
    import mujoco as mj
    import numpy as np

    h, w = seg_gids.shape[:2]
    da2 = depth_da2.astype(np.float64)
    if da2.shape != (h, w):
        da2 = cv2.resize(da2, (w, h), interpolation=cv2.INTER_LINEAR)

    if robot_mask_real is not None:
        rmask = robot_mask_real > 127
        if rmask.shape != (h, w):
            rmask = cv2.resize(rmask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        rmask = np.zeros((h, w), dtype=bool)

    is_geom = seg_types == int(mj.mjtObj.mjOBJ_GEOM)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    f = (h * 0.5) / math.tan(math.radians(cam_fovy) * 0.5)

    def _backproject(ys: Any, xs: Any, z_arr: Any) -> Any:
        z = z_arr[ys, xs]
        return np.stack([(xs - cx) * z / f, (cy - ys) * z / f, -z], axis=1)

    # Support-surface mask (erode 3 px, exclude real robot mask, exclude extreme depth outliers)
    if not support.get("found"):
        return {"ok": False, "reason": "no_support_found"}
    supp_gids = set(support["geom_ids"])
    supp_mask = is_geom & np.isin(seg_gids, list(supp_gids))
    ker = np.ones((5, 5), np.uint8)
    supp_eroded = cv2.erode(supp_mask.astype(np.uint8), ker) > 0
    if int(supp_eroded.sum()) < 200:
        supp_eroded = supp_mask
    # Exclude dilated real-robot mask to avoid boundary depth bleeding
    rmask_dil = cv2.dilate(rmask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 if rmask.any() else rmask
    clean_supp = supp_eroded & (~rmask_dil) & np.isfinite(da2) & (da2 > 0.08) & (da2 < 12.0)
    if int(clean_supp.sum()) < 150:
        clean_supp = supp_eroded & np.isfinite(da2) & (da2 > 0.08) & (da2 < 12.0)

    ys, xs = np.nonzero(clean_supp)
    if len(xs) < 60:
        return {"ok": False, "reason": "too_few_support_pixels", "n_px": int(len(xs))}

    pc_supp = _backproject(ys, xs, da2)
    pw_supp_rel = pc_supp @ cam_R.T  # world-frame vector from cam_pos to point (at s=1)

    # RANSAC plane fit on tabletop in camera-relative world frame
    nrm, inliers, mad_m = _ransac_plane(pw_supp_rel, thr=0.035, iters=250, seed=42)
    if nrm is None or int(inliers.sum()) < 40:
        return {"ok": False, "reason": "plane_fit_failed", "n_px": int(len(xs))}
    if nrm[2] < 0:
        nrm = -nrm
    tilt_err_deg = math.degrees(math.acos(float(np.clip(nrm[2], -1.0, 1.0))))
    inlier_ratio = float(inliers.mean())
    in_pts = pw_supp_rel[inliers]
    drop_da2 = float(-np.median(in_pts[:, 2]))  # vertical drop from cam_pos to table (m)
    da2_depth_med = float(np.median(da2[ys[inliers], xs[inliers]]))
    sim_depth_med = float(np.median(depth_sim[ys[inliers], xs[inliers]])) if depth_sim is not None else None

    cam_z = float(cam_pos[2])
    table_z = float(support["table_z"])
    drop_sim = cam_z - table_z
    est_da2_cam_z = cam_z - drop_da2

    cad_head_cam_z = robot_cad.get("cad_head_cam_z")
    is_g1 = robot_cad.get("family") == "unitree_g1" and cad_head_cam_z is not None
    cam_elev = (cam_z - float(cad_head_cam_z)) if is_g1 else None
    cam_elevated = bool(is_g1 and cam_elev is not None and abs(cam_elev) > 0.15)
    est_da2_cad_head_z = (float(cad_head_cam_z) - drop_da2) if is_g1 else None

    # Anchor 1: Floor drop ratio (scale-invariant)
    s_floor = None
    est_floor_ratio_z = None
    drop_floor_da2 = None
    floor_px = 0
    floor_da2_depth_med = None
    floor_sim_depth_med = None
    if floor_gids:
        fl_mask = is_geom & np.isin(seg_gids, list(floor_gids)) & (~rmask_dil) & np.isfinite(da2) & (da2 > 0.2) & (da2 < 12.0)
        floor_px = int(fl_mask.sum())
        if depth_sim is not None and floor_px > 0:
            fl_valid = fl_mask & np.isfinite(depth_sim) & (depth_sim > 0.2) & (depth_sim < 12.0)
            if int(fl_valid.sum()) >= 50:
                floor_da2_depth_med = float(np.median(da2[fl_valid]))
                floor_sim_depth_med = float(np.median(depth_sim[fl_valid]))
        if floor_px >= max(150, int(0.008 * h * w)):
            fys, fxs = np.nonzero(fl_mask)
            f_rel = _backproject(fys, fxs, da2) @ cam_R.T
            # Robust median vertical drop to floor
            df = float(-np.median(f_rel[:, 2]))
            if df > drop_da2 + 0.08:
                drop_floor_da2 = df
                s_fl = (cam_z - floor_z) / df
                if 0.45 <= s_fl <= 2.20:
                    s_floor = float(s_fl)
                    est_floor_ratio_z = float(floor_z + (cam_z - floor_z) * (1.0 - drop_da2 / df))

    # Anchor 2a: Sim-robot vs real-robot overlap depth ratio
    s_overlap = None
    s_overlap_raw = None
    overlap_px = 0
    overlap_iou = 0.0
    overlap_iqr = None
    robot_da2_depth_med = None
    robot_sim_depth_med = None
    if robot_gids and rmask.any() and depth_sim is not None:
        sim_rmask = is_geom & np.isin(seg_gids, list(robot_gids))
        inter = sim_rmask & rmask & np.isfinite(da2) & (da2 > 0.1) & (da2 < 6.0) & (depth_sim > 0.1) & (depth_sim < 6.0)
        union = sim_rmask | rmask
        overlap_px = int(inter.sum())
        overlap_iou = float(overlap_px) / max(float(union.sum()), 1.0)
        if overlap_px >= 150 and overlap_iou >= 0.05:
            r_da2_vals = da2[inter]
            r_sim_vals = depth_sim[inter]
            robot_da2_depth_med = float(np.median(r_da2_vals))
            robot_sim_depth_med = float(np.median(r_sim_vals))
            ratios_raw = r_sim_vals / r_da2_vals
            ratios_raw = ratios_raw[np.isfinite(ratios_raw) & (ratios_raw > 0.05) & (ratios_raw < 10.0)]
            if len(ratios_raw) >= 100:
                s_overlap_raw = float(np.median(ratios_raw))
            ratios = r_sim_vals / r_da2_vals
            ratios = ratios[np.isfinite(ratios) & (ratios > 0.3) & (ratios < 3.0)]
            if len(ratios) >= 100:
                q25, q50, q75 = np.percentile(ratios, [25, 50, 75])
                overlap_iqr = float((q75 - q25) / max(q50, 1e-6))
                if 0.45 <= q50 <= 2.20 and overlap_iqr <= 0.45:
                    s_overlap = float(q50)

    # Anchor 2d: 2-point affine DA2 fit Z_true = a * Z_da2 + b via (robot_overlap, floor).
    # Compensates for DA2-Metric-Indoor's systematic close-range additive offset (+0.4 to +1.0 m).
    est_da2_affine_z = None
    affine_a = None
    affine_b = None
    affine_depth_span_m = None
    affine_reject_reason = None
    pw_aff_rel_saved = None
    if (
        robot_da2_depth_med is not None
        and robot_sim_depth_med is not None
        and floor_da2_depth_med is not None
        and floor_sim_depth_med is not None
        and overlap_px >= 300
        and floor_px >= 200
    ):
        d_span = float(floor_da2_depth_med - robot_da2_depth_med)
        affine_depth_span_m = d_span
        if d_span < 0.55:
            affine_reject_reason = f"depth_span_lt_0.55m({d_span:.3f})"
        elif drop_floor_da2 is None or drop_floor_da2 <= drop_da2 + 0.08:
            affine_reject_reason = "floor_not_below_table_in_da2"
        elif floor_da2_depth_med < da2_depth_med + 0.40:
            affine_reject_reason = f"floor_table_da2_gap_lt_0.40m({floor_da2_depth_med - da2_depth_med:.3f})"
        elif (
            sim_depth_med is not None
            and floor_sim_depth_med > sim_depth_med + 0.25
            and (floor_da2_depth_med - da2_depth_med) < 0.50 * (floor_sim_depth_med - sim_depth_med)
        ):
            affine_reject_reason = "floor_occluded_ratio_lt_0.50"
        else:
            a_fit = float((floor_sim_depth_med - robot_sim_depth_med) / d_span)
            b_fit = float(robot_sim_depth_med - a_fit * robot_da2_depth_med)
            affine_a = a_fit
            affine_b = b_fit
            if not (0.50 <= a_fit <= 1.65):
                affine_reject_reason = f"slope_out_of_range({a_fit:.3f})"
            elif not (-1.50 <= b_fit <= 0.60):
                affine_reject_reason = f"intercept_out_of_range({b_fit:.3f})"
            else:
                iy, ix = ys[inliers], xs[inliers]
                z_aff = a_fit * da2[iy, ix] + b_fit
                valid_aff = np.isfinite(z_aff) & (z_aff > 0.15) & (z_aff < 12.0)
                if int(valid_aff.sum()) >= 40:
                    ix_v, iy_v, zv = ix[valid_aff], iy[valid_aff], z_aff[valid_aff]
                    pc_aff = np.stack([(ix_v - cx) * zv / f, (cy - iy_v) * zv / f, -zv], axis=1)
                    pw_aff_rel = pc_aff @ cam_R.T
                    pw_aff_rel_saved = pw_aff_rel
                    est_da2_affine_z = float(cam_z + np.median(pw_aff_rel[:, 2]))
                else:
                    affine_reject_reason = "too_few_positive_affine_table_px"
    else:
        affine_reject_reason = "missing_robot_or_floor_anchor"

    # Anchor 2b: Apparent robot arm-link radius (distance transform ridge vs CAD radius)
    s_width = None
    cad_rad = robot_cad.get("cad_arm_link_radius")
    if cad_rad is not None and rmask.any() and int(rmask.sum()) >= 400:
        dt = cv2.distanceTransform(rmask.astype(np.uint8), cv2.DIST_L2, 5)
        # Local maxima on 5x5 neighborhood = medial-axis ridge of robot arm links
        dil_dt = cv2.dilate(dt, np.ones((5, 5), np.uint8))
        border = np.zeros_like(rmask)
        bpad = max(8, min(h, w) // 25)
        border[bpad:-bpad, bpad:-bpad] = True
        ridge = rmask & border & (dt == dil_dt) & (dt >= 5.0) & (dt <= 0.12 * min(h, w)) & np.isfinite(da2) & (da2 > 0.12) & (da2 < 5.0)
        if int(ridge.sum()) >= 15:
            rys, rxs = np.nonzero(ridge)
            r_da2 = dt[rys, rxs] * da2[rys, rxs] / f
            sw_vals = float(cad_rad) / np.maximum(r_da2, 1e-4)
            sw_vals = sw_vals[(sw_vals > 0.40) & (sw_vals < 2.50)]
            if len(sw_vals) >= 10:
                q25, q50, q75 = np.percentile(sw_vals, [25, 50, 75])
                if (q75 - q25) / max(q50, 1e-6) <= 0.65:
                    s_width = float(q50)

    # Anchor 2c: Bilateral G1 shoulder/upper-arm span (left & right arm connected components)
    s_span = None
    cad_sw = robot_cad.get("cad_shoulder_width")
    if is_g1 and cad_sw is not None and rmask.any():
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(rmask.astype(np.uint8), connectivity=8)
        left_pts, right_pts = [], []
        for ci in range(1, n_cc):
            area_c = int(stats[ci, cv2.CC_STAT_AREA])
            if area_c < int(0.008 * h * w):
                continue
            cys, cxs = np.nonzero(cc_labels == ci)
            # Keep lower-most 25% of pixels (closest to camera / shoulder entry)
            y_cut = float(np.percentile(cys, 75))
            prox = cys >= y_cut
            cx_m = float(cxs[prox].mean())
            pts_c = _backproject(cys[prox], cxs[prox], da2)
            med_c = np.median(pts_c, axis=0)
            if cx_m < 0.45 * w:
                left_pts.append((area_c, med_c))
            elif cx_m > 0.55 * w:
                right_pts.append((area_c, med_c))
        if left_pts and right_pts:
            p_l = max(left_pts, key=lambda t: t[0])[1]
            p_r = max(right_pts, key=lambda t: t[0])[1]
            span_da2 = float(np.linalg.norm(p_r - p_l))
            # Proximal visible arm entry in G1 ego views is typically ~1.15-1.35x shoulder_pitch width (~0.38-0.46 m)
            if 0.15 <= span_da2 <= 1.20:
                sp = float(cad_sw) / span_da2
                if 0.45 <= sp <= 2.20:
                    s_span = float(sp)

    # Combine strictly corresponded geometric scale anchors (overlap depth ratio + visible floor ratio
    # + mild prior 1.0 on DA2-Metric native scale). Heuristic s_width / s_span and est_cad_head_z are
    # recorded separately as diagnostics ONLY (never mixed into the primary metric estimate).
    cad_anchors: list[tuple[str, float, float]] = []
    if s_overlap is not None:
        iqr_val = overlap_iqr if overlap_iqr is not None else 1.0
        w_ov = 3.0 if (overlap_px >= 400 and iqr_val <= 0.25) else 1.5
        cad_anchors.append(("overlap", s_overlap, w_ov))
    if s_floor is not None and floor_px >= int(0.02 * h * w):
        cad_anchors.append(("floor", s_floor, 1.5))

    if cad_anchors:
        vals = np.array([a[1] for a in cad_anchors] + [1.0], dtype=np.float64)
        wts = np.array([a[2] for a in cad_anchors] + [1.0], dtype=np.float64)
        order = np.argsort(vals)
        cdf = np.cumsum(wts[order]) / np.sum(wts)
        s_cad = float(vals[order][np.searchsorted(cdf, 0.5)])
        s_cad = float(np.clip(s_cad, 0.55, 1.85))
    else:
        s_cad = 1.0

    est_cad_cam_z = float(cam_z - s_cad * drop_da2)
    est_cad_head_z = float(float(cad_head_cam_z) - s_cad * drop_da2) if is_g1 else None

    # Primary consensus strictly uses scene cam_z and corresponded anchors (no hardcoded robot-height offset).
    # When 2-point affine DA2 (robot_overlap + floor) succeeds, prefer it because DA2-Metric-Indoor exhibits
    # a systematic close-range additive offset (+0.4 to +1.0 m) on tabletop distances < 1.0 m.
    if est_da2_affine_z is not None:
        est_consensus_raw = est_da2_affine_z
        consensus_mode = "da2_affine_robot_floor"
    else:
        est_consensus_raw = est_cad_cam_z
        consensus_mode = "cad_overlap_floor_anchored" if cad_anchors else "da2_metric_native"
    est_consensus = float(np.clip(est_consensus_raw, floor_z + 0.15, floor_z + 1.40))

    # Inter-estimator spread & overall confidence score in [0, 1]
    est_list = [est_cad_cam_z]
    if est_da2_affine_z is not None:
        est_list.append(est_da2_affine_z)
    if est_floor_ratio_z is not None:
        est_list.append(est_floor_ratio_z)
    if est_da2_affine_z is None and est_floor_ratio_z is None:
        est_list.append(est_da2_cam_z)
    if est_da2_cad_head_z is not None and not cam_elevated and est_da2_affine_z is None:
        est_list.append(est_da2_cad_head_z)
    spread_m = float(np.std(est_list)) if len(est_list) >= 2 else 0.0

    pelvis_z = robot_cad.get("pelvis_z")
    cad_work_z_diag = round(float(pelvis_z) - 0.04, 4) if (robot_cad.get("family") == "unitree_g1" and pelvis_z is not None) else None

    c_px = min(1.0, float(inliers.sum()) / 1200.0)
    c_in = float(np.clip((inlier_ratio - 0.35) / 0.45, 0.0, 1.0))
    c_tilt = float(np.clip(1.0 - max(0.0, tilt_err_deg - 6.0) / 28.0, 0.0, 1.0))
    n_eff_anchors = len(cad_anchors) + (2 if est_da2_affine_z is not None else 0)
    c_anch = min(1.0, 0.30 + 0.25 * n_eff_anchors)
    c_spr = float(np.clip(1.0 - spread_m / 0.22, 0.20, 1.0))
    confidence = float(c_px * (0.25 * c_in + 0.25 * c_tilt + 0.30 * c_anch + 0.20 * c_spr))
    if cam_elevated:
        confidence *= 0.70

    # Estimated visible metric tabletop XY footprint (5th-95th percentile).
    # Use full affine-reconstructed points (including intercept b) when affine fit succeeded.
    in_scaled = pw_aff_rel_saved if pw_aff_rel_saved is not None else (in_pts * s_cad)
    est_dx = float(np.percentile(in_scaled[:, 0], 95) - np.percentile(in_scaled[:, 0], 5))
    est_dy = float(np.percentile(in_scaled[:, 1], 95) - np.percentile(in_scaled[:, 1], 5))

    return {
        "ok": True,
        "consensus_mode": consensus_mode,
        "est_metric_table_z": round(est_consensus, 4),
        "est_metric_table_z_unclamped": round(est_consensus_raw, 4),
        "delta_z_m": round(est_consensus - table_z, 4),
        "est_da2_affine_z": round(est_da2_affine_z, 4) if est_da2_affine_z is not None else None,
        "delta_z_affine_m": round(est_da2_affine_z - table_z, 4) if est_da2_affine_z is not None else None,
        "affine_a": round(affine_a, 4) if affine_a is not None else None,
        "affine_b": round(affine_b, 4) if affine_b is not None else None,
        "affine_depth_span_m": round(affine_depth_span_m, 4) if affine_depth_span_m is not None else None,
        "affine_reject_reason": affine_reject_reason,
        "est_da2_cam_z": round(est_da2_cam_z, 4),
        "est_da2_cad_head_z": round(est_da2_cad_head_z, 4) if est_da2_cad_head_z is not None else None,
        "est_floor_ratio_z": round(est_floor_ratio_z, 4) if est_floor_ratio_z is not None else None,
        "delta_z_floor_ratio_m": round(est_floor_ratio_z - table_z, 4) if est_floor_ratio_z is not None else None,
        "est_cad_cam_z": round(est_cad_cam_z, 4),
        "est_cad_head_z": round(est_cad_head_z, 4) if est_cad_head_z is not None else None,
        "cad_work_z_diag": cad_work_z_diag,
        "delta_z_cad_work_diag_m": round(cad_work_z_diag - table_z, 4) if cad_work_z_diag is not None else None,
        "s_cad": round(s_cad, 4),
        "anchors": {
            "s_overlap": round(s_overlap, 4) if s_overlap is not None else None,
            "s_overlap_raw": round(s_overlap_raw, 4) if s_overlap_raw is not None else None,
            "overlap_px": overlap_px,
            "overlap_iou": round(overlap_iou, 4),
            "overlap_iqr": round(overlap_iqr, 4) if overlap_iqr is not None else None,
            "robot_da2_depth_med_m": round(robot_da2_depth_med, 4) if robot_da2_depth_med is not None else None,
            "robot_sim_depth_med_m": round(robot_sim_depth_med, 4) if robot_sim_depth_med is not None else None,
            "floor_da2_depth_med_m": round(floor_da2_depth_med, 4) if floor_da2_depth_med is not None else None,
            "floor_sim_depth_med_m": round(floor_sim_depth_med, 4) if floor_sim_depth_med is not None else None,
            "s_width": round(s_width, 4) if s_width is not None else None,
            "s_span": round(s_span, 4) if s_span is not None else None,
            "s_floor": round(s_floor, 4) if s_floor is not None else None,
            "floor_px": floor_px,
        },
        "drop_sim_m": round(drop_sim, 4),
        "drop_da2_m": round(drop_da2, 4),
        "drop_floor_da2_m": round(drop_floor_da2, 4) if drop_floor_da2 is not None else None,
        "da2_depth_med_m": round(da2_depth_med, 4),
        "sim_depth_med_m": round(sim_depth_med, 4) if sim_depth_med is not None else None,
        "plane_px_clean": int(len(xs)),
        "plane_inlier_count": int(inliers.sum()),
        "plane_inlier_ratio": round(inlier_ratio, 4),
        "plane_tilt_err_deg": round(tilt_err_deg, 2),
        "plane_residual_mad_m": round(mad_m, 4),
        "inter_estimator_std_m": round(spread_m, 4),
        "real_robot_cov": round(float(rmask.mean()), 4),
        "est_vis_width_m": round(max(est_dx, est_dy), 3),
        "est_vis_depth_m": round(min(est_dx, est_dy), 3),
        "confidence": round(confidence, 3),
        "cam_elevated_above_g1": cam_elevated,
        "cam_elev_diff_m": round(cam_elev, 4) if cam_elev is not None else None,
    }


def _select_main_cam(m: Any) -> tuple[int, str | None]:
    import mujoco as mj

    names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    for pref in ("main_cam", "source", "front_cam"):
        if pref in names:
            cid = names.index(pref)
            return cid, pref
    if m.ncam > 0:
        return 0, (names[0] or "cam_0")
    return -1, None


def audit_single_scene(
    name: str,
    group: str,
    scene_xml: Path,
    video: Path | None = None,
    keyframe: str | None = None,
    depth_npy: Path | None = None,
    robot_mask_png: Path | None = None,
    render_max_dim: int = 384,
) -> dict[str, Any]:
    """Read-only metric height audit for one scene XML (optionally with DA2 depth & SAM3 robot mask)."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import cv2
    import mujoco as mj
    import numpy as np

    cv2.setNumThreads(1)
    t0 = time.monotonic()
    scene_xml = Path(scene_xml)
    if not scene_xml.is_file():
        return {"name": name, "group": group, "ok": False, "error": f"missing_xml:{scene_xml}"}

    try:
        m = mj.MjModel.from_xml_path(str(scene_xml))
        d = mj.MjData(m)
        kf_used = reset_to_keyframe(m, d, keyframe)
        cls = classify_scene_bodies(m)
        floor_z = detect_floor_z(m, d, cls["static_bodies"])
        robot_cad = measure_robot_cad(m, d, cls, floor_z)
        cid, cam_name = _select_main_cam(m)

        real_wh = None
        if video is not None and Path(video).is_file():
            cap = cv2.VideoCapture(str(video))
            ok_v, fr = cap.read()
            cap.release()
            if ok_v and fr is not None:
                real_wh = [int(fr.shape[1]), int(fr.shape[0])]

        if real_wh is not None:
            sc = min(1.0, float(render_max_dim) / float(max(real_wh)))
            rw = max(64, int(round(real_wh[0] * sc)) // 2 * 2)
            rh = max(64, int(round(real_wh[1] * sc)) // 2 * 2)
        elif cid >= 0 and hasattr(m, "cam_resolution") and np.all(m.cam_resolution[cid] > 0):
            cr = m.cam_resolution[cid]
            sc = min(1.0, float(render_max_dim) / float(max(int(cr[0]), int(cr[1]))))
            rw = max(64, int(round(int(cr[0]) * sc)) // 2 * 2)
            rh = max(64, int(round(int(cr[1]) * sc)) // 2 * 2)
        else:
            rw, rh = 320, 240

        seg_gids = None
        seg_types = None
        depth_sim = None
        all_cam_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) or f"cam_{i}" for i in range(m.ncam)]
        cam_info: dict[str, Any] = {"name": cam_name, "all_cameras": all_cam_names}
        if cid >= 0:
            cam_pos = d.cam_xpos[cid].copy()
            cam_R = d.cam_xmat[cid].reshape(3, 3).copy()
            cam_fovy = float(m.cam_fovy[cid])
            fwd = -cam_R[:, 2]
            pitch_deg = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
            cam_info.update({
                "pos": [round(float(x), 4) for x in cam_pos],
                "z": round(float(cam_pos[2]), 4),
                "fovy": round(cam_fovy, 2),
                "pitch_deg": round(pitch_deg, 2),
                "body": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[cid])) or "world",
            })
            # Disable shadows/MSAA solely for fast depth/segmentation capture
            m.vis.quality.shadowsize = 0
            m.vis.quality.offsamples = 0
            m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), rw)
            m.vis.global_.offheight = max(int(m.vis.global_.offheight), rh)
            with mj.Renderer(m, height=rh, width=rw) as r:
                r.enable_segmentation_rendering()
                r.update_scene(d, camera=cam_name)
                seg = r.render().copy()
                r.disable_segmentation_rendering()
                seg_gids = seg[:, :, 0]
                seg_types = seg[:, :, 1]

                r.enable_depth_rendering()
                r.update_scene(d, camera=cam_name)
                depth_sim = r.render().copy().astype(np.float64)
                r.disable_depth_rendering()

        support = detect_primary_support(m, d, cls, floor_z, seg_gids=seg_gids)

        hand_clearance = None
        if support.get("found") and robot_cad.get("hand_min_z") is not None:
            hand_clearance = round(float(robot_cad["hand_min_z"]) - float(support["table_z"]), 4)

        robot_gids = {gi for gi in range(m.ngeom) if int(m.geom_bodyid[gi]) in cls["robot_bodies"]}
        floor_gids = {
            gi for gi in range(m.ngeom)
            if int(m.geom_bodyid[gi]) in cls["static_bodies"]
            and int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_PLANE)
            and abs(float(d.geom_xmat[gi].reshape(3, 3)[2, 2])) > 0.98
        }
        if not floor_gids:
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) in cls["static_bodies"] and int(m.geom_type[gi]) == int(mj.mjtGeom.mjGEOM_BOX):
                    lo_f, hi_f = geom_world_aabb(m, d, gi)
                    if float((hi_f[0] - lo_f[0]) * (hi_f[1] - lo_f[1])) >= 6.0 and abs(float(hi_f[2]) - floor_z) <= 0.03:
                        floor_gids.add(gi)

        metric_est: dict[str, Any] = {"ok": False, "reason": "no_depth_map"}
        if depth_npy is not None and Path(depth_npy).is_file() and seg_gids is not None and cid >= 0:
            da2 = np.load(str(depth_npy))
            rmask = cv2.imread(str(robot_mask_png), cv2.IMREAD_GRAYSCALE) if (robot_mask_png and Path(robot_mask_png).is_file()) else None
            metric_est = estimate_metric_table_height(
                da2, depth_sim, seg_gids, seg_types, rmask, support, robot_cad,
                robot_gids, floor_gids, floor_z, cam_pos, cam_R, cam_fovy,
            )

        # Anomaly flags (strictly objective physical/geometric diagnostics)
        flags: list[str] = []
        table_h_above_floor = None
        if not support.get("found"):
            flags.append("no_support_found")
        else:
            tz = float(support["table_z"]) - floor_z
            table_h_above_floor = round(tz, 4)
            if tz < 0.62:
                flags.append("support_low_lt_62cm")
            elif tz > 0.92:
                flags.append("support_high_gt_92cm")
            if float(support["table_depth"]) < 0.50:
                flags.append("support_narrow_lt_50cm")
            pv_z = robot_cad.get("pelvis_z")
            if robot_cad["family"] == "unitree_g1" and pv_z is not None:
                if float(support["table_z"]) - float(pv_z) > 0.10:
                    flags.append("table_above_pelvis_gt_10cm")
                elif float(support["table_z"]) - float(pv_z) < -0.15:
                    flags.append("table_below_pelvis_gt_15cm")
        if hand_clearance is not None and hand_clearance < -0.01:
            flags.append("hand_below_table_t0")
        elif hand_clearance is not None and hand_clearance > 0.45 and robot_cad["family"] == "unitree_g1":
            flags.append("hand_far_above_table_t0")
        if robot_cad["family"] == "unitree_g1" and robot_cad.get("foot_min_z") is not None:
            if abs(float(robot_cad["foot_min_z"]) - floor_z) > 0.03:
                flags.append("robot_foot_offset_gt_3cm")
        if metric_est.get("ok"):
            if abs(float(metric_est["delta_z_m"])) > 0.08:
                flags.append("metric_err_gt_8cm")
            elif abs(float(metric_est["delta_z_m"])) > 0.04:
                flags.append("metric_err_4_to_8cm")
            if metric_est.get("cam_elevated_above_g1"):
                flags.append("cam_elevated_gt_15cm_vs_g1_cad")
            if cid >= 0 and (float(cam_pos[2]) - floor_z) > 1.70:
                flags.append("cam_height_gt_170cm")
            if float(metric_est["plane_tilt_err_deg"]) > 20.0:
                flags.append("high_plane_tilt_gt_20deg")
            if float(metric_est["confidence"]) < 0.45:
                flags.append("low_depth_confidence")
            if support.get("found") and float(metric_est["est_vis_width_m"]) > float(support["table_width"]) * 1.35:
                flags.append("table_possibly_narrow_vs_depth")

        return {
            "name": name,
            "group": group,
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "scene_xml": str(scene_xml),
            "scene_sha256": sha256_file(scene_xml),
            "video": str(video) if video else None,
            "real_wh": real_wh,
            "render_wh": [rw, rh],
            "keyframe_used": kf_used,
            "floor_z": round(floor_z, 4),
            "table_h_above_floor_m": table_h_above_floor,
            "robot": robot_cad,
            "camera": cam_info,
            "support": support,
            "hand_clearance_m": hand_clearance,
            "metric_estimate": metric_est,
            "anomaly_flags": flags,
        }
    except Exception as exc:
        import traceback
        return {"name": name, "group": group, "ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}


def _extract_first_frames(manifest: list[dict[str, Any]], frames_dir: Path) -> dict[str, Path]:
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for row in manifest:
        vp = row.get("video")
        if not vp or not Path(vp).is_file():
            continue
        vpath = Path(vp).resolve()
        vkey = hashlib.sha256(str(vpath).encode("utf-8")).hexdigest()[:12] + "_" + vpath.stem
        dst = frames_dir / f"{vkey}.png"
        if not dst.is_file():
            cap = cv2.VideoCapture(str(vpath))
            ok, fr = cap.read()
            cap.release()
            if ok and fr is not None:
                cv2.imwrite(str(dst), fr)
        if dst.is_file():
            out[row["name"]] = dst
    return out


def _spawn_npu_worker(
    worker_name: str,
    python_bin: str,
    cann_env: str,
    device_id: str,
    req: dict[str, Any],
    req_path: Path,
    log_path: Path,
) -> subprocess.Popen[bytes]:
    req_path.write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")
    script = Path(__file__).resolve()
    cmd_str = (
        f"source {shlex.quote(cann_env)} 2>/dev/null || true; "
        f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(str(device_id))}; "
        f"exec {shlex.quote(python_bin)} -u {shlex.quote(str(script))} "
        f"--worker {shlex.quote(worker_name)} --worker-req {shlex.quote(str(req_path))}"
    )
    with log_path.open("wb") as log_f:
        return subprocess.Popen(["bash", "-lc", cmd_str], stdout=log_f, stderr=subprocess.STDOUT)


def _validate_safe_output_dir(out_dir_raw: Path, forbidden_dirs: set[Path], label: str = "out_dir") -> Path:
    """Reject symlink output dirs or paths overlapping/nested inside read-only input source dirs."""
    if out_dir_raw.is_symlink():
        raise ValueError(f"Refusing symlink {label}: {out_dir_raw}")
    resolved = out_dir_raw.resolve(strict=False)
    for fb in forbidden_dirs:
        fb_r = fb.resolve(strict=False)
        if resolved == fb_r or fb_r in resolved.parents:
            raise ValueError(f"Refusing {label} inside read-only input directory {fb_r}: {resolved}")
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_p, path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", choices=("da2", "sam3"), default=None, help="Internal NPU batch worker mode.")
    ap.add_argument("--worker-req", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="JSON list of {name, group, scene_xml, video, keyframe}.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--depth-dir", type=Path, default=None)
    ap.add_argument("--robot-mask-dir", type=Path, default=None)
    ap.add_argument("--run-da2", action="store_true", help="Batch-run Depth-Anything-V2-Metric on idle NPU/CPU.")
    ap.add_argument("--run-sam3", action="store_true", help="Batch-run SAM3 generic robot segmentation on idle NPU/CPU.")
    ap.add_argument("--da2-device", default="7", help="ASCEND_RT_VISIBLE_DEVICES id for DA2 worker.")
    ap.add_argument("--sam3-device", default="6", help="ASCEND_RT_VISIBLE_DEVICES id for SAM3 worker.")
    ap.add_argument("--npu-python", default=DEFAULT_NPU_PYTHON)
    ap.add_argument("--sam3-python", default=DEFAULT_SAM3_PYTHON)
    ap.add_argument("--cann-env", default=DEFAULT_CANN_ENV)
    ap.add_argument("--da2-model", default=DEFAULT_DA2_MODEL)
    ap.add_argument("--sam3-ckpt", default=DEFAULT_SAM3_CKPT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.worker == "da2":
        assert args.worker_req is not None
        _run_worker_da2(args.worker_req)
        return
    if args.worker == "sam3":
        assert args.worker_req is not None
        _run_worker_sam3(args.worker_req)
        return

    assert args.manifest is not None and args.out_dir is not None, "--manifest and --out-dir are required"
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    forbidden_dirs: set[Path] = set()
    for row in manifest:
        if row.get("scene_xml"):
            forbidden_dirs.add(Path(row["scene_xml"]).resolve(strict=False).parent)
        if row.get("video"):
            forbidden_dirs.add(Path(row["video"]).resolve(strict=False).parent)

    out_dir = _validate_safe_output_dir(args.out_dir, forbidden_dirs, "--out-dir")
    depth_dir_raw = args.depth_dir or (out_dir / "da2_depth")
    mask_dir_raw = args.robot_mask_dir or (out_dir / "sam3_robot_masks")
    frames_dir_raw = out_dir / "frames"
    if args.run_da2:
        depth_dir = _validate_safe_output_dir(depth_dir_raw, forbidden_dirs, "--depth-dir")
    else:
        depth_dir = depth_dir_raw.resolve(strict=False)
    if args.run_sam3:
        mask_dir = _validate_safe_output_dir(mask_dir_raw, forbidden_dirs, "--robot-mask-dir")
    else:
        mask_dir = mask_dir_raw.resolve(strict=False)
    frames_dir = _validate_safe_output_dir(frames_dir_raw, forbidden_dirs, "frames_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_map = _extract_first_frames(manifest, frames_dir)
    # Deduplicate by frame PNG path so shared videos are inferred once
    unique_frames: dict[str, Path] = {}
    for fp in frame_map.values():
        unique_frames[fp.stem] = fp

    procs: list[tuple[str, subprocess.Popen[bytes], Path]] = []
    if args.run_da2 and unique_frames:
        depth_dir.mkdir(parents=True, exist_ok=True)
        da2_req = {
            "model_id": args.da2_model,
            "local_files_only": True,
            "device": "auto",
            "out_summary": str(out_dir / "da2_summary.json"),
            "items": [
                {"key": k, "image_path": str(fp), "out_npy": str(depth_dir / f"{k}.npy")}
                for k, fp in sorted(unique_frames.items())
            ],
        }
        p_da2 = _spawn_npu_worker("da2", args.npu_python, args.cann_env, args.da2_device, da2_req, out_dir / "da2_req.json", out_dir / "da2_worker.log")
        procs.append(("da2", p_da2, out_dir / "da2_worker.log"))

    if args.run_sam3 and unique_frames:
        mask_dir.mkdir(parents=True, exist_ok=True)
        sam_req = {
            "ckpt": args.sam3_ckpt,
            "prompts": GENERIC_ROBOT_PROMPTS,
            "score_threshold": 0.35,
            "max_area_frac": 0.72,
            "device": "auto",
            "out_summary": str(out_dir / "sam3_summary.json"),
            "items": [
                {"key": k, "image_path": str(fp), "out_png": str(mask_dir / f"{k}.png")}
                for k, fp in sorted(unique_frames.items())
            ],
        }
        p_sam = _spawn_npu_worker("sam3", args.sam3_python, args.cann_env, args.sam3_device, sam_req, out_dir / "sam3_req.json", out_dir / "sam3_worker.log")
        procs.append(("sam3", p_sam, out_dir / "sam3_worker.log"))

    try:
        for wname, proc, logp in procs:
            rc = proc.wait()
            if rc != 0:
                tail = logp.read_text(errors="replace")[-1500:]
                raise RuntimeError(f"Worker {wname} failed (rc={rc}):\n{tail}")
            print(f"[MAIN] Worker {wname} finished OK", flush=True)
    finally:
        for _, proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    jobs = []
    for row in manifest:
        fp = frame_map.get(row["name"])
        d_npy = (depth_dir / f"{fp.stem}.npy") if fp is not None else None
        m_png = (mask_dir / f"{fp.stem}.png") if fp is not None else None
        jobs.append((
            row["name"],
            row.get("group", "unknown"),
            Path(row["scene_xml"]),
            Path(row["video"]) if row.get("video") else None,
            row.get("keyframe"),
            d_npy if (d_npy and d_npy.is_file()) else None,
            m_png if (m_png and m_png.is_file()) else None,
        ))

    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(audit_single_scene, *jb) for jb in jobs]
        for fut in futs:
            res = fut.result()
            results.append(res)
            if res["ok"]:
                sp = res["support"]
                me = res["metric_estimate"]
                tz = f"{sp['table_z']:.3f}" if sp.get("found") else "  N/A"
                ez = f"{me['est_metric_table_z']:.3f}" if me.get("ok") else "  N/A"
                dz = f"{me['delta_z_m']:+.3f}" if me.get("ok") else "   N/A"
                cf = f"{me['confidence']:.2f}" if me.get("ok") else " N/A"
                print(
                    f"[{res['group']:10s}] {res['name']:24s} fam={res['robot']['family']:10s} "
                    f"tz={tz} est={ez} dz={dz} conf={cf} flags={res['anomaly_flags']}",
                    flush=True,
                )
            else:
                print(f"[{res['group']:10s}] {res['name']:24s} FAIL: {res['error']}", flush=True)

    out_json = out_dir / "audit_results.json"
    _atomic_write_text(out_json, json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"AUDIT_DONE ({len(results)} scenes) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
