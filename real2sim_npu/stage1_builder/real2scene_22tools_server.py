"""NPU-native AR2S video-to-MuJoCo backend service for Steward World + DSH.

Zero CUDA dependencies:
- Video keyframe extraction via OpenCV (CPU)
- Segmentation & 3D mesh reconstruction via live Ascend NPU SAM3 / SAM3D HTTP services
- Convex collision decomposition via CoACD (aarch64 CPU)
- Deterministic physics audit via MuJoCo + Steward SceneState compiler
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import pathlib
import time
from typing import Any

import coacd
import cv2
import httpx
import mujoco
import numpy as np
import trimesh
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from steward.scene.mjcf import build_mjcf
except Exception:
    build_mjcf = None
from steward.scene.schema import SceneState, pose
from steward.scene.validate import validate_world

SAM3_URLS = [
    os.environ.get("AR2S_SAM3_URL", "http://127.0.0.1:18461"),
]
SAM3D_URLS = [
    os.environ.get("AR2S_SAM3D_URL", "http://127.0.0.1:18461"),
]
OUT_ROOT = pathlib.Path(os.environ.get("AR2S_OUT_ROOT", str(pathlib.Path(tempfile.gettempdir()) / "real2sim_outputs")))
OUT_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Steward AR2S NPU Service", version="0.1.0")


def _pick_url(urls: list[str], health_path: str = "/api/health") -> str:
    for u in urls:
        try:
            r = httpx.get(f"{u.rstrip('/')}{health_path}", timeout=4.0)
            if r.status_code == 200:
                return u.rstrip("/")
        except Exception:
            continue
    raise RuntimeError(f"No healthy upstream among {urls}")


def _slug(text: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip().lower())
    return (safe.strip("_") or "obj")[:40]


def _load_trimesh(path: pathlib.Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle meshes in {path}")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Unsupported geometry type {type(loaded)} from {path}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh in {path}")
    return mesh


def _mesh_to_steward_template(
    mesh: trimesh.Trimesh,
    out_dir: pathlib.Path,
    name: str,
    category: str,
    *,
    target_height_m: float | None = None,
    mass_kg: float = 0.25,
    friction: float = 0.7,
    coacd_threshold: float = 0.05,
    max_convex_hull: int = 16,
    rotate_y_up_to_z_up: bool = True,
    graspable: bool = True,
    root_type: str = "free",
    role: str = "object",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = mesh.copy()

    # SAM3D/GLB meshes are often Y-up; rotate +90 deg around X to Z-up if requested
    if rotate_y_up_to_z_up:
        rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
        m.apply_transform(rot)

    # Center XY at origin, rest bottom on z = 0
    bounds = m.bounds
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cy = 0.5 * (bounds[0][1] + bounds[1][1])
    zmin = bounds[0][2]
    m.apply_translation([-cx, -cy, -zmin])

    # Scale to target height if provided
    cur_h = float(m.extents[2])
    if target_height_m is not None and target_height_m > 0 and cur_h > 1e-6:
        scale_f = float(target_height_m) / cur_h
        m.apply_scale(scale_f)

    # Re-zero zmin after scaling
    m.apply_translation([0.0, 0.0, -float(m.bounds[0][2])])

    # Average RGBA from vertex colors if present
    rgba = [0.72, 0.72, 0.72, 1.0]
    try:
        vc = getattr(m.visual, "vertex_colors", None)
        if vc is not None and len(vc) > 0:
            mean_rgb = np.mean(np.asarray(vc)[:, :3], axis=0) / 255.0
            rgba = [round(float(mean_rgb[0]), 3), round(float(mean_rgb[1]), 3), round(float(mean_rgb[2]), 3), 1.0]
    except Exception:
        pass

    vis_path = (out_dir / f"{name}_visual.obj").resolve()
    m.export(str(vis_path))

    # CoACD convex decomposition for accurate MuJoCo contact
    cmesh = coacd.Mesh(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32))
    parts = coacd.run_coacd(
        cmesh,
        threshold=float(coacd_threshold),
        max_convex_hull=int(max_convex_hull),
        preprocess_resolution=30,
    )
    col_geoms: list[dict[str, Any]] = []
    col_paths: list[str] = []
    for idx, (vs, fs) in enumerate(parts):
        if len(vs) < 4 or len(fs) < 4:
            continue
        p = (out_dir / f"{name}_col_{idx:02d}.obj").resolve()
        trimesh.Trimesh(vs, fs).export(str(p))
        col_paths.append(str(p))
        col_geoms.append({"kind": "mesh", "ref": str(p), "scale": [1.0, 1.0, 1.0], "pose": pose()})

    if not col_geoms:
        # Fallback: single convex hull
        hull = m.convex_hull
        p = (out_dir / f"{name}_col_00.obj").resolve()
        hull.export(str(p))
        col_paths.append(str(p))
        col_geoms.append({"kind": "mesh", "ref": str(p), "scale": [1.0, 1.0, 1.0], "pose": pose()})

    ext = [float(x) for x in m.extents]
    com = [float(x) for x in m.center_mass] if m.is_watertight else [0.0, 0.0, 0.5 * ext[2]]
    ixx = max(mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0, 1e-6)
    iyy = max(mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0, 1e-6)
    izz = max(mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0, 1e-6)

    link: dict[str, Any] = {
        "id": "base",
        "name": name,
        "geometry": {
            "visual": [{"kind": "mesh", "ref": str(vis_path), "scale": [1.0, 1.0, 1.0], "pose": pose(), "rgba": rgba}],
            "collision": col_geoms,
        },
        "inertial": {
            "value": {
                "mass": float(mass_kg),
                "pose": pose(com),
                "diagonal": [round(ixx, 8), round(iyy, 8), round(izz, 8)],
            }
        },
        "material": {"value": {"friction": float(friction)}},
    }
    if graspable:
        link["affordances"] = [{"value": "graspable"}]

    template = {
        "id": "w:template",
        "role": role,
        "category": {"value": category},
        "pose": {"value": pose()},
        "body": {
            "kind": "rigid",
            "root": {"value": root_type},
            "links": [link],
            "joints": [],
        },
    }
    return {
        "name": name,
        "category": category,
        "visual_obj": str(vis_path),
        "collision_objs": col_paths,
        "coacd_parts": len(col_paths),
        "extents_m": [round(x, 4) for x in ext],
        "rgba": rgba,
        "template": template,
    }


class ExtractFramesReq(BaseModel):
    video_path: str
    num_frames: int = Field(default=5, ge=1, le=24)
    run_id: str | None = None


class ReconstructObjectReq(BaseModel):
    image_path: str
    prompt: str
    category: str | None = None
    name: str | None = None
    target_height_m: float | None = Field(default=0.12, gt=0.005, lt=3.0)
    mass_kg: float = Field(default=0.25, gt=0.001, lt=100.0)
    friction: float = Field(default=0.7, gt=0.01, lt=5.0)
    coacd_threshold: float = Field(default=0.05, gt=0.01, lt=0.5)
    max_convex_hull: int = Field(default=16, ge=1, le=64)
    rotate_y_up_to_z_up: bool = True
    graspable: bool = True
    root_type: str = "free"
    role: str = "object"
    stage1_steps: int = Field(default=20, ge=5, le=50)
    stage2_steps: int = Field(default=20, ge=5, le=50)
    timeout_s: float = Field(default=240.0, ge=10.0, le=600.0)


class PrepareMeshReq(BaseModel):
    mesh_path: str
    name: str
    category: str
    target_height_m: float | None = None
    mass_kg: float = 0.25
    friction: float = 0.7
    coacd_threshold: float = 0.05
    max_convex_hull: int = 16
    rotate_y_up_to_z_up: bool = False
    graspable: bool = True
    root_type: str = "free"
    role: str = "object"


class AuditSceneReq(BaseModel):
    scene_state: dict[str, Any]
    settle_steps: int = Field(default=500, ge=10, le=5000)


@app.get("/health")
def health() -> dict[str, Any]:
    status: dict[str, Any] = {"ok": True, "out_root": str(OUT_ROOT)}
    for key, urls in (("sam3", SAM3_URLS), ("sam3d", SAM3D_URLS)):
        try:
            status[key] = {"ok": True, "url": _pick_url(urls)}
        except Exception as e:
            status[key] = {"ok": False, "error": str(e)}
    return status


@app.post("/extract_frames")
def extract_frames(req: ExtractFramesReq) -> dict[str, Any]:
    vp = pathlib.Path(req.video_path).expanduser().resolve()
    if not vp.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {vp}")
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Failed to open video: {vp}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    run_id = req.run_id or f"vid_{hashlib.sha1(str(vp).encode()).hexdigest()[:8]}_{int(time.time())}"
    fdir = (OUT_ROOT / run_id / "frames").resolve()
    fdir.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(0, max(total - 1, 0), req.num_frames, dtype=int).tolist() if total > 0 else list(range(req.num_frames))
    saved: list[dict[str, Any]] = []
    for k, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        out_p = fdir / f"frame_{k:03d}_idx{fi:05d}.png"
        cv2.imwrite(str(out_p), frame)
        saved.append({"index": fi, "time_s": round(fi / max(fps, 1e-3), 3), "path": str(out_p)})
    cap.release()
    if not saved:
        raise HTTPException(status_code=400, detail="No frames could be decoded from video")
    return {
        "run_id": run_id,
        "video_path": str(vp),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frames": total,
        "frames": saved,
    }


@app.post("/reconstruct_object")
def reconstruct_object(req: ReconstructObjectReq) -> dict[str, Any]:
    img_p = pathlib.Path(req.image_path).expanduser().resolve()
    if not img_p.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {img_p}")
    try:
        sam3_url = _pick_url(SAM3_URLS)
        sam3d_url = _pick_url(SAM3D_URLS)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Upstream NPU service unavailable: {e}")

    import base64 as _b64
    sam3_opts = {"prompts": [{"text": req.prompt}], "threshold": 0.2, "outputs": ["boxes", "scores"]}
    opts = {
        "formats": ["mesh"],
        "stage1_steps": req.stage1_steps,
        "stage2_steps": req.stage2_steps,
    }
    with httpx.Client(timeout=120.0) as client:
        with img_p.open("rb") as f:
            seg_r = client.post(
                f"{sam3_url}/api/segment",
                files={"file": (img_p.name, f, "image/png")},
                data={"options": json.dumps(sam3_opts)},
            )
        if seg_r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"SAM3 segment failed ({seg_r.status_code}): {seg_r.text[:400]}")
        seg_data = seg_r.json()
        seg_res = (seg_data.get("results") or [{}])[0]
        masks = seg_res.get("masks") or []
        if not masks:
            raise HTTPException(status_code=404, detail=f"SAM3 found no mask for prompt {req.prompt!r}")
        mask_b64 = masks[0]
        if "," in mask_b64:
            mask_b64 = mask_b64.split(",", 1)[1]
        mask_bytes = _b64.b64decode(mask_b64)
        sam3_box = (seg_res.get("boxes") or [None])[0]
        sam3_score = (seg_res.get("scores") or [None])[0]

        with img_p.open("rb") as f:
            r = client.post(
                f"{sam3d_url}/api/jobs",
                files={
                    "file": (img_p.name, f, "image/png"),
                    "mask": ("mask.png", mask_bytes, "image/png"),
                },
                data={"options": json.dumps(opts)},
            )
        if r.status_code not in (200, 202):
            raise HTTPException(status_code=502, detail=f"SAM3D submit failed ({r.status_code}): {r.text[:400]}")
        job_info = r.json()
        job_id = job_info.get("job_id") or job_info.get("id")
        if not job_id:
            raise HTTPException(status_code=502, detail=f"SAM3D response missing job_id: {job_info}")

        deadline = time.time() + req.timeout_s
        last_status: dict[str, Any] = job_info
        while time.time() < deadline:
            sr = client.get(f"{sam3d_url}/api/jobs/{job_id}")
            if sr.status_code != 200:
                time.sleep(2.0)
                continue
            last_status = sr.json()
            st = str(last_status.get("status", "")).lower()
            if st in ("succeeded", "completed", "done"):
                break
            if st in ("failed", "error", "cancelled"):
                raise HTTPException(status_code=502, detail=f"SAM3D job {job_id} failed: {last_status}")
            time.sleep(2.0)
        else:
            raise HTTPException(status_code=504, detail=f"SAM3D job {job_id} timed out: {last_status}")

        artifacts = last_status.get("artifacts") or []
        mesh_art = None
        for a in artifacts:
            aname = a.get("name") or a.get("path") if isinstance(a, dict) else str(a)
            if aname and any(aname.lower().endswith(ext) for ext in (".glb", ".obj", ".ply", ".stl")):
                mesh_art = aname
                break
        if not mesh_art:
            raise HTTPException(status_code=502, detail=f"SAM3D job {job_id} produced no mesh artifact: {artifacts}")

        name = _slug(req.name or req.prompt)
        category = _slug(req.category or req.prompt)
        out_dir = (OUT_ROOT / f"asset_{name}_{job_id[:8]}").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_mesh_path = out_dir / pathlib.Path(mesh_art).name

        ar = client.get(f"{sam3d_url}/api/jobs/{job_id}/artifacts/{mesh_art}")
        if ar.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Failed to download artifact {mesh_art}: {ar.status_code}")
        raw_mesh_path.write_bytes(ar.content)

    mesh = _load_trimesh(raw_mesh_path)
    result = _mesh_to_steward_template(
        mesh,
        out_dir,
        name,
        category,
        target_height_m=req.target_height_m,
        mass_kg=req.mass_kg,
        friction=req.friction,
        coacd_threshold=req.coacd_threshold,
        max_convex_hull=req.max_convex_hull,
        rotate_y_up_to_z_up=req.rotate_y_up_to_z_up,
        graspable=req.graspable,
        root_type=req.root_type,
        role=req.role,
    )
    result["sam3d_job_id"] = job_id
    result["raw_mesh_path"] = str(raw_mesh_path)
    result["sam3_box_xyxy"] = sam3_box
    result["sam3_score"] = sam3_score
    res_meta = last_status.get("result") or {}
    if "translation" in res_meta:
        result["sam3d_layout"] = {"translation": res_meta["translation"][0], "rotation": res_meta["rotation"][0], "scale": res_meta["scale"][0]}
    return result


@app.post("/prepare_mesh")
def prepare_mesh(req: PrepareMeshReq) -> dict[str, Any]:
    mp = pathlib.Path(req.mesh_path).expanduser().resolve()
    if not mp.is_file():
        raise HTTPException(status_code=404, detail=f"Mesh not found: {mp}")
    name = _slug(req.name)
    category = _slug(req.category)
    out_dir = (OUT_ROOT / f"mesh_{name}_{int(time.time())}").resolve()
    mesh = _load_trimesh(mp)
    return _mesh_to_steward_template(
        mesh,
        out_dir,
        name,
        category,
        target_height_m=req.target_height_m,
        mass_kg=req.mass_kg,
        friction=req.friction,
        coacd_threshold=req.coacd_threshold,
        max_convex_hull=req.max_convex_hull,
        rotate_y_up_to_z_up=req.rotate_y_up_to_z_up,
        graspable=req.graspable,
        root_type=req.root_type,
        role=req.role,
    )


@app.post("/audit_scene")
def audit_scene(req: AuditSceneReq) -> dict[str, Any]:
    errors = validate_world(req.scene_state)
    if errors:
        return {"pass": False, "stage": "schema_validation", "errors": errors}
    scene = SceneState.from_dict(req.scene_state)
    built = build_mjcf(scene)
    model = built.compile()
    data = mujoco.MjData(model)
    built.apply_initial(model, data)

    # Initial penetration check
    init_pen_mm = 0.0
    for i in range(data.ncon):
        d = float(data.contact[i].dist)
        if d < 0:
            init_pen_mm = max(init_pen_mm, -d * 1000.0)

    # Record initial poses of free entities
    free_ids: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    for ent in scene.entities:
        if ent.body.root.value == "free":
            bname = next(iter(built.names[ent.id].bodies.values()))
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            free_ids[ent.id] = (bid, data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3)[:, 2].copy())

    for _ in range(req.settle_steps):
        mujoco.mj_step(model, data)

    max_disp_m = 0.0
    tipped: list[str] = []
    fell: list[str] = []
    diagnostics: list[str] = []
    for eid, (bid, p0, z0) in free_ids.items():
        p1 = data.xpos[bid]
        z1 = data.xmat[bid].reshape(3, 3)[:, 2]
        disp = float(np.linalg.norm(p1 - p0))
        max_disp_m = max(max_disp_m, disp)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(z0, z1))))))
        if tilt_deg > 30.0:
            tipped.append(eid)
            diagnostics.append(f"{eid} tipped {tilt_deg:.1f} deg during settle")
        if float(p1[2]) < -0.05:
            fell.append(eid)
            diagnostics.append(f"{eid} fell below floor (z={p1[2]:.3f} m)")
        if disp > 0.10:
            diagnostics.append(f"{eid} drifted {disp:.3f} m during settle")

    if init_pen_mm > 5.0:
        diagnostics.append(f"initial penetration {init_pen_mm:.2f} mm exceeds 5.0 mm gate")

    passed = (init_pen_mm <= 5.0) and (not tipped) and (not fell) and (max_disp_m <= 0.10)
    return {
        "pass": passed,
        "initial_max_penetration_mm": round(init_pen_mm, 3),
        "post_settle_max_disp_m": round(max_disp_m, 4),
        "tipped_entities": tipped,
        "fell_below_floor": fell,
        "diagnostics": diagnostics,
    }


# ---- Full AR2S Modules: geometry_prior, physical_prior, sysid, track_video ----
from geometry_prior import apply_geometry_prior
from physical_prior import compute_physical_prior
from sysid import run_video_sysid


class GeometryPriorReq(BaseModel):
    objects: list[dict[str, Any]]
    support_z: float = 0.70
    global_scale: float | None = None
    reference_name: str | None = None
    reference_max_extent_m: float | None = None


class PhysicalPriorReq(BaseModel):
    mesh_path: str
    category_or_prompt: str
    material: str | None = None


class SysidVideoReq(BaseModel):
    scene_state: dict[str, Any]
    entity_id: str
    observed_trajectory: list[dict[str, Any]]
    max_iter: int = Field(default=24, ge=4, le=120)


class TrackVideoReq(BaseModel):
    video_path: str
    prompt: str
    max_frames: int = Field(default=20, ge=2, le=120)


@app.post("/geometry_prior")
def api_geometry_prior(req: GeometryPriorReq) -> dict[str, Any]:
    ref = (req.reference_name, req.reference_max_extent_m) if (req.reference_name and req.reference_max_extent_m) else None
    res = apply_geometry_prior(req.objects, support_z=req.support_z, global_scale=req.global_scale, reference_max_extent=ref)
    # Strip trimesh objects before JSON serialization
    clean_objs = []
    for o in res["objects"]:
        co = {k: v for k, v in o.items() if k != "mesh"}
        clean_objs.append(co)
    res["objects"] = clean_objs
    return res


@app.post("/physical_prior")
def api_physical_prior(req: PhysicalPriorReq) -> dict[str, Any]:
    mp = pathlib.Path(req.mesh_path).expanduser().resolve()
    if not mp.is_file():
        raise HTTPException(status_code=404, detail=f"Mesh not found: {mp}")
    m = _load_trimesh(mp)
    return compute_physical_prior(m, category_or_prompt=req.category_or_prompt, material=req.material)


@app.post("/sysid_from_video")
def api_sysid_from_video(req: SysidVideoReq) -> dict[str, Any]:
    try:
        return run_video_sysid(req.scene_state, req.entity_id, req.observed_trajectory, max_iter=req.max_iter)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/track_video")
def api_track_video(req: TrackVideoReq) -> dict[str, Any]:
    vp = pathlib.Path(req.video_path).expanduser().resolve()
    if not vp.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {vp}")
    sam3_url = _pick_url(SAM3_URLS)
    cap = cv2.VideoCapture(str(vp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    indices = np.linspace(0, max(total - 1, 0), min(req.max_frames, max(total, 1)), dtype=int).tolist()
    sam3_opts = json.dumps({"prompts": [{"text": req.prompt}], "threshold": 0.2, "outputs": ["boxes", "scores"]})
    tracks = []
    with httpx.Client(timeout=30.0) as client:
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok_enc:
                continue
            r = client.post(
                f"{sam3_url}/api/segment",
                files={"file": (f"f_{fi}.jpg", buf.tobytes(), "image/jpeg")},
                data={"options": sam3_opts},
            )
            if r.status_code != 200:
                continue
            res = (r.json().get("results") or [{}])[0]
            boxes = res.get("boxes") or []
            scores = res.get("scores") or []
            if boxes:
                x1, y1, x2, y2 = [float(v) for v in boxes[0]]
                tracks.append({
                    "frame_index": int(fi),
                    "t_s": round(int(fi) / max(fps, 1e-3), 4),
                    "center_px": [round(0.5 * (x1 + x2), 2), round(0.5 * (y1 + y2), 2)],
                    "box_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "score": round(float(scores[0]), 4) if scores else None,
                })
    cap.release()
    return {"video_path": str(vp), "prompt": req.prompt, "fps": round(fps, 3), "width": w, "height": h, "tracks": tracks}


from franka_executor import execute_true_contact_pick_place, execute_with_auto_friction_calibration


class ExecuteTaskReq(BaseModel):
    objects: list[dict[str, Any]]
    pickup_name: str
    place_target_xyz: list[float]
    support_z: float = 0.70
    environment_boxes: list[dict[str, Any]] | None = None
    robot_base_pos: list[float] | None = None
    robot_base_yaw_deg: float = -130.0
    grasp_yaw_deg: float | None = None
    grasp_z_offset: float = 0.012
    render_mp4_path: str | None = None
    camera_cfg: dict[str, Any] | None = None
    auto_calibrate_friction: bool = True


@app.post("/execute_task")
def api_execute_task(req: ExecuteTaskReq) -> dict[str, Any]:
    try:
        fn = execute_with_auto_friction_calibration if req.auto_calibrate_friction else execute_true_contact_pick_place
        return fn(
            req.objects,
            pickup_name=req.pickup_name,
            place_target_xyz=req.place_target_xyz,
            support_z=req.support_z,
            environment_boxes=req.environment_boxes,
            robot_base_pos=req.robot_base_pos,
            robot_base_yaw_deg=req.robot_base_yaw_deg,
            grasp_yaw_deg=req.grasp_yaw_deg,
            grasp_z_offset=req.grasp_z_offset,
            render_mp4_path=req.render_mp4_path,
            camera_cfg=req.camera_cfg,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


from robot_registry import detect_robot_embodiment as _detect_robot_embodiment, ROBOT_SPECS as _ROBOT_SPECS
from pbr_env_synthesizer import synthesize_env_from_frame0 as _synthesize_env_from_frame0


class DetectEmbodimentReq(BaseModel):
    frame_path: str
    video_hint: str = ""
    task_prompt: str = ""
    frame_mid_path: str = ""


@app.post("/detect_robot_embodiment")
def api_detect_robot_embodiment(req: DetectEmbodimentReq) -> dict[str, Any]:
    res = _detect_robot_embodiment(req.frame_path, video_hint=req.video_hint, task_prompt=req.task_prompt)
    res["supported_embodiments"] = list(_ROBOT_SPECS.keys())
    return res


class SynthesizeEnvReq(BaseModel):
    frame_path: str
    out_tex_dir: str
    scene_hint: str = ""


@app.post("/synthesize_pbr_environment")
def api_synthesize_pbr_environment(req: SynthesizeEnvReq) -> dict[str, Any]:
    return _synthesize_env_from_frame0(req.frame_path, req.out_tex_dir, scene_hint=req.scene_hint)


from physics_qa_v2 import audit_model_physics_v2 as _audit_model_physics_v2
from scene_compiler_v2 import compile_scene_ir as _compile_scene_ir
from photoreal_upgrade import (
    query_npu_depth_pointcloud as _query_npu_depth,
    query_npu_classify as _query_npu_classify,
    query_npu_hunyuan3d as _query_npu_hunyuan3d,
    bake_photoreal_atlas as _bake_photoreal_atlas,
    compute_visual_critique_metrics as _compute_visual_critique,
)
from generic_dsh_tools import (
    discover_all_objects as _discover_all_objects,
    generate_parametric_asset as _generate_parametric_asset,
    sanitize_mesh as _sanitize_mesh,
    render_side_by_side as _render_side_by_side,
)


class DiscoverObjectsReq(BaseModel):
    image_path: str
    prompts: list[str] | None = None
    threshold: float = 0.25
    nms_iou: float = 0.55
    crop_box_norm: list[float] | None = None


@app.post("/discover_all_objects")
def api_discover_all_objects(req: DiscoverObjectsReq) -> dict[str, Any]:
    return _discover_all_objects(
        req.image_path, prompts=req.prompts, threshold=req.threshold,
        nms_iou=req.nms_iou, crop_box_norm=req.crop_box_norm,
    )


class ParametricAssetReq(BaseModel):
    name: str
    kind: str
    dimensions_m: list[float]
    srgb: list[int] | None = None
    material_type: str = "plastic"


@app.post("/generate_parametric_asset")
def api_generate_parametric_asset(req: ParametricAssetReq) -> dict[str, Any]:
    return _generate_parametric_asset(
        req.name, req.kind, req.dimensions_m, srgb=req.srgb, material_type=req.material_type,
    )


class SanitizeMeshReq(BaseModel):
    visual_obj: str
    collision_objs: list[str] = []
    category: str = "object"
    target_max_m: float = 0.08
    out_dir: str | None = None


@app.post("/sanitize_mesh")
def api_sanitize_mesh(req: SanitizeMeshReq) -> dict[str, Any]:
    return _sanitize_mesh(
        req.visual_obj, req.collision_objs, req.category,
        target_max_m=req.target_max_m, out_dir=req.out_dir,
    )


class RenderSideBySideReq(BaseModel):
    model_xml_path: str
    ref_frame_path: str
    out_png_path: str
    camera_name: str = "main_cam"


@app.post("/render_side_by_side")
def api_render_side_by_side(req: RenderSideBySideReq) -> dict[str, Any]:
    res = _render_side_by_side(
        req.model_xml_path, req.ref_frame_path, req.out_png_path, camera_name=req.camera_name,
    )
    if res.get("ok") and res.get("render_png"):
        ov_path = req.out_png_path.replace(".png", "_overlay.png")
        crit = _compute_visual_critique(req.ref_frame_path, res["render_png"], ov_path)
        if crit.get("ok"):
            res.update(crit)
    return res


class DepthPointcloudReq(BaseModel):
    image_path: str
    fovy_deg: float = 52.0
    boxes_xyxy: list[list[float]] = []
    out_dir: str | None = None


@app.post("/depth_pointcloud")
def api_depth_pointcloud(req: DepthPointcloudReq) -> dict[str, Any]:
    return _query_npu_depth(req.image_path, fovy_deg=req.fovy_deg, boxes_xyxy=req.boxes_xyxy, out_dir=req.out_dir)


class ClassifyObjectReq(BaseModel):
    image_path: str
    labels: list[str]
    crop_xyxy: list[int] | None = None


@app.post("/classify_object")
def api_classify_object(req: ClassifyObjectReq) -> dict[str, Any]:
    return _query_npu_classify(req.image_path, req.labels, crop_xyxy=req.crop_xyxy)


class Hunyuan3DReq(BaseModel):
    image_path: str
    name: str
    out_dir: str
    crop_xyxy: list[int] | None = None
    num_inference_steps: int = 30
    octree_resolution: int = 256


@app.post("/hunyuan3d_generate")
def api_hunyuan3d_generate(req: Hunyuan3DReq) -> dict[str, Any]:
    return _query_npu_hunyuan3d(
        req.image_path, req.name, req.out_dir,
        crop_xyxy=req.crop_xyxy,
        num_inference_steps=req.num_inference_steps,
        octree_resolution=req.octree_resolution,
    )


class BakePhotorealAtlasReq(BaseModel):
    frame_path: str
    out_dir: str
    foreground_boxes_xyxy: list[list[float]] = []
    desk_y_frac: float = 0.45
    camera_K: list[list[float]] | None = None
    camera_R: list[list[float]] | None = None
    camera_t: list[float] | None = None
    mesh_obj_paths: list[str] | None = None


@app.post("/bake_photoreal_atlas")
def api_bake_photoreal_atlas(req: BakePhotorealAtlasReq) -> dict[str, Any]:
    return _bake_photoreal_atlas(
        req.frame_path, req.out_dir, req.foreground_boxes_xyxy,
        desk_y_frac=req.desk_y_frac,
        camera_K=req.camera_K, camera_R=req.camera_R, camera_t=req.camera_t,
        mesh_obj_paths=req.mesh_obj_paths,
    )


class AuditPhysicsV2Req(BaseModel):
    model_xml_path: str


@app.post("/audit_physics_v2")
def api_audit_physics_v2(req: AuditPhysicsV2Req) -> dict[str, Any]:
    return _audit_model_physics_v2(req.model_xml_path)


class CompileSceneV2Req(BaseModel):
    scene_ir: dict[str, Any]
    out_dir: str


@app.post("/compile_scene_v2")
def api_compile_scene_v2(req: CompileSceneV2Req) -> dict[str, Any]:
    return _compile_scene_ir(req.scene_ir, req.out_dir)
