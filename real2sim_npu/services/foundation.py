"""1214 depth, SigLIP and Hunyuan shape service. All models use visible Ascend device zero."""
from __future__ import annotations

import base64
import io
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import torch
import torch_npu
try:
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:
    pass

from service_paths import models as MODELS, hy3d_source, outputs as OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DSH Real2Scene Ascend Foundation Server")

_locks = {
    "depth": threading.Lock(),
    "siglip": threading.Lock(),
    "hunyuan": threading.Lock(),
}
_state: dict[str, Any] = {
    "depth_pipe": None,
    "siglip_model": None,
    "siglip_proc": None,
    "hunyuan_pipe": None,
}


def _decode_image(image_b64: str | None, image_path: str | None) -> Image.Image:
    if image_b64:
        raw = base64.b64decode(image_b64)
        return Image.open(io.BytesIO(raw))
    if image_path and Path(image_path).exists():
        return Image.open(image_path)
    raise HTTPException(status_code=400, detail="Provide valid image_b64 or existing image_path")


def _get_depth():
    with _locks["depth"]:
        if _state["depth_pipe"] is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            model_dir = str(MODELS / "depth-anything-v2-metric-indoor")
            proc = AutoImageProcessor.from_pretrained(model_dir)
            model = AutoModelForDepthEstimation.from_pretrained(model_dir, torch_dtype=torch.float16)
            model.to("npu:0").eval()
            _state["depth_pipe"] = (proc, model)
        return _state["depth_pipe"]


def _get_siglip():
    with _locks["siglip"]:
        if _state["siglip_model"] is None:
            from transformers import AutoProcessor, AutoModel
            model_dir = str(MODELS / "siglip-so400m-patch14-384")
            proc = AutoProcessor.from_pretrained(model_dir)
            model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float16)
            model.to("npu:0").eval()
            _state["siglip_proc"] = proc
            _state["siglip_model"] = model
        return _state["siglip_proc"], _state["siglip_model"]


def _get_hunyuan():
    with _locks["hunyuan"]:
        if _state["hunyuan_pipe"] is None:
            hy_dir = str(hy3d_source / "hy3dshape")
            if hy_dir not in sys.path:
                sys.path.insert(0, hy_dir)
            from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
            model_dir = str(MODELS / "hunyuan3d-2.1")
            torch.npu.set_device(0)
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                model_dir,
                device="npu:0",
                dtype=torch.float16,
            )
            _state["hunyuan_pipe"] = pipe
        return _state["hunyuan_pipe"]


@app.get("/health")
def health():
    return {
        "ok": True,
        "host": os.uname().nodename,
        "models_present": {
            "depth_anything_v2": (MODELS / "depth-anything-v2-metric-indoor/config.json").exists(),
            "siglip_so400m": (MODELS / "siglip-so400m-patch14-384/config.json").exists(),
            "hunyuan3d_2_1": (MODELS / "hunyuan3d-2.1/hunyuan3d-dit-v2-1/config.yaml").exists()
            or (MODELS / "hunyuan3d-2.1/config.yaml").exists()
            or len(list((MODELS / "hunyuan3d-2.1").glob("**/*.safetensors"))) > 0
            or len(list((MODELS / "hunyuan3d-2.1").glob("**/*.ckpt"))) > 0,
        },
        "loaded": {
            "depth": _state["depth_pipe"] is not None,
            "siglip": _state["siglip_model"] is not None,
            "hunyuan3d": _state["hunyuan_pipe"] is not None,
        },
    }


class DepthReq(BaseModel):
    image_b64: str | None = None
    image_path: str | None = None
    fovy_deg: float = 52.0
    boxes_xyxy: list[list[float]] = []


@app.post("/api/depth_pointcloud")
def depth_pointcloud(req: DepthReq):
    t0 = time.time()
    im = _decode_image(req.image_b64, req.image_path).convert("RGB")
    W, H = im.size
    proc, model = _get_depth()
    with _locks["depth"], torch.no_grad():
        inputs = proc(images=im, return_tensors="pt")
        inputs = {k: v.to("npu:0", dtype=torch.float16 if v.is_floating_point() else None) for k, v in inputs.items()}
        out = model(**inputs)
        pred = out.predicted_depth
        depth = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(),
            size=(H, W),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    depth = np.clip(depth, 0.05, 10.0).astype(np.float32)
    fy = (H * 0.5) / math.tan(math.radians(req.fovy_deg) * 0.5)
    fx = fy
    cx, cy = W * 0.5, H * 0.5

    # Back-project subsampled point cloud for fast plane fit
    ys, xs = np.mgrid[0:H:4, 0:W:4]
    zs = depth[0:H:4, 0:W:4]
    X = (xs - cx) * zs / fx
    Y = (ys - cy) * zs / fy
    pts = np.stack([X, Y, zs], axis=-1).reshape(-1, 3)

    # Fit dominant plane on lower 60% (tabletop region) via SVD RANSAC
    lower_mask = (ys.reshape(-1) > H * 0.42) & (zs.reshape(-1) < 2.5)
    tpts = pts[lower_mask]
    best_inliers = 0
    best_plane = (np.array([0.0, -0.7, -0.7]), 0.8)
    rng = np.random.default_rng(42)
    if len(tpts) > 50:
        for _ in range(80):
            idx = rng.choice(len(tpts), 3, replace=False)
            p0, p1, p2 = tpts[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(n)
            if norm < 1e-6:
                continue
            n = n / norm
            if n[1] > 0:  # camera-Y points down, so table normal pointing up has n[1] < 0
                n = -n
            d = -float(np.dot(n, p0))
            dist = np.abs(tpts @ n + d)
            inl = int((dist < 0.015).sum())
            if inl > best_inliers:
                best_inliers = inl
                best_plane = (n, d)

    n_vec, d_val = best_plane
    # Camera pitch relative to table plane
    pitch_deg = float(math.degrees(math.asin(np.clip(-n_vec[2], -1.0, 1.0))))
    cam_height_m = float(abs(d_val))

    # Measure metric 3D position and size for requested boxes
    box_metrics = []
    for box in req.boxes_xyxy:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W - 1, x1), min(H - 1, y1)
        if x1 <= x0 or y1 <= y0:
            box_metrics.append({"valid": False})
            continue
        # Center 50% patch median depth
        mx0 = x0 + (x1 - x0) // 4
        mx1 = x1 - (x1 - x0) // 4
        my0 = y0 + (y1 - y0) // 4
        my1 = y1 - (y1 - y0) // 4
        patch = depth[my0:max(my0 + 1, my1), mx0:max(mx0 + 1, mx1)]
        z_med = float(np.median(patch))
        uc, vc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        xc_cam = (uc - cx) * z_med / fx
        yc_cam = (vc - cy) * z_med / fy
        w_m = (x1 - x0) * z_med / fx
        h_m = (y1 - y0) * z_med / fy
        box_metrics.append({
            "valid": True,
            "depth_m": round(z_med, 4),
            "cam_xyz_m": [round(xc_cam, 4), round(yc_cam, 4), round(z_med, 4)],
            "est_width_m": round(w_m, 4),
            "est_height_m": round(h_m, 4),
        })

    # Encode compact 16-bit PNG depth (millimeters) so caller can decode losslessly
    depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
    ok_enc, buf = cv2.imencode(".png", depth_mm)
    depth_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""

    return {
        "ok": True,
        "elapsed_s": round(time.time() - t0, 3),
        "width": W,
        "height": H,
        "depth_min_m": round(float(depth.min()), 4),
        "depth_median_m": round(float(np.median(depth)), 4),
        "depth_max_m": round(float(depth.max()), 4),
        "plane_normal_cam": [round(float(x), 4) for x in n_vec],
        "cam_height_above_table_m": round(cam_height_m, 4),
        "est_camera_pitch_deg": round(pitch_deg, 2),
        "plane_inliers": best_inliers,
        "box_metrics": box_metrics,
        "depth_mm_png_b64": depth_b64,
    }


class ClassifyReq(BaseModel):
    image_b64: str | None = None
    image_path: str | None = None
    crop_xyxy: list[int] | None = None
    labels: list[str]


@app.post("/api/classify")
def classify(req: ClassifyReq):
    t0 = time.time()
    im = _decode_image(req.image_b64, req.image_path).convert("RGB")
    if req.crop_xyxy and len(req.crop_xyxy) == 4:
        x0, y0, x1, y1 = req.crop_xyxy
        im = im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
    proc, model = _get_siglip()
    with _locks["siglip"], torch.no_grad():
        inputs = proc(text=req.labels, images=im, padding="max_length", return_tensors="pt")
        inputs = {
            k: v.to("npu:0", dtype=torch.float16 if v.is_floating_point() else None)
            for k, v in inputs.items()
        }
        out = model(**inputs)
        logits = out.logits_per_image[0].float().cpu().numpy()
        probs = torch.sigmoid(torch.tensor(logits)).numpy().tolist()
    ranked = sorted(
        [{"label": lbl, "prob": round(float(p), 4), "logit": round(float(lg), 3)} for lbl, p, lg in zip(req.labels, probs, logits)],
        key=lambda x: x["prob"],
        reverse=True,
    )
    return {
        "ok": True,
        "elapsed_s": round(time.time() - t0, 3),
        "top_label": ranked[0]["label"] if ranked else "",
        "top_prob": ranked[0]["prob"] if ranked else 0.0,
        "scores": ranked,
    }


class HunyuanReq(BaseModel):
    image_b64: str | None = None
    image_path: str | None = None
    name: str = "object"
    num_inference_steps: int = 30
    octree_resolution: int = 256
    seed: int = 42


@app.post("/api/hunyuan3d_generate")
def hunyuan3d_generate(req: HunyuanReq):
    t0 = time.time()
    im = _decode_image(req.image_b64, req.image_path).convert("RGBA")
    if "/" in req.name or "\\" in req.name or "\x00" in req.name:
        raise HTTPException(status_code=422, detail="name must be a single file component")
    pipe = _get_hunyuan()
    run_id = f"{req.name}_{uuid.uuid4().hex[:8]}"
    out_obj = OUT_DIR / f"{run_id}.obj"
    with _locks["hunyuan"], torch.no_grad():
        torch.npu.set_device(0)
        gen = torch.Generator(device="cpu").manual_seed(req.seed)
        mesh = pipe(
            image=im,
            num_inference_steps=req.num_inference_steps,
            octree_resolution=req.octree_resolution,
            generator=gen,
        )[0]
        mesh.export(str(out_obj))
    obj_bytes = out_obj.read_bytes()
    return {
        "ok": True,
        "elapsed_s": round(time.time() - t0, 3),
        "name": req.name,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "obj_path": str(out_obj),
        "obj_b64": base64.b64encode(obj_bytes).decode("ascii"),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FOUNDATION_PORT", "7450")))
