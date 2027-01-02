"""Self-contained Ascend 910B3 NPU HTTP sidecar serving official NVIDIA Contact-GraspNet.

Endpoints:
  GET  /health   -> {"status": "ready", "device": "...", "checkpoint": "...", "raw_num_points": int}
  POST /predict  -> accepts JSON or octet-stream npz:
      {"scene_pts_cam": [[x,y,z], ...], "obj_pts_cam": [[x,y,z], ...],
       "T_base_cam": 4x4, "local_region": true, "score_thresh": 0.10, "max_grasps": 120}
    Returns JSON:
      {"grasps_base": [4x4, ...], "scores": [...], "widths_m": [...],
       "contact_pts_base": [[x,y,z], ...], "latency_ms": float, "raw_count": int, "returned_count": int}
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cgn_nvidia_torch import ContactGraspnetNvidia  # noqa: E402

DEFAULT_CKPT_DIR = (
    _THIS_DIR.parents[1] / "checkpoints" / "cgn_nvidia" / "scene_test_2048_bs3_hor_sigma_001"
)
# Distance from Contact-GraspNet Panda palm origin to finger-pad pinch center.
_CGN_PALM_TO_PINCH_M = 0.1034


def _regularize_pc_point_count(pc: np.ndarray, npoints: int, rng: np.random.Generator) -> np.ndarray:
    n = pc.shape[0]
    if n == 0:
        return np.zeros((npoints, 3), dtype=pc.dtype)
    if n == npoints:
        return pc.copy()
    if n > npoints:
        idx = rng.choice(n, size=npoints, replace=False)
        return pc[idx].copy()
    pad = rng.choice(n, size=npoints - n, replace=True)
    return np.concatenate([pc, pc[pad]], axis=0)


def _extract_local_region(
    scene_pts_cam: np.ndarray,
    obj_pts_cam: Optional[np.ndarray],
    min_size: float = 0.45,
    max_size: float = 0.70,
) -> np.ndarray:
    if obj_pts_cam is None or obj_pts_cam.shape[0] < 10:
        return scene_pts_cam
    lo = np.percentile(obj_pts_cam, 3, axis=0)
    hi = np.percentile(obj_pts_cam, 97, axis=0)
    center = 0.5 * (lo + hi)
    extent = hi - lo
    size = float(np.clip(np.max(extent) * 2.2, min_size, max_size))
    half = 0.5 * size
    mask = np.all((scene_pts_cam >= center - half) & (scene_pts_cam <= center + half), axis=1)
    region = scene_pts_cam[mask]
    return region if region.shape[0] >= 200 else scene_pts_cam


class CGNNPUService:
    """Pure-PyTorch official NVIDIA Contact-GraspNet wrapper for Ascend NPU (or CPU/CUDA)."""

    def __init__(self, device_str: str = "auto", ckpt_dir: Optional[Path] = None):
        if device_str == "auto":
            if torch.cuda.is_available():
                device_str = "cuda:0"
            elif torch_npu is not None and torch.npu.is_available():
                device_str = "npu:0"
            else:
                device_str = "cpu"
        elif device_str.startswith("npu") and (torch_npu is None or not torch.npu.is_available()):
            fallback = "cuda:0" if torch.cuda.is_available() else "cpu"
            print(f"[CGNSidecar] WARNING: NPU unavailable, falling back to {fallback} from {device_str}", flush=True)
            device_str = fallback
        elif device_str.startswith("cuda") and not torch.cuda.is_available():
            print(f"[CGNSidecar] WARNING: CUDA unavailable, falling back to cpu from {device_str}", flush=True)
            device_str = "cpu"
        self.device_str = device_str
        self.device = torch.device(device_str)
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else DEFAULT_CKPT_DIR
        self.cfg_path = self.ckpt_dir / "config.yaml"
        self.model_path = self.ckpt_dir / "model.pt"

        with open(self.cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.raw_num_points = int(self.cfg["DATA"].get("raw_num_points", self.cfg["DATA"]["num_point"]))
        self.extra_opening = float(self.cfg["TEST"].get("extra_opening", 0.005))
        self.gripper_width = float(self.cfg["DATA"].get("gripper_width", 0.08))
        self.rng = np.random.default_rng(0)
        self._predict_lock = threading.Lock()

        t0 = time.monotonic()
        self.model = ContactGraspnetNvidia(self.cfg).to(self.device)
        ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        missing_real = [k for k in missing if not k.endswith("num_batches_tracked")]
        if missing_real or unexpected:
            raise RuntimeError(f"CGN checkpoint mismatch: missing={missing_real}, unexpected={unexpected}")
        print(
            f"[CGNSidecar] Loaded official NVIDIA {self.model_path} on {self.device_str} "
            f"in {time.monotonic()-t0:.1f}s (missing_real=0, unexpected=0)",
            flush=True,
        )
        self.model.eval()
        self._warmup()

    def _warmup(self) -> None:
        t0 = time.monotonic()
        dummy = torch.zeros((1, self.raw_num_points, 3), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _ = self.model(dummy)
        if self.device_str.startswith("cuda"):
            torch.cuda.synchronize()
        elif self.device_str.startswith("npu"):
            torch.npu.synchronize()
        print(f"[CGNSidecar] Warmup complete in {time.monotonic()-t0:.2f}s (N={self.raw_num_points})", flush=True)

    def predict(
        self,
        scene_pts_cam: np.ndarray,
        obj_pts_cam: Optional[np.ndarray],
        T_base_cam: np.ndarray,
        local_region: bool = True,
        score_thresh: float = 0.05,
        filter_dist_m: float = 0.015,
        max_grasps: int = 120,
        shift_to_pinch: bool = True,
        seed_pts_cam: Optional[np.ndarray] = None,
    ) -> dict:
        t0 = time.monotonic()
        scene_pc = np.asarray(scene_pts_cam, dtype=np.float32).reshape(-1, 3)
        if scene_pc.shape[0] == 0:
            return {
                "grasps_base": [],
                "scores": [],
                "widths_m": [],
                "contact_pts_base": [],
                "latency_ms": float(1000.0 * (time.monotonic() - t0)),
                "raw_count": 0,
                "returned_count": 0,
            }
        obj_pc = (
            np.asarray(obj_pts_cam, dtype=np.float32).reshape(-1, 3)
            if obj_pts_cam is not None and len(obj_pts_cam) > 0
            else None
        )
        seed_pc = (
            np.asarray(seed_pts_cam, dtype=np.float32).reshape(-1, 3)
            if seed_pts_cam is not None and len(seed_pts_cam) > 0
            else obj_pc
        )
        T_bc = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)

        with self._predict_lock:
            work_pc = _extract_local_region(scene_pc, seed_pc) if local_region else scene_pc
            n_obj_pts = 0
            if seed_pc is not None and seed_pc.shape[0] > 0:
                seed_keep = seed_pc
                max_keep = min(4000, max(1, self.raw_num_points // 2))
                if seed_keep.shape[0] > max_keep:
                    idx_ok = self.rng.choice(seed_keep.shape[0], size=max_keep, replace=False)
                    seed_keep = seed_keep[idx_ok]
                n_obj_pts = int(seed_keep.shape[0])
                n_bg = self.raw_num_points - n_obj_pts
                bg_sub = _regularize_pc_point_count(work_pc, n_bg, self.rng)
                pc = np.concatenate([seed_keep, bg_sub], axis=0)
            else:
                pc = _regularize_pc_point_count(work_pc, self.raw_num_points, self.rng)

            # OpenCV (x right, y down, z forward) -> CGN internal coords (x left, y up, z forward).
            pc[:, :2] *= -1.0
            pc_mean = np.mean(pc, axis=0, keepdims=True)
            pc -= pc_mean

            pc_t = torch.from_numpy(pc[np.newaxis, :, :]).to(device=self.device, dtype=torch.float32)
            with torch.no_grad():
                pred = self.model(pc_t, n_obj_pts=n_obj_pts)
            if self.device_str.startswith("cuda"):
                torch.cuda.synchronize()
            elif self.device_str.startswith("npu"):
                torch.npu.synchronize()

            grasps_cam = pred["pred_grasps_cam"][0].detach().cpu().numpy().astype(np.float64)
            scores = pred["pred_scores"][0].detach().cpu().numpy().reshape(-1).astype(np.float64)
            contacts_cam = pred["pred_points"][0].detach().cpu().numpy().astype(np.float64)
            offsets = pred["offset_pred"][0].detach().cpu().numpy().reshape(-1).astype(np.float64)

        # Uncenter in CGN internal coords, then flip back to OpenCV camera coords.
        grasps_cam[:, :3, 3] += pc_mean
        contacts_cam[:, :3] += pc_mean
        grasps_cam[:, :2, :] *= -1.0
        contacts_cam[:, :2] *= -1.0

        widths = np.minimum(offsets + self.extra_opening, self.gripper_width)
        raw_count = int(grasps_cam.shape[0])

        valid = np.isfinite(scores) & (scores >= score_thresh) & np.all(np.isfinite(grasps_cam), axis=(1, 2))
        grasps_cam = grasps_cam[valid]
        scores = scores[valid]
        contacts_cam = contacts_cam[valid]
        widths = widths[valid]

        if obj_pc is not None and obj_pc.shape[0] > 0 and contacts_cam.shape[0] > 0:
            tree = cKDTree(obj_pc)
            dists, _ = tree.query(contacts_cam, k=1)
            on_obj = dists <= filter_dist_m
            if np.any(on_obj):
                grasps_cam = grasps_cam[on_obj]
                scores = scores[on_obj]
                contacts_cam = contacts_cam[on_obj]
                widths = widths[on_obj]
            else:
                on_obj_loose = dists <= min(0.025, float(filter_dist_m) * 1.5)
                grasps_cam = grasps_cam[on_obj_loose]
                scores = scores[on_obj_loose]
                contacts_cam = contacts_cam[on_obj_loose]
                widths = widths[on_obj_loose]

        if scores.size > 0:
            order = np.argsort(-scores)[:max_grasps]
            grasps_cam = grasps_cam[order]
            scores = scores[order]
            contacts_cam = contacts_cam[order]
            widths = widths[order]

        if shift_to_pinch and grasps_cam.shape[0] > 0:
            grasps_cam = grasps_cam.copy()
            grasps_cam[:, :3, 3] += _CGN_PALM_TO_PINCH_M * grasps_cam[:, :3, 2]

        if grasps_cam.shape[0] > 0:
            grasps_base = np.einsum("ij,njk->nik", T_bc, grasps_cam)
            contacts_base = contacts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]
        else:
            grasps_base = np.zeros((0, 4, 4), dtype=np.float64)
            contacts_base = np.zeros((0, 3), dtype=np.float64)

        latency_ms = 1000.0 * (time.monotonic() - t0)
        return {
            "grasps_base": grasps_base.tolist(),
            "scores": scores.tolist(),
            "widths_m": widths.tolist(),
            "contact_pts_base": contacts_base.tolist(),
            "latency_ms": float(latency_ms),
            "raw_count": raw_count,
            "returned_count": int(grasps_base.shape[0]),
        }


def serve(service: CGNNPUService, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, status: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/api/health"):
                return self._send_json(
                    200,
                    {
                        "status": "ready",
                        "device": service.device_str,
                        "checkpoint": str(service.model_path),
                        "raw_num_points": service.raw_num_points,
                    },
                )
            self._send_json(404, {"error": f"no route GET {self.path}"})

        def do_POST(self):
            if self.path != "/predict":
                return self._send_json(404, {"error": f"no route POST {self.path}"})
            n = int(self.headers.get("Content-Length") or 0)
            try:
                ctype = self.headers.get("Content-Type", "")
                raw = self.rfile.read(n)
                if "octet-stream" in ctype:
                    npz = np.load(io.BytesIO(raw), allow_pickle=False)
                    scene_pts = npz["scene_pts_cam"]
                    obj_pts = npz["obj_pts_cam"] if "obj_pts_cam" in npz.files else None
                    seed_pts = npz["seed_pts_cam"] if "seed_pts_cam" in npz.files else None
                    T_bc = npz["T_base_cam"]
                    opts = json.loads(str(npz["opts"].item())) if "opts" in npz.files else {}
                else:
                    req = json.loads(raw.decode("utf-8"))
                    scene_pts = np.asarray(req["scene_pts_cam"], dtype=np.float32)
                    obj_pts = np.asarray(req["obj_pts_cam"], dtype=np.float32) if req.get("obj_pts_cam") else None
                    seed_pts = np.asarray(req["seed_pts_cam"], dtype=np.float32) if req.get("seed_pts_cam") else None
                    T_bc = np.asarray(req["T_base_cam"], dtype=np.float64)
                    opts = req
                out = service.predict(
                    scene_pts_cam=scene_pts,
                    obj_pts_cam=obj_pts,
                    T_base_cam=T_bc,
                    local_region=bool(opts.get("local_region", True)),
                    score_thresh=float(opts.get("score_thresh", 0.05)),
                    filter_dist_m=float(opts.get("filter_dist_m", 0.015)),
                    max_grasps=int(opts.get("max_grasps", 120)),
                    shift_to_pinch=bool(opts.get("shift_to_pinch", True)),
                    seed_pts_cam=seed_pts,
                )
                return self._send_json(200, out)
            except Exception as exc:  # noqa: BLE001
                return self._send_json(500, {"error": repr(exc)[:1000]})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"cgn_npu_sidecar up on {host}:{port} device={service.device_str}", flush=True)
    server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ascend NPU official NVIDIA Contact-GraspNet HTTP sidecar")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21501)
    ap.add_argument("--ckpt-dir", default=None)
    args = ap.parse_args()
    svc = CGNNPUService(device_str=args.device, ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None)
    serve(svc, args.host, args.port)


if __name__ == "__main__":
    main()
