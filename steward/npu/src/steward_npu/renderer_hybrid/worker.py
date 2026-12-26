"""NPU side: resident 3DGS rasterization and mesh+3DGS compositing worker.

Protocol on stdin/stdout, one pickled dict of plain Python values per message
(reusing :mod:`steward_npu.renderer_tex.protocol`):

- ``{"op": "ping"}`` -> ``{"ok": True, "timing": {"worker_import_s": float}}``
- ``{"op": "load", "key": str, "assets": [{"ply": str, "import_shift": [x, y, z]}],
   "max_per_object": int}`` -> ``{"ok": True, "timing": ...}``
- ``{"op": "composite", "key": str, "poses": [[x,y,z,qw,qx,qy,qz], ...],
   "intrinsics": [fx, fy, cx, cy], "world_from_camera": 4x4, "width": int, "height": int,
   "alpha_thr": float, "depth_eps": float, "alpha_over": bool, "shm": str}``
  -> ``{"ok": True, "timing": ..., "calibration": dict, "gs_cover": float}``

The caller writes mesh RGB (uint8 HxWx3 at byte 0) and mesh depth (float32 HxW at byte
``H*W*3``) into the shared-memory block ``shm``. Mesh depth includes 3DGS-bound props
and is the camera depth; the worker composites 3DGS onto RGB in place and leaves depth unchanged.
"""

from __future__ import annotations

from multiprocessing import resource_tracker, shared_memory
import os
from pathlib import Path
import sys
import time

import numpy as np

from steward_npu.renderer_hybrid.composite import calibrate_depth, composite_hybrid, depth_from_means
from steward_npu.renderer_hybrid.splats import (
    concat_gaussians,
    opencv_to_veld_c2w,
    ply_local_to_veld,
    read_ply,
    sh_degree_from_bands,
    transform_to_world,
)
from steward_npu.renderer_tex import protocol


def _attach(name: str, cache: dict[str, shared_memory.SharedMemory]) -> shared_memory.SharedMemory:
    block = cache.get(name)
    if block is None:
        block = shared_memory.SharedMemory(name=name)
        try:  # the client process owns and unlinks the block
            resource_tracker.unregister(block._name, "shared_memory")
        except Exception:
            pass
        cache[name] = block
    return block


def _sanitize_import_env() -> None:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.pop("PYTORCH_INSTALL_PATH", None)
    os.environ.pop("PYTORCH_NPU_INSTALL_PATH", None)
    drop = ("/usr/local/lib64/python", "/usr/local/lib/python")
    sys.path[:] = [p for p in sys.path if p and not any(p.startswith(d) for d in drop)]
    veld_root = os.environ.get("VELD_ROOT") or os.environ.get("ORA_INFER_ROOT")
    if veld_root:
        root = Path(veld_root)
        ora = root / "ora_infer" if root.name != "ora_infer" else root
        if ora.is_dir() and str(ora) not in sys.path:
            sys.path.insert(0, str(ora))


def _pack_splats(points: dict, device: str, torch_mod) -> dict:
    means = torch_mod.from_numpy(points["xyz"]).to(device=device, dtype=torch_mod.float32)
    quats = torch_mod.from_numpy(points["quats"]).to(device=device, dtype=torch_mod.float32)
    scales = torch_mod.from_numpy(points["scales"]).to(device=device, dtype=torch_mod.float32)
    opac = torch_mod.from_numpy(points["opacities"].reshape(-1)).to(device=device, dtype=torch_mod.float32)
    colors = torch_mod.from_numpy(points["colors"]).to(device=device, dtype=torch_mod.float32)
    o = opac.clamp(1e-6, 1.0 - 1e-6)
    shn = colors[:, 1:16, :].contiguous()
    if shn.shape[1] < 15:
        pad = torch_mod.zeros((means.shape[0], 15 - shn.shape[1], 3), device=device)
        shn = torch_mod.cat([shn, pad], dim=1)
    return {
        "means": means.contiguous(),
        "quats": torch_mod.nn.functional.normalize(quats, dim=-1).contiguous(),
        "scales": scales.clamp_min(1e-8).log().contiguous(),
        "opacities": torch_mod.log(o / (1.0 - o)).contiguous(),
        "sh0": colors[:, :1, :].contiguous(),
        "shN": shn,
    }


def _workspace_factor() -> int:
    return int(os.environ.get("STEWARD_NPU_HYBRID_WORKSPACE_FACTOR", "64"))


def main() -> None:
    started = time.perf_counter()
    # Keep stdout clean for the binary pickle protocol; route library logs to stderr.
    proto_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    _sanitize_import_env()
    try:
        import torch21_compat  # noqa: F401
    except ImportError:
        pass
    import torch
    import torch_npu  # noqa: F401
    import gauss_splat

    device = "npu:0"
    torch.npu.set_device(0)
    rasterizer = gauss_splat.Rasterizer(build_mask_workspace_factor=_workspace_factor())
    imported = time.perf_counter() - started

    scenes: dict[str, list[tuple[dict, np.ndarray]]] = {}
    blocks: dict[str, shared_memory.SharedMemory] = {}
    stdin = sys.stdin.buffer

    while True:
        try:
            message = protocol.receive(stdin)
        except EOFError:
            return
        try:
            begin = time.perf_counter()
            op = message["op"]
            if op == "ping":
                reply = {"ok": True, "timing": {"worker_import_s": imported}}
            elif op == "load":
                key = str(message["key"])
                if key not in scenes:
                    max_per = int(message.get("max_per_object", 0))
                    loaded: list[tuple[dict, np.ndarray]] = []
                    for item in message["assets"]:
                        local = ply_local_to_veld(read_ply(Path(item["ply"])), max_points=max_per)
                        shift = np.asarray(item.get("import_shift", (0.0, 0.0, 0.0)), dtype=np.float32)
                        loaded.append((local, shift))
                    scenes[key] = loaded
                reply = {
                    "ok": True,
                    "timing": {"load_s": time.perf_counter() - begin, "worker_import_s": imported},
                }
            elif op == "composite":
                key = str(message["key"])
                assets = scenes[key]
                poses = np.asarray(message["poses"], dtype=np.float32)
                if len(poses) != len(assets):
                    raise ValueError(f"pose count {len(poses)} != loaded asset count {len(assets)}")
                chunks = [
                    transform_to_world(local, poses[i, :3], poses[i, 3:7], shift)
                    for i, (local, shift) in enumerate(assets)
                ]
                points = concat_gaussians(chunks)
                sh_degree = sh_degree_from_bands(points["sh_bands"])
                height, width = int(message["height"]), int(message["width"])
                fx, fy, cx, cy = (float(x) for x in message["intrinsics"])
                c2w_veld = opencv_to_veld_c2w(np.asarray(message["world_from_camera"], dtype=np.float32))

                splats = _pack_splats(points, device, torch)
                K = torch.tensor(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    device=device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                cam = torch.from_numpy(c2w_veld).to(device=device, dtype=torch.float32).unsqueeze(0)

                t_rast = time.perf_counter()
                with torch.no_grad():
                    colors, alphas, _info = rasterizer.rasterization(
                        cam=(cam, K, "RGB"),
                        size=(width, height),
                        tile_size=32,
                        active_sh_degree=sh_degree,
                        splats=splats,
                        camera_model="pinhole",
                    )
                    torch.npu.synchronize()
                rast_s = time.perf_counter() - t_rast

                col = np.flipud(colors[0].detach().float().cpu().numpy())
                alpha = np.flipud(alphas[0].detach().float().cpu().numpy())
                alpha_m = alpha[..., 0] if alpha.ndim == 3 else alpha
                gs_rgb = np.clip(col[..., :3], 0.0, 1.0)

                block = _attach(message["shm"], blocks)
                pixels = height * width
                mesh_rgb = np.ndarray((height, width, 3), np.uint8, block.buf, 0)
                mesh_depth = np.ndarray((height, width), np.float32, block.buf, pixels * 3)

                alpha_thr = float(message.get("alpha_thr", 0.08))
                depth_eps = float(message.get("depth_eps", 0.12))
                alpha_over = bool(message.get("alpha_over", False))
                if alpha_over:
                    calib = {"n": 0, "scale": 1.0, "bias": 0.0, "rmse_before": None, "rmse_after": None}
                    gs_depth_aligned = None
                else:
                    gs_depth = depth_from_means(points["xyz"], c2w_veld, fx, fy, cx, cy, width, height, alpha_m)
                    calib = calibrate_depth(mesh_depth, gs_depth, alpha_m, alpha_thr)
                    gs_depth_aligned = (calib["scale"] * gs_depth + calib["bias"]).astype(np.float32)
                    gs_depth_aligned[gs_depth <= 0] = 0.0

                hybrid_rgb, mask = composite_hybrid(
                    mesh_rgb,
                    mesh_depth,
                    gs_rgb,
                    alpha_m,
                    gs_depth_aligned,
                    alpha_thr=alpha_thr,
                    depth_eps=depth_eps,
                )
                mesh_rgb[:] = hybrid_rgb
                reply = {
                    "ok": True,
                    "calibration": calib,
                    "gs_cover": float(mask.mean()),
                    "timing": {
                        "raster_s": rast_s,
                        "total_s": time.perf_counter() - begin,
                    },
                }
            else:
                raise ValueError(f"Unknown op: {op!r}")
        except Exception as error:
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        protocol.send(proto_out, reply)


if __name__ == "__main__":
    main()
