"""NPU side: resident T2 render worker (one card, one process).

Protocol on stdin/stdout, one pickled dict of plain Python values per message (``protocol.py``):
  {"op": "ping"}                                        -> {"ok", "timing"}  (answered once imports are done)
  {"op": "load", "key", "pack", "texpack", "entities"}  -> {"ok", "timing"}
  {"op": "render", "key", "poses", "site_poses", "intrinsics", "world_from_camera", "near", "far",
   "width", "height", "cull", "shm"}                    -> {"ok", "timing"}
Rendered RGB (uint8 HxWx3), depth (float32 HxW, metres, T4 uses the native clear value for misses)
and the MuJoCo segmentation (int32 HxWx2: objid, objtype; -1 background) are written
into the caller-owned shared-memory block ``shm``.
"""

import os
import socket
import sys
import time
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from steward_npu.renderer_tex import paths, protocol
from steward_npu.renderer_tex.background import clear_depth, paint_sky
from steward_npu.renderer_tex.codes import segmentation_tables


def _attach(name, cache):
    block = cache.get(name)
    if block is None:
        block = shared_memory.SharedMemory(name=name)
        try:  # the client owns and unlinks the block
            resource_tracker.unregister(block._name, "shared_memory")
        except Exception:
            pass
        cache[name] = block
    return block


def memory_fraction():
    """Card memory fraction for the worker: ``STEWARD_NPU_TEX_MEMORY_FRACTION``, default 0.4."""
    fraction = float(os.environ.get("STEWARD_NPU_TEX_MEMORY_FRACTION", "0.4"))
    if not 0 < fraction <= 1:
        raise ValueError(f"STEWARD_NPU_TEX_MEMORY_FRACTION must be in (0, 1], got {fraction}")
    return fraction


def pin_memory_fraction(npu, fraction, device=0):
    """Set ``fraction`` on ``device`` and make later ``set_per_process_memory_fraction`` calls keep it.

    Large textured scenes may need more than the standalone renderer's default budget.
    ``npu`` is the ``torch.npu`` module.
    """
    setter = npu.set_per_process_memory_fraction
    setter(fraction, device)

    def keep(_requested, target=None):
        setter(fraction, device if target is None else target)

    npu.set_per_process_memory_fraction = keep


def batch_budget_bytes(npu, fraction):
    """Limit MuJoCo batch preflight to the worker quota and any smaller explicit HBM cap."""
    quota = int(npu.get_device_properties(0).total_memory * fraction)
    cap = os.environ.get("STEWARD_NPU_HBM_BUDGET_MB")
    if cap is None:
        return quota
    if int(cap) <= 0:
        raise ValueError("STEWARD_NPU_HBM_BUDGET_MB must be positive")
    return min(quota, int(cap) * 1024**2)


def main():
    started = time.perf_counter()
    sys.path.insert(0, str(paths.t2_source_dir()))
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    fraction = memory_fraction()
    pin_memory_fraction(torch.npu, fraction)
    budget = batch_budget_bytes(torch.npu, fraction)
    import proxy2real_render.pipeline  # noqa: F401 - include imports in startup timing

    vendor = paths.vendor_dir()
    if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        raise RuntimeError(f"Compiled Ascriptor operators not found in {vendor}")
    imported = time.perf_counter() - started
    scenes = {}

    def clear_scenes():
        for raster, _, pbr, sites in scenes.values():
            raster.close()
            if sites is not None:
                sites.close()
            if pbr is not None:
                pbr.shader.close()
        scenes.clear()

    try:
        for stdin, stdout in _channels():
            blocks = {}
            try:
                _serve(stdin, stdout, blocks, scenes, clear_scenes, vendor, budget, imported)
            finally:
                for block in blocks.values():
                    block.close()
    finally:
        clear_scenes()


def _channels():
    """Each serial episode gets a new private stream. Controller EOF ends the worker."""
    if sys.argv[1:] != ["--session"]:
        yield sys.stdin.buffer, PROTOCOL
        return
    with socket.socket(fileno=os.dup(0)) as control:
        while True:
            tag, fds, flags, _ = socket.recv_fds(control, 1, 1)
            if not tag:
                return
            if tag != b"T" or len(fds) != 1 or flags & socket.MSG_CTRUNC:
                raise RuntimeError("Invalid T4 task descriptor")
            with socket.socket(fileno=fds[0]) as peer, peer.makefile("rwb") as stream:
                yield stream, stream


def _serve(stdin, stdout, blocks, scenes, clear_scenes, vendor, budget, imported):
    import torch
    from proxy2real_render.pipeline import Renderer
    from proxy2real_render.scene import CameraView, Frame, pose7_to_mat

    while True:
        try:
            message = protocol.receive(stdin)
        except EOFError:
            return
        try:
            begin = time.perf_counter()
            replace = (message["op"] == "load" and message.get("t4")
                       and scenes and message["key"] not in scenes)
            if replace or message["op"] == "clear":
                renderer = code = image = triangle = index = ids = depth = rgb = shader = None
                sites = sky_mask = None
                clear_scenes()
                torch.npu.empty_cache()
            if message["op"] == "ping":
                reply = {"ok": True, "timing": {"worker_import_s": imported}}
            elif message["op"] == "clear":
                reply = {"ok": True}
            elif message["op"] == "load":
                resident = message["key"] in scenes
                if not resident:
                    shim = SimpleNamespace(benchmark="steward", hbm_budget_bytes=budget,
                                           geometry=Path(message["pack"]),
                                           scene=Path(message["texpack"]), texture_store=None,
                                           poses=np.zeros((1, int(message["entities"]), 7)))
                    shader = None
                    if message.get("t4"):
                        from steward_npu.renderer_tex.mujoco_pbr import MujocoPBR

                        os.environ["STEWARD_NPU_PBR_BACKEND"] = "ascendc"
                        shader = MujocoPBR(shim.geometry, shim.scene, vendor, message["shading"])
                    gl8 = bool(message.get("gl8"))
                    if gl8 and (shader is None or message["shading"] != "gouraud"):
                        raise ValueError("GL8 requires T4 Gouraud shading")
                    renderer = Renderer(shim, vendor, geometry_only=shader is not None, gl8=gl8)
                    with np.load(message["pack"]) as pack:
                        table = segmentation_tables(pack["tri_geom"])
                    # last row (-1, -1) is the background: a clamped miss id gathers to it on device
                    code = torch.tensor(table, device="npu:0")
                    sites = None
                    site_path = shim.geometry.with_name("depth_sites.npz")
                    if shader is not None and site_path.is_file():
                        from steward_npu.renderer_tex.mujoco_sites import DepthSitePass

                        sites = DepthSitePass(site_path, vendor, budget, gl8=gl8)
                    torch.npu.synchronize()
                    scenes[message["key"]] = (renderer, code, shader, sites)
                reply = {"ok": True, "timing": {"load_s": time.perf_counter() - begin, "worker_import_s": imported,
                                               "worker_pid": os.getpid(), "resident_hit": resident}}
            elif message["op"] == "render":
                renderer, code, shader, sites = scenes[message["key"]]
                height, width = int(message["height"]), int(message["width"])
                view = CameraView("cam", tuple(float(x) for x in message["intrinsics"]),
                                  np.asarray(message["world_from_camera"], np.float64), height, width,
                                  cull=float(message.get("cull", 1.0)), near=float(message["near"]))
                poses = pose7_to_mat(np.asarray(message["poses"], np.float64), normalize=True)
                with torch.no_grad():
                    image = renderer.render(renderer.prepare_views(Frame(0, poses, (view,))),
                                            skip_color=shader is not None)[0]
                    rgb = shader.shade(renderer, image, poses, message) if shader is not None else image.rgb
                    triangle = image.triangle_raw.reshape(height, width).long()
                    index = torch.clamp(triangle, max=code.shape[0] - 1)
                    ids = code[index]  # (H, W, 2) objid, objtype
                    depth = image.depth_raw_bits.reshape(height, width).to(torch.int32).view(torch.float32)
                    far = float(message["far"])
                    background = clear_depth(message["near"], far) if shader is not None else far
                    depth = torch.where(ids[..., 1] == -1, torch.full_like(depth, background), depth)
                    sky_mask = None
                    if (sites is None) != (message.get("site_poses") is None):
                        raise ValueError("MuJoCo depth site pack and poses must be supplied together")
                    if sites is not None:
                        if shader.skybox is not None:
                            sky_mask = ids[..., 1] == -1
                        depth, ids = sites.apply(view, message["site_poses"], depth, ids, far)
                    renderer.synchronize()
                    device_s = time.perf_counter() - begin
                    block = _attach(message["shm"], blocks)
                    pixels = height * width
                    colors = np.ndarray((height, width, 3), np.uint8, block.buf, 0)
                    torch.from_numpy(colors).copy_(rgb.reshape(height, width, 3))
                    torch.from_numpy(np.ndarray((height, width), np.float32, block.buf, pixels * 3)).copy_(depth)
                    segmentation = np.ndarray((height, width, 2), np.int32, block.buf, pixels * 7)
                    torch.from_numpy(segmentation).copy_(ids)
                    if shader is not None and shader.skybox is not None:
                        misses = segmentation[..., 1] == -1 if sky_mask is None else sky_mask.cpu().numpy()
                        paint_sky(colors, misses, shader.skybox,
                                  message["intrinsics"], message["world_from_camera"])
                readback_s = time.perf_counter() - begin - device_s
                timing = dict(device_s=device_s, readback_s=readback_s, worker_s=time.perf_counter() - begin)
                reply = {"ok": True, "timing": timing}
                if shader is not None:
                    from steward_npu.sim_bridge.pbr_shader import MUJOCO_GOURAUD, MUJOCO_MODULATE

                    flags = shader.shader.feature_flags
                    timing.update(operator="SapienBatchPbrShade", feature_flags=flags,
                                  shading="gouraud" if flags & MUJOCO_GOURAUD else "ggx",
                                  coverage="gl8" if renderer.gl8 else "legacy",
                                  projection_retries=renderer.projection_retries + (
                                      sites.raster.projection_retries if sites is not None else 0),
                                  color_passes=shader.passes, depth_site_pass=sites is not None,
                                  ascendc_batches=shader.shader.ascendc_batches)
                    reply.update(using_ascendc=True, mujoco_modulate=bool(flags & MUJOCO_MODULATE))
            else:
                raise ValueError(f"Unknown request {message.get('op')!r}")
        except Exception as error:  # report to the client; keep serving other scenes
            import traceback

            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"[:3000]}
        protocol.send(stdout, reply)


if __name__ == "__main__":
    PROTOCOL = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # library prints go to stderr, never into the protocol stream
    main()
