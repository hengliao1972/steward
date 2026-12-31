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


def _resolve_samples(rgb, count, height, width):
    """Average 2–4 uint8 samples on device using the host resolve's half-up rounding."""
    import torch

    total = rgb.reshape(count, height, width, 3).sum(dim=0, dtype=torch.float32)
    return total.add_(count // 2).div_(count).to(torch.uint8)


def _edge_aa(rgb):
    """Smooth staircase corners in linear RGB on the render device, with replicated borders."""
    import torch

    x = (rgb.float() / 255).square()
    rows = torch.cat((x[:1], x, x[-1:]), dim=0)
    cols = torch.cat((x[:, :1], x, x[:, -1:]), dim=1)
    twice = x + x
    dy = twice - rows[:-2] - rows[2:]
    dx = twice - cols[:, :-2] - cols[:, 2:]
    corner = torch.minimum(dx.abs(), dy.abs())
    weight = (0.025 + 1.5 * corner).clamp_max(0.10)
    return ((x - weight * (dx + dy)).clamp(0, 1).sqrt() * 255).round().to(torch.uint8)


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


def _color_view(view, message, *, room_msaa4=False):
    """Keep the depth sample on the output grid when supersampling color."""
    if not message.get("supersample_rgb"):
        return view, message
    if message.get("rgb_depth_sample") is None and not room_msaa4:
        raise ValueError("RGB supersampling requires independent depth")
    from dataclasses import replace

    high = replace(view, intrinsics=tuple(2 * x for x in view.intrinsics),
                   height=2 * view.height, width=2 * view.width)
    return high, dict(message, height=high.height, width=high.width, intrinsics=high.intrinsics)


def _resolve_rgb(colors, high):
    """Average four RGB samples using integer round-to-nearest without overflow."""
    total = high[::2, ::2].astype(np.uint16)
    total += high[1::2, ::2]
    total += high[::2, 1::2]
    total += high[1::2, 1::2]
    colors[:] = (total + 2) // 4


def _sample_view(view, sample):
    """Move the principal point to evaluate one sample in top-down pixel coordinates."""
    from dataclasses import replace

    fx, fy, cx, cy = view.intrinsics
    sx, sy = sample
    if not (0 <= sx < 1 and 0 <= sy < 1):
        raise ValueError("Sample must lie inside the pixel")
    return replace(view, intrinsics=(fx, fy, cx + .5 - sx, cy + .5 - sy))


def _mesa_views(view):
    """Mesa four-sample pattern, ordered by sample ID."""
    return tuple(_sample_view(view, p) for p in ((.375, .875), (.875, .625), (.125, .375), (.625, .125)))


def _room_views(view, triangles, alpha):
    """Use all four GL samples when the center image contains substantial translucent coverage."""
    if alpha is not None:
        hit = (triangles >= 0) & (triangles < len(alpha))
        opacity = alpha.index_select(0, triangles.flatten().long().clamp(0, len(alpha) - 1)).view_as(hit)
        glass = hit & (opacity < .995)
        # A tinted foreground is more sensitive to resampling than clear window glass.
        tinted = glass & (opacity >= .15)
        if bool((tinted.sum() * 64 >= hit.numel()) | (glass.sum() * 4 >= hit.numel())):
            return _mesa_views(view)
    return view, _sample_view(view, (1 / 6, 5 / 6)), _sample_view(view, (5 / 6, 1 / 6))


def _opaque_sample(triangles, alpha):
    """The first color sample also gives opaque depth if no hit disables depth writes."""
    if alpha is None:
        return True
    hit = (triangles >= 0) & (triangles < len(alpha))
    opacity = alpha.index_select(0, triangles.flatten().long().clamp(0, len(alpha) - 1)).view_as(hit)
    return not bool((hit & (opacity < .995)).any())


def _opaque_depth(renderer, shader, poses, view, sample):
    """Rasterize a separate RGB-pass depth sample, without shading a second time."""
    from proxy2real_render.scene import Frame

    camera = _sample_view(view, sample)
    batch = renderer.prepare_views(Frame(0, poses, (camera,)))
    alpha = shader.layers.alpha if shader.layers is not None else None
    if alpha is None:
        return renderer.render(batch, skip_color=True)[0]
    # MuJoCo disables depth writes when blending transparent geoms.
    faces = renderer.scene["Fg"]
    try:
        if renderer.reuse_vertices is True:
            if shader.opaque_faces is None:
                shader.opaque_faces = shader.shader.F.masked_fill((alpha < .995)[:, None], 0)
            faces.copy_(shader.opaque_faces)
        else:
            faces.copy_(shader.shader.F.masked_fill((alpha < .995)[:, None], 0))
        return renderer.render(batch, skip_color=True)[0]
    finally:
        faces.copy_(shader.shader.F)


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
                        shader = MujocoPBR(shim.geometry, shim.scene, vendor, message["shading"],
                                           shadow_limit=message.get("shadow_limit", 4096),
                                           room_shadows=message.get("room_shadows", False),
                                           room_msaa4=message.get("room_msaa4", False))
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
                                               "worker_pid": os.getpid(), "resident_hit": resident},
                         "shadow_limit": message.get("shadow_limit", 4096),
                         "room_shadows": message.get("room_shadows", False),
                         "room_msaa4": message.get("room_msaa4", False)}
            elif message["op"] == "render":
                renderer, code, shader, sites = scenes[message["key"]]
                height, width = int(message["height"]), int(message["width"])
                view = CameraView("cam", tuple(float(x) for x in message["intrinsics"]),
                                  np.asarray(message["world_from_camera"], np.float64), height, width,
                                  cull=float(message.get("cull", 1.0)), near=float(message["near"]))
                poses = pose7_to_mat(np.asarray(message["poses"], np.float64), normalize=True)
                with torch.no_grad():
                    renderer.reuse_vertices = False
                    renderer.vertex_hits = 0
                    room_msaa4 = shader is not None and shader.room_msaa4
                    center_msaa = message.get("center_msaa", False)
                    if center_msaa and (center_msaa not in (2, 3, 4) or not message.get("msaa4") or
                                        message.get("rgb_depth_sample") is not None or room_msaa4):
                        raise ValueError("Camera sampling requires center depth without a room override")
                    center_depth = room_msaa4 or bool(center_msaa)
                    color_view, color_request = _color_view(view, message, room_msaa4=center_depth)
                    sample = message.get("rgb_depth_sample")
                    sky_mask = None
                    msaa4 = message.get("msaa4", False)
                    adaptive = message.get("adaptive_room", False)
                    if adaptive and (not room_msaa4 or msaa4 or sample is not None):
                        raise ValueError("Adaptive RGB requires center depth and a room shader")
                    if room_msaa4 and not adaptive:
                        shader.shadows.split = None
                    multisample = msaa4 or adaptive
                    if multisample:
                        if shader is None or shader.layers is None or (sample is None and not center_depth) or color_view is view:
                            raise ValueError("MSAA4 requires T4 Gouraud, supersampling and separate RGB depth")
                        views = _mesa_views(view)
                        if center_msaa == 2:
                            views = (_sample_view(view, (.25, .75)), _sample_view(view, (.75, .25)))
                        elif center_msaa == 3:
                            views = (view, _sample_view(view, (1 / 6, 5 / 6)), _sample_view(view, (5 / 6, 1 / 6)))
                        front_images = None
                        if center_depth:
                            renderer.reuse_vertices = renderer.gl8
                            # Preserve the center ray including translucent geometry, as in single-sample T4.
                            if adaptive and renderer.gl8:
                                from .mujoco_shadows import _RoomRaster

                                if shader.shadows.split is None:
                                    shader.shadows.split = _RoomRaster(renderer, poses)
                                shader.shadows.split.update(renderer, poses)
                                image = shader.shadows.split.render(renderer, poses, (view,))[0]
                            else:
                                image = renderer.render(renderer.prepare_views(Frame(0, poses, (view,))), skip_color=True)[0]
                            if adaptive:
                                views = _room_views(view, image.triangle_raw, shader.layers.alpha)
                            opaque = None
                        else:
                            if tuple(sample) == (.375, .875) and not shader.shadows.casters:
                                renderer.reuse_vertices = renderer.gl8
                                front_images = shader.sample_images(renderer, poses, views)
                            if front_images and _opaque_sample(front_images[0].triangle_raw, shader.layers.alpha):
                                image = front_images[0]
                            else:
                                image = _opaque_depth(renderer, shader, poses, view, sample)
                            opaque = (image, _sample_view(view, sample))
                        center = (view, image) if adaptive or center_msaa == 3 else None
                        rgb, triangles = shader.shade_samples(
                            renderer, poses, views, message, opaque, center=center, front_images=front_images)
                        if shader.skybox is not None:
                            sky_mask = (triangles < 0) | (triangles >= shader.shader.num_tris)
                    else:
                        image = renderer.render(renderer.prepare_views(Frame(0, poses, (color_view,))),
                                                skip_color=shader is not None)[0]
                        rgb = shader.shade(renderer, image, poses, color_request) if shader is not None else image.rgb
                    if sample is not None and not multisample:
                        if shader is None or shader.layers is None:
                            raise ValueError("RGB-pass depth requires T4 Gouraud")
                        if shader.skybox is not None:
                            sky_mask = (image.triangle_raw < 0) | (image.triangle_raw >= shader.shader.num_tris)
                        image = _opaque_depth(renderer, shader, poses, view, sample)
                    edge_aa = message.get("edge_aa", False)
                    if edge_aa:
                        if shader is None or not renderer.gl8 or multisample or color_view is not view:
                            raise ValueError("Edge antialiasing requires single-sample MuJoCo GL8 color")
                        rgb = _edge_aa(rgb.reshape(height, width, 3))
                    # A cube sky depends on the individual camera rays and must
                    # still be painted before the multisample average.
                    resolved = multisample and sky_mask is None
                    if resolved:
                        rgb = _resolve_samples(rgb, len(views), height, width)
                    triangle = image.triangle_raw.reshape(height, width).long()
                    background_id = code.shape[0] - 1
                    index = torch.where((triangle >= 0) & (triangle < background_id), triangle, background_id)
                    ids = code.index_select(0, index.reshape(-1)).view(height, width, 2)
                    depth = image.depth_raw_bits.reshape(height, width).to(torch.int32).view(torch.float32)
                    far = float(message["far"])
                    background = clear_depth(message["near"], far) if shader is not None else far
                    depth = torch.where(ids[..., 1] == -1, torch.full_like(depth, background), depth)
                    if (sites is None) != (message.get("site_poses") is None):
                        raise ValueError("MuJoCo depth site pack and poses must be supplied together")
                    if sites is not None and sample is None:
                        if shader.skybox is not None and not multisample:
                            sky_mask = ids[..., 1] == -1
                        depth, ids = sites.apply(view, message["site_poses"], depth, ids, far)
                    renderer.synchronize()
                    device_s = time.perf_counter() - begin
                    block = _attach(message["shm"], blocks)
                    pixels = height * width
                    colors = np.ndarray((height, width, 3), np.uint8, block.buf, 0)
                    output = colors
                    if color_view is not view and not resolved:
                        shape = (len(views), height, width, 3) if multisample else (
                            color_view.height, color_view.width, 3)
                        colors = np.empty(shape, np.uint8)
                    torch.from_numpy(colors).copy_(rgb.reshape(colors.shape))
                    torch.from_numpy(np.ndarray((height, width), np.float32, block.buf, pixels * 3)).copy_(depth)
                    segmentation = np.ndarray((height, width, 2), np.int32, block.buf, pixels * 7)
                    torch.from_numpy(segmentation).copy_(ids)
                    if multisample and not resolved:
                        samples = colors
                        if sky_mask is not None:
                            for frame, mask, eye in zip(samples, sky_mask.cpu().numpy(), views, strict=True):
                                paint_sky(frame, mask, shader.skybox, eye.intrinsics, message["world_from_camera"])
                        count = len(samples)
                        output[:] = (samples.sum(axis=0, dtype=np.uint16) + count // 2) // count
                    elif shader is not None and shader.skybox is not None:
                        misses = (segmentation[..., 1] == -1 if sky_mask is None
                                  else sky_mask.reshape(colors.shape[:2]).cpu().numpy())
                        paint_sky(colors, misses, shader.skybox,
                                  color_view.intrinsics, message["world_from_camera"])
                    if output is not colors and not multisample:
                        _resolve_rgb(output, colors)
                readback_s = time.perf_counter() - begin - device_s
                timing = dict(device_s=device_s, readback_s=readback_s, worker_s=time.perf_counter() - begin)
                reply = {"ok": True, "timing": timing}
                if shader is not None:
                    from steward_npu.sim_bridge.pbr_shader import MUJOCO_GOURAUD, MUJOCO_MODULATE, status_check_enabled

                    flags = shader.shader.feature_flags
                    timing.update(operator="SapienBatchPbrShade", feature_flags=flags,
                                  status_checked=status_check_enabled(), edge_aa=edge_aa,
                                  shading="gouraud" if flags & MUJOCO_GOURAUD else "ggx",
                                  coverage="gl8" if renderer.gl8 else "legacy",
                                  projection_retries=renderer.projection_retries + (
                                      sites.raster.projection_retries if sites is not None else 0),
                                  color_passes=shader.passes, depth_site_pass=sites is not None and sample is None,
                                  rgb_depth_sample=sample, supersample_rgb=color_view is not view, msaa4=msaa4,
                                  adaptive_room=adaptive, rgb_samples=len(views) if multisample else 1,
                                  ascendc_batches=shader.shader.ascendc_batches)
                    if renderer.reuse_vertices is True:
                        timing["reuse"] = ["vertices_hit"] * renderer.vertex_hits
                        if adaptive and shader.shadows.split is not None:
                            timing["reuse"].extend(shader.shadows.split.hits)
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
