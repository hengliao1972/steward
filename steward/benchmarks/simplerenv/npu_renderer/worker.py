"""NPU side: resident renderer sidecar for a live SAPIEN 2 scene (one card, one process, one image size).

Protocol on stdin/stdout (``_bridge.py``): one length-prefixed JSON message per request, then the
camera buffers as raw bytes. The first message declares the scene; every later message carries the
entity poses and the camera views of that frame.

Run through ``run_worker.sh``, which scrubs the simulator's own Vulkan and library environment
before this process imports CANN. The renderer itself is the one vendored in ``steward/npu``.
"""

import mmap
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

from _bridge import read_message, send_message


def run(stdout):
    from steward_npu.renderer_tex import paths

    sys.path.insert(0, str(paths.t2_source_dir()))
    import torch
    import torch_npu  # noqa: F401
    from proxy2real_render.pipeline import Renderer
    from proxy2real_render.scene import CameraView, Frame, pose7_to_mat
    from proxy2real_render.ascrip_kernels.layout import BATCH_MAX_VIEWS
    from proxy2real_render.loaders.sapien import Episode

    init = read_message(sys.stdin.buffer)
    cameras = tuple(init["cameras"])
    height, width = int(init["height"]), int(init["width"])
    cull = float(init.get("cull", 0.0))
    benchmark = str(init.get("benchmark", "simplerenv"))
    mode = str(init.get("mode", "npu_tex"))
    far = float(init.get("far", 0.0) or 0.0)
    vendor = Path(init["vendor"])
    if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        raise RuntimeError(f"Compiled operators not found in {vendor}")
    if torch.npu.device_count() != 1:
        raise ValueError("Expected exactly one visible assigned Ascend device")
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    load_started = perf_counter()
    texture_map = init.get("texture_map")
    episode = Episode(Path(init["pairs_root"]), Path(init["scenes_root"]), init["episode_id"],
                      benchmark=benchmark,
                      texture_map=Path(texture_map) if texture_map else None)
    loaded = perf_counter()
    fused = init.get("fused", False)
    shared = None
    if init.get("pipeline"):
        if not fused:
            raise ValueError("Shared frames require fused RGB-D")
        fd = init["frame_fd"]
        try:
            shared = mmap.mmap(fd, len(cameras) * height * width * 9, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)
    if fused and (benchmark != "simplerenv" or mode != "tex_lit"):
        raise ValueError("Fused mode requires SimplerEnv tex_lit")
    renderer = Renderer(episode, vendor, geometry_only=True) if fused else Renderer(episode, vendor)
    shader = None
    lit_shader = None
    if fused:
        os.environ["STEWARD_NPU_PBR_BACKEND"] = "ascendc"
        from steward_npu.sim_bridge import DeferredPBRShader

        shader = DeferredPBRShader(None, episode.scene.parent / "fused", torch.device("npu:0"),
                                   shared_geometry=renderer.scene, vendor=vendor, cann_path=renderer.cann_path)
        if not shader.using_ascendc:
            raise RuntimeError("Missing AscendC RGB-D shader")
    elif mode == "tex_lit":
        from _sapien2_lit import Sapien2LitShader

        lit_shader = Sapien2LitShader(episode.geometry.parent, episode.scene.parent,
                                      torch.device("npu:0"), far=far)
    prepared = perf_counter()
    with np.load(episode.geometry, allow_pickle=False) as geometry:
        owners = np.asarray(geometry["tri_obj"])
    if fused:
        if owners.min() < 0 or owners.max() >= np.iinfo(np.int16).max:
            raise ValueError("Invalid segmentation owner")
        owner_table = np.append(owners.astype(np.int16) + 1, np.int16(0))
    send_message(stdout, {
        "using_ascendc": fused, "ready": True, "device": "npu:0",
        "render_mode": f"{episode.render_mode}_{mode.upper()}" if mode != "npu_tex" else episode.render_mode,
        "mode": mode, "benchmark": benchmark,
        "cameras": list(cameras), "resolution": [height, width],
        "episode_id": episode.id, "precision": "fp32", "cull": cull, "far": far,
        "physical_card": os.environ.get("NPU_DEVICE"),
        "vendor": str(vendor), "scene_pack": str(episode.scene), "geometry_pack": str(episode.geometry),
        "episode_load_s": loaded - load_started, "scene_prep_s": prepared - loaded,
        "batch_max_views": BATCH_MAX_VIEWS,
    })
    chunks = [cameras[i:i + BATCH_MAX_VIEWS] for i in range(0, len(cameras), BATCH_MAX_VIEWS)]
    while True:
        message = read_message(sys.stdin.buffer)
        if message is None:
            if fused:
                if shared is not None:
                    shared.close()
                shader.close()
                renderer.close()
                if os.getenv("SX_NPU_AUDIT") == "1":
                    print("CLOSED", os.getpid(), file=sys.stderr, flush=True)
            return
        pose = np.asarray(message["poses"], dtype=np.float64)
        if pose.ndim != 2 or pose.shape[1] != 7 or not np.isfinite(pose).all():
            raise ValueError("Unexpected live pose buffer")
        # loaders/sapien.py replays the saved quaternion directly, so the live pose is not renormalized
        matrices = pose7_to_mat(pose, normalize=False)
        views = {name: CameraView(name, tuple(entry["intrinsics"]),
                                  np.asarray(entry["world_from_camera"], dtype=np.float64),
                                  height, width, cull=cull)
                 for name, entry in message["views"].items()}
        outputs = {}
        sync_s = readback_s = pack_s = 0.0
        with torch.no_grad():
            for chunk in chunks:
                frame = Frame(message["index"], matrices, tuple(views[name] for name in chunk))
                mark = perf_counter()
                prepared_views = renderer.prepare_views(frame)
                if fused:
                    images = renderer.render(prepared_views, skip_color=True)
                    count = shader.ascendc_batches
                    colors, depths = shader.shade_batch(
                        torch.stack([im.depth_raw_bits for im in images]),
                        torch.stack([im.triangle_raw for im in images]), matrices,
                        np.stack([views[c].world_from_camera for c in chunk]),
                        tuple(views[c].intrinsics for c in chunk), height, width,
                    )
                    if (shader.ascendc_batches != count + 1 or colors.device.type != "npu"
                            or depths.device.type != "npu"):
                        raise RuntimeError("Expected one fused RGB-D batch on NPU")
                else:
                    images = renderer.render(prepared_views)
                renderer.synchronize()
                synced = perf_counter()
                sync_s += synced - mark
                if fused and os.getenv("SX_NPU_AUDIT") == "1":
                    print("FUSED", os.getpid(), os.environ["NPU_DEVICE"], count + 1, chunk,
                          file=sys.stderr, flush=True)
                for j, (name, image) in enumerate(zip(chunk, images, strict=True)):
                    if fused:
                        outputs[name] = (colors[j].cpu().numpy().reshape(height, width, 3),
                                         depths[j].cpu().numpy().reshape(height, width),
                                         image.triangle_raw.cpu().numpy().reshape(height, width))
                        continue
                    if image.rgb.device.type != "npu":
                        raise RuntimeError("Non-NPU render output")
                    if lit_shader is not None:
                        tri_dev = image.triangle_raw.reshape(-1)
                        hit_dev = tri_dev != np.iinfo(np.int32).max
                        zbuf_np = image.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False).view(np.float32)
                        zbuf_dev = torch.as_tensor(np.ascontiguousarray(zbuf_np), device=tri_dev.device,
                                                   dtype=torch.float32)
                        view = views[name]
                        lit_rgb, lit_depth, lit_hit = lit_shader.shade(
                            zbuf_dev, tri_dev, hit_dev, matrices, view.world_from_camera,
                            view.intrinsics, height, width,
                        )
                        renderer.synchronize()
                        rgb = lit_rgb.cpu().numpy().reshape(height, width, 3)
                        depth = lit_depth.cpu().numpy().reshape(height, width)
                        triangle = image.triangle_raw.cpu().numpy().reshape(height, width)
                        if far > 0.0:
                            triangle = np.where(lit_hit.cpu().numpy().reshape(height, width),
                                                triangle, np.iinfo(np.int32).max)
                    else:
                        rgb = image.rgb.cpu().numpy().reshape(height, width, 3)
                        depth = image.depth_raw_bits.cpu().numpy().astype(np.int32, copy=False)
                        depth = depth.view(np.float32).reshape(height, width)
                        triangle = image.triangle_raw.cpu().numpy().reshape(height, width)
                        if far > 0.0:
                            clip = (triangle != np.iinfo(np.int32).max) & (depth > far)
                            if clip.any():
                                rgb = rgb.copy()
                                rgb[clip] = 0
                                triangle = np.where(clip, np.iinfo(np.int32).max, triangle)
                    outputs[name] = (rgb, depth, triangle)
                copied = perf_counter()
                readback_s += copied - synced
        mark = perf_counter()
        packed = {}
        for name, (rgb, depth, triangle) in outputs.items():
            hit = triangle != np.iinfo(np.int32).max
            if fused:
                if triangle.min() < 0 or ((triangle >= len(owners)) & hit).any():
                    raise ValueError("Invalid visible original triangle ID")
                seg = np.take(owner_table, triangle, mode="clip")
                depth[~hit] = 0
                packed[name] = (rgb, depth, seg)
                continue
            if not np.all((triangle[hit] >= 0) & (triangle[hit] < len(owners))):
                raise ValueError("Invalid visible original triangle ID")
            seg = np.zeros((height, width), dtype=np.int16)
            seg[hit] = owners[triangle[hit]].astype(np.int16) + 1
            packed[name] = (rgb, np.where(hit, depth, 0.0).astype(np.float32), seg)
        pack_s += perf_counter() - mark
        # Publish the completion message only after the entire shared frame is ready.
        def write_planes(stream):
            for name in cameras:
                for array, dtype in zip(packed[name], ("u1", "<f4", "<i2"), strict=True):
                    stream.write(memoryview(np.ascontiguousarray(array, dtype=dtype)).cast("B"))

        copied = perf_counter()
        if shared is not None:
            shared.seek(0)
            write_planes(shared)
        send_message(stdout, {"episode": message["episode"], "index": message["index"],
                              "frame_bytes": shared.tell() if shared is not None else 0,
                              "timing": {"device_and_sync_s": sync_s, "device_readback_s": readback_s,
                                         "pack_depth_seg_s": pack_s, "publish_s": perf_counter() - copied,
                                         "peak_reserved_bytes": int(torch.npu.max_memory_reserved())}})
        if shared is None:
            write_planes(stdout)
            stdout.flush()


if __name__ == "__main__":
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # anything the libraries print goes to stderr, so stdout stays the protocol
    try:
        run(protocol)
    except Exception as error:
        traceback.print_exc()
        if not isinstance(error, BrokenPipeError):
            send_message(protocol, {"error": str(error)[:3000]})
        raise SystemExit(1)
