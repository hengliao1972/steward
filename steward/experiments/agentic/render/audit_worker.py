"""Verify that the unmodified renderer produced actual NPU RGB and depth tensors."""
import json
import os
import runpy
import socket
import sys
import time
from pathlib import Path

args=sys.argv[1:]
if args and args[0]=="-u":
    args=args[1:]
mujoco=args==["-m","steward_npu.renderer_tex.worker"]
if not mujoco and not (len(args)==2 and Path(args[0]).name=="sapien3_renderer.py" and args[1]=="--worker"):
    raise RuntimeError("unexpected render worker arguments")

stream=os.dup(1)
os.dup2(2,1)
import torch
import torch_npu
from proxy2real_render.pipeline import Renderer

card=os.environ['NPU_DEVICE']
if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != card or torch.npu.device_count()!=1:
    raise RuntimeError('NPU assignment mismatch')
audit=Path(os.environ['RENDER_AUDIT'])
frames = 0


def record(start, rgb, depths, backend, operator):
    global frames
    if not depths or any(t.device.type != "npu" for t in [*rgb, *depths]):
        raise RuntimeError("missing actual NPU RGB-D output")
    torch.npu.synchronize()
    frames += len(depths)
    rec = dict(ts=time.time(), host=socket.gethostname(), pid=os.getpid(), group=os.environ["RENDER_GROUP"],
               card=int(card), backend=backend, operator=operator, device=str(rgb[0].device),
               device_name=torch.npu.get_device_name(0), batch=len(depths), frames=frames,
               pixels=[int(x.numel()) for x in depths], elapsed_ms=round(1000 * (time.monotonic() - start), 3),
               allocated_mb=round(torch.npu.memory_allocated() / 2**20, 2))
    with audit.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


mode = os.environ["STEWARD_BENCH_RENDERER"]
if mode == "t4":
    # Geometry-only passes can include shadows and invisible sites. Audit the fused RGB-D output.
    from steward_npu.sim_bridge import DeferredPBRShader

    shade = DeferredPBRShader.shade_batch

    def traced_shade(self, *args, **kwargs):
        start = time.monotonic()
        before = self.ascendc_batches
        rgb, depth = shade(self, *args, **kwargs)
        if self.ascendc_batches != before + 1:
            raise RuntimeError("missing fused T4 shader execution")
        record(start, [rgb], list(depth.unbind(0)), "t4", "SapienBatchPbrShade")
        return rgb, depth

    DeferredPBRShader.shade_batch = traced_shade
elif mode == "npu_tex":
    render = Renderer.render

    def traced_render(self, *args, **kwargs):
        start = time.monotonic()
        images = render(self, *args, **kwargs)
        record(start, [x.rgb for x in images], [x.depth_raw_bits for x in images], "npu_tex", None)
        return images

    Renderer.render = traced_render
else:
    raise RuntimeError(f"unsupported audited renderer {mode}")

sys.stdout.flush()
os.dup2(stream,1)
os.close(stream)
if mujoco:
    sys.argv=args[1:]
    runpy.run_module(args[1],run_name='__main__')
else:
    sys.argv=args
    sys.path.insert(0,str(Path(args[0]).resolve().parent))
    runpy.run_path(args[0],run_name='__main__')
