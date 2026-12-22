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
original=Renderer.render
frames=0
def traced(self, *a, **k):
    global frames
    start=time.monotonic()
    images=original(self,*a,**k)
    if not images or any(t.device.type!='npu' for x in images for t in (x.rgb,x.depth_raw_bits)):
        raise RuntimeError('missing actual NPU RGB-D output')
    self.synchronize()
    dt=time.monotonic()-start
    frames+=len(images)
    rec=dict(ts=time.time(),host=socket.gethostname(),pid=os.getpid(),group=os.environ['RENDER_GROUP'],
             card=int(card),backend='npu_tex',device=str(images[0].rgb.device),device_name=torch.npu.get_device_name(0),
             batch=len(images),frames=frames,pixels=[int(x.depth_raw_bits.numel()) for x in images],
             elapsed_ms=round(1000*dt,3),allocated_mb=round(torch.npu.memory_allocated()/2**20,2))
    with audit.open('a',encoding='utf-8') as f:
        f.write(json.dumps(rec)+'\n')
    return images
Renderer.render=traced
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
