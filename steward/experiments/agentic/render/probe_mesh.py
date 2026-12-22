"""Standalone NPU smoke test for a fixed cube with known depth."""
import numpy as np, mujoco
from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer, shutdown_worker
xml='<mujoco><worldbody><geom type="box" size=".08 .07 .04" rgba=".8 .1 .2 1"/><camera name="top" pos="0 0 .35"/></worldbody></mujoco>'
m=mujoco.MjModel.from_xml_string(xml)
d=mujoco.MjData(m)
mujoco.mj_forward(m,d)
try:
    r=TexNpuRenderer(m,height=128,width=128)
    r.update_scene(d,camera="top")
    img=r.render()
    r.enable_depth_rendering()
    z=r.render()
    print('measured',img.shape,img[64,64],z[64,64],r.last_timing)
    assert abs(float(z[64,64])-.31)<.003
    assert int(img[64,64,0])>int(img[64,64,1])
    print('PASS')
finally:
    shutdown_worker()
