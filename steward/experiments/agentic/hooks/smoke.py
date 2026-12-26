"""No-motion preflight on an existing public robot port. Use a fresh directory."""
import argparse,json,shutil,sys
from pathlib import Path
from bridge import Bridge, DUAL_ARM


def verify(bridge):
    state=bridge.api('/ego/summary',{})
    print('start',json.dumps({'cameras':state['rgbdCameras'],'body':bridge.link.id['embodiment'],'tcp':{k:v for k,v in state['self'].items() if k.startswith('tcp')}}),flush=True)
    code="""
import json, numpy as np
f=np.load(DATA/'f0.npz',allow_pickle=False)
assert f['rgb'].shape[:2]==f['sam_mask'].shape==f['depth_mm'].shape
assert 'mask' not in f and 'header' not in f
s=json.loads(str(f['robot_json']))
d=f['depth_mm']
assert (d>0).any()
v,u=np.nonzero(d>0)
i=len(u)//2
p=np.linalg.solve(f['K'],[u[i],v[i],1])*d[v[i],u[i]]/1000
target=(f['T_odom_camera']@np.r_[p,1])[:3].tolist()
result=dict(shape=list(d.shape),valid=int((d>0).sum()),sam_ids=int(len(np.unique(f['sam_mask']))),
            K=f['K'].tolist(),T=f['T_odom_camera'].tolist(),
            ego_updates=[dict(key='probe',label='visible_patch',center_m=target,size_m=[.01]*3)])
"""
    r=bridge.api('/ego/perception/python',dict(source=code,sam=True))
    assert r.get('ok') and r.get('writes'),r.get('error')
    print('cell',json.dumps(r['result']),flush=True)
    hooks="""
def on_estimate(ctx):
    ctx['state']['valid']=int((ctx['depth_mm']>0).sum())
    return {'note':str(ctx['state']['valid'])}
def on_plan(ctx):
    if not ctx['state']['valid']:return {'reject':'no depth'}
def on_motion(ctx):
    return {'action':'pause','reason':'preview only'}
"""
    z=bridge.api('/ego/estimator/plugin',dict(action='install',name='preview',revision=0,source=hooks))
    assert z['active'] and len(z['hooks'])==3
    wp={'gripper':'open'} if bridge.group not in DUAL_ARM else {'gripper_left':'open'}
    q=bridge.api('/ego/predict',dict(skill='move_arms',params=dict(waypoints=[wp])))
    assert q['feasible'],q['issues']
    print('no-motion PASS',bridge.hooks.status()['stats'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=('libero','robocasa',*DUAL_ARM))
    p.add_argument('port',type=int)
    p.add_argument('services',type=Path)
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(a.services,a.folder/'services.toml')
    b=Bridge(a.folder,a.port,a.group)
    try:verify(b)
    finally:b.hooks.close()


if __name__=='__main__':main()
