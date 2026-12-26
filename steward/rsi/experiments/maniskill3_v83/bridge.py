"""ManiSkill's native absolute pose port for a single RSI session. Only encoder and camera input."""
import os, time, threading
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from steward.math3d import quat_from_matrix, matrix_from_quat
from steward.world.maniskill_control import _agent_link

def panda_chain():
    """Read the loaded Panda joint chain, ending at the controller TCP."""
    path = Path(os.environ['RSI_PANDA_URDF'])
    by_child={j.find('child').get('link'):j for j in ET.parse(path).findall('joint')}
    chain=[]
    child='panda_hand_tcp'
    vec=lambda field,key:np.fromstring(field.get(key,'0 0 0'),sep=' ')
    while child!='panda_link0':
        j=by_child[child]
        origin=j.find('origin')
        T=np.eye(4)
        T[:3,3]=vec(origin,'xyz')
        T[:3,:3]=Rotation.from_euler('xyz',vec(origin,'rpy')).as_matrix()
        axis=vec(j.find('axis'),'xyz') if j.get('type')=='revolute' else None
        chain.append((j.get('name'),T,axis))
        child=j.find('parent').get('link')
    return list(reversed(chain))

CHAIN=panda_chain()
def fk(joints):
    """Return the base-relative control pose from arm encoder positions."""
    T=np.eye(4)
    for name, base, axis in CHAIN:
        T=T @ base
        if axis is not None:
            T[:3,:3]=T[:3,:3] @ Rotation.from_rotvec(axis*joints[name]).as_matrix()
    return T

def connect(url):
    """Adapt RSI TCP and hold commands to the installed ManiSkill robot port."""
    link=_agent_link(url,threading.Event())
    raw_id,raw_proprio,raw_command=link.identity,link.proprioception,link.command
    assert raw_id()['embodiment']=='maniskill3-panda'
    target=None
    def read():
        sample=raw_proprio()
        T=fk(sample['joints'])
        pose={'p':T[:3,3].tolist(), 'q':list(map(float,quat_from_matrix(T[:3,:3])))}
        sample['tcpInBase']=pose
        sample['tcpAtTarget']=bool(target is None or (
            np.linalg.norm(target[:3,3]-T[:3,3])<.005 and
            Rotation.from_matrix(target[:3,:3].T@T[:3,:3]).magnitude()<.03))
        for g in sample['grippers'].values():
            g['openingM']=sum(map(abs,g['fingerQpos']))
        return sample
    def write(cmd):
        nonlocal target
        if 'tcp' in cmd or cmd.get('tcpHold'):
            if 'tcp' in cmd:
                p=cmd['tcp']
                assert p['action']=='move_tcp' and p['frame']=='base'
                target=np.eye(4)
                target[:3,:3]=matrix_from_quat(p['orientation'])
                target[:3,3]=p['position']
            else:
                target=fk(raw_proprio()['joints'])
            cmd={'tcp':target.tolist()}
        elif list(cmd)==['base'] and np.allclose(cmd['base'], [0.,0.,0.]):
            # Holding a fixed base at its own pose must not create an arm motion.
            return
        print(f"command {time.strftime('%T')} {cmd}", flush=True)
        return raw_command(cmd)
    link.identity=lambda:{**raw_id(),'tcpControl':'absolute'}
    link.command=write
    link.proprioception=read
    link.rgbd_snapshot=link.rgbd
    return link
