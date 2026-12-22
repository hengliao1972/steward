"""Body kinematics and waypoint validation from Steward's public profiles only."""
from __future__ import annotations

import json, math, os, re
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def number(v):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError('expected finite number')
    return float(v)


def vector(v, n=3):
    if not isinstance(v,list) or len(v)!=n:
        raise ValueError(f'expected {n} numbers')
    return [number(x) for x in v]


def rigid(p=(0,0,0), r=None):
    t=np.eye(4)
    t[:3,3]=p
    if r is not None:
        t[:3,:3]=r
    return t


def rotation(q):
    return Rotation.from_quat(np.roll(q,-1)).as_matrix()


def xyzq(m):
    return dict(p=m[:3,3].tolist(),q=np.roll(Rotation.from_matrix(m[:3,:3]).as_quat(),1).tolist())


def pose(d):
    return rigid(d['p'],rotation(d['q']))


def base_pose(odom):
    return rigid([odom['x'],odom['y'],0],Rotation.from_euler('z',odom['yaw']).as_matrix())


class Rig:
    def __init__(self,body):
        if not re.fullmatch('[a-zA-Z0-9_-]+',body):raise ValueError('invalid body')
        source = Path(os.environ.get("STEWARD_SOURCE", Path(__file__).resolve().parents[3]))
        self.profile = p = json.loads((source / "embodiments/generated" / (body + ".yaml")).read_text(encoding="utf8"))
        self.arm=p['arms'][0]
        self.links={l['body']:l for l in p['links']}
        self.fixed={k:pose(v['origin']) for k,v in self.links.items()}
        self.tips={key:(v['link'],pose(v)) for key,v in p['kinematics']['tcp'].items() if key.startswith('tcp')}
        self.cams={c['id']:c for c in p['cameras']}
        self.routes={}

    def chain(self,body):
        if body not in self.routes:
            parent=self.links[body]['parent']
            self.routes[body]=(self.chain(parent) if parent else [])+[body]
        return self.routes[body]

    def fk(self,body,joints,odom=None):
        out=np.eye(4) if odom is None else base_pose(odom)
        for name in self.chain(body):
            out=out@self.fixed[name]
            for j in self.links[name]['joints']:
                v=float(joints.get(j['name'],0.))
                if v:
                    delta=v*np.asarray(j['axis'])
                    if j['type']=='prismatic':out=out@rigid(delta)
                    else:
                        r=Rotation.from_rotvec(delta).as_matrix()
                        a=np.asarray(j['anchor'])
                        out=out@rigid(a-r@a,r)
        return out

    def tip(self,key,q,odom=None):
        body,offset=self.tips[key]
        return self.fk(body,q,odom)@offset

    def ik(self,side,q,target,orient):
        chain=self.arm['chains'][side]
        seed=np.array([q[j] for j in chain])
        limits=np.array([self.arm['limits'][j] for j in chain],float).T
        def residual(v):
            tcp=self.tip('tcp_'+side,q|dict(zip(chain,v)))
            e=tcp[:3,3]-target
            e_rot=(tcp[:3,:3]-orient).ravel() if orient is not None else np.empty(0)
            return np.r_[e,.06*e_rot,.0006*(v-seed)]
        # Only solve for the requested pose. Don't move the target or choose a grip site.
        starts=(seed,seed+np.array([0,.6,-.6,.3,0,0]),seed+np.array([0,-.6,.6,-.3,0,0]))
        best=None
        for start in starts:
            sol=least_squares(residual,np.clip(start,*limits),bounds=limits,max_nfev=75,ftol=1e-7)
            if best is None or sol.cost<best.cost:best=sol
            if np.linalg.norm(sol.fun[:3])<.002 and np.linalg.norm(sol.fun[3:-6])<.004:break
        dist=np.linalg.norm(best.fun[:3])
        angular=0 if orient is None else 2*math.asin(min(1,np.linalg.norm(best.fun[3:-6])/(.12*math.sqrt(2))))
        if dist>.009 or angular>.14:
            raise ValueError(f'{side} IK residual {dist:.3f} m, {angular:.3f} rad. Try alternate orientation, position-only or joints.')
        return {name:float(v) for name,v in zip(chain,best.x)},dict(position_m=float(dist),angle_rad=float(angular) if orient is not None else None)


COMMON=('All poses are absolute in odometry metres, +Z up, radians, quaternion [w,x,y,z]. '
        'Provide 1..40 explicit waypoints. A target may be a xyz list, or {p:[x,y,z],q:[w,x,y,z]}, '
        'or {key:"published_key",offset_m:[dx,dy,dz]} referencing your fresh track. '
        'Optional q or yaw_rad. Gripper strings open/close. Goals stay latched. '
        'No automatic object classification or avoidance. Reobserve after contact.')
GUIDES={
    'libero':('Fixed Panda. Waypoint fields tcp (grasp center), gripper, ticks (1..100 default 8 at 20 Hz). '
              'tcp accepts xyz for vertical jaws, optional yaw_rad about +Z, q for arbitrary grip-site orientation, or 4x4 transform. '
              'Vertical default has local +Z down and local Y jaw opening along odometry X. '
              'Finger encoder gap is evidence only. Close and allow time to settle. '),
    'robotwin':('Fixed dual arm. Waypoint fields tcp_left and/or tcp_right for the grasp centers (position-only IK for xyz, '
                'yaw_rad for vertical fingers with jaw opening along +Y rotated by yaw, or q for full orientation; local +X points down fingers, Y is jaw opening), '
                'gripper_left/right (open,close or fraction 1 open), or joints map such as L_joint1, R_joint2 in radians instead of that arm TCP. '
                'Each waypoint sends one official synchronous action; gripper settling can cost additional actions. No ticks parameter. '
                'Hooks operate at action boundaries. Measured poses use fixed base axes +X forward +Y left. '),
    'robocasa':('Mobile Panda. Waypoint fields base:[x,y,yaw] for pivot odometry or joints:{lift,reach,wrist_yaw,wrist_pitch,wrist_roll} for arm, '
                'optional gripper and ticks (1..100 default 8 at 20 Hz). Move base separately before arm. '
                'TCP is constrained to base forward axis at 0.21+reach metres from pivot, lift metres above floor. '
                'Use base pose and target for alignment; no automatic driving. Optional tcp instead of joints if already aligned within 10 mm. '
                'TCP angles use yaw_rad around +Z relative to base, vertical tool by default, jaws along forward axis. '
                'A changed gripper command itself can advance up to 20 extra official steps. ')
}
PLANAR={'lift','reach','wrist_yaw','wrist_roll','wrist_pitch'}


def request(v,tracks):
    if isinstance(v,list) and len(v)==4 and isinstance(v[0],list):
        t=np.asarray([vector(x,4) for x in v])
        if not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-4) or np.linalg.det(t[:3,:3])<.999:
            raise ValueError('expected rigid 4x4 transform')
        v=xyzq(t)
    if isinstance(v,list):v={'p':v}
    if not isinstance(v,dict) or set(v)-{'key','offset_m','p','q','yaw_rad'} or ('q' in v and 'yaw_rad' in v):
        raise ValueError('invalid TCP. Use xyz or {p, q} or {p,yaw_rad}.')
    if 'key' in v:
        if 'p' in v:raise ValueError('choose p or key')
        track=next((t for t in tracks if t['key']==v['key'] and t['state']=='measured'),None)
        if not track:raise ValueError('track missing or stale. Remeasure using ego_run_python.')
        p=np.array(track['center_m'])+vector(v.get('offset_m',[0.,0.,0.]))
    else:
        if 'offset_m' in v:raise ValueError('offset_m requires key')
        p=np.array(vector(v.get('p')))
    q=rotation(vector(v['q'],4)) if 'q' in v else None
    return p,q,number(v['yaw_rad']) if 'yaw_rad' in v else None


def prepare(robot,waypoints,tracks):
    if not isinstance(waypoints,list) or not 1<=len(waypoints)<=40:raise ValueError('supply 1..40 waypoints')
    st=robot.state()
    q=st['joints'].copy()
    rig=robot.rig
    plans=[]
    moved=False
    for i,wp in enumerate(waypoints):
        if not isinstance(wp,dict):raise ValueError('each waypoint must be an object')
        params=wp.copy();cmd={};errors={}
        twin=robot.group=='robotwin'
        ticks=params.pop('ticks',1 if twin else 8)
        if type(ticks)!=int or not 1<=ticks<=(1 if twin else 100):raise ValueError('invalid ticks for this port')
        for k in ('gripper_left','gripper_right') if twin else ('gripper',):
            if k not in params:continue
            g=params.pop(k)
            if g not in ('open','close') and not (twin and 0<=number(g)<=1):raise ValueError('expected open or close')
            if twin:cmd.setdefault('gripper',{})[k[8].upper()]=g
            else:cmd['gripper']=g
        if twin:
            joints=params.pop('joints',{})
            if not isinstance(joints,dict):raise ValueError('joints must map names to radians')
            jointcmd={}
            for key,v in joints.items():
                name=robot.id.get('aliases',{}).get(key,key)
                if name not in robot.id['joints']:raise ValueError('invalid joint '+key)
                lo,hi=rig.arm['limits'][name]
                if not lo<=number(v)<=hi:raise ValueError('joint limit '+name)
                jointcmd[name]=v
            for side,k in [('L','tcp_left'),('R','tcp_right')]:
                if k not in params:continue
                if set(rig.arm['chains'][side])&set(jointcmd):raise ValueError('choose TCP or joints for this arm')
                p,r,yaw=request(params.pop(k),tracks)
                if yaw is not None:r=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',math.pi/2).as_matrix()
                values,errors[side]=rig.ik(side,q,p,r)
                jointcmd.update(values)
            if jointcmd:
                q.update(jointcmd);cmd['joints']=jointcmd
        elif robot.group=='libero':
            if 'tcp' in params:
                p,r,yaw=request(params.pop('tcp'),tracks)
                if r is None:r=Rotation.from_euler('z',yaw or 0.).as_matrix()@np.array(rig.arm['tcp']['tool_down'])
                cmd['tcp']=rigid(p,r).tolist()
        elif robot.group=='robocasa':
            if 'base' in params:
                cmd['base']=vector(params.pop('base'));moved=True
            elif 'tcp' in params:
                if moved:raise ValueError('recheck base odometry before predicting tcp')
                p,r,yaw=request(params.pop('tcp'),tracks)
                if r is not None:raise ValueError('use planar wrist angles instead of q')
                local=np.linalg.inv(base_pose(st['odometry']))@np.r_[p,1.]
                if abs(local[1])>.01:raise ValueError(f'off forward axis by {local[1]:.3f} m, align base first')
                cmd['joints']=dict(lift=float(p[2]),reach=float(local[0]-rig.arm['tool_offset']),wrist_yaw=yaw or 0.,wrist_pitch=0.,wrist_roll=0.)
            else:
                j=params.pop('joints',{})
                if not isinstance(j,dict) or set(j)-PLANAR:raise ValueError('check planar joint names')
                if j:cmd['joints']={k:number(v) for k,v in j.items()}
        if params or not cmd:raise ValueError(f'waypoint {i} missing command or unknown fields {list(params)}. Check motionAPI.')
        plans.append(dict(command=cmd,ticks=ticks,ik=errors))
    return plans
