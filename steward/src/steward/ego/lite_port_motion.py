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
        self.mobile = bool((p.get('base') or {}).get('mobile', False))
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
DUAL_ARM = ('robotwin', 'robodojo')
GUIDES={
    'robodojo':('Two fixed ARX X5 arms. +X right, +Y forward, +Z up. Use tcp_left and/or tcp_right for grasp '
                'centers (xyz, q for orientation, yaw_rad for vertical fingers with jaw opening along +Y at zero yaw). '
                'Alternatively send joints L_joint1..6 and R_joint1..6 in radians. gripper_left and gripper_right '
                'accept open, close or a fraction (1 open). Each waypoint advances one 25 Hz action. Omit ticks. '
                'Repeat targets to settle and verify measured opening. '),
    'libero':('Fixed Panda. Waypoint fields tcp (grasp center), gripper, ticks (1..400 at 20 Hz; auto-scaled from motion distance when omitted). '
              'tcp accepts xyz for vertical jaws, optional yaw_rad about +Z, q for arbitrary grip-site orientation, or 4x4 transform. '
              'Vertical default has local +Z down and local Y jaw opening along odometry X. '
              'Finger encoder gap is evidence only. Close and allow time to settle. '),
    'robotwin':('Fixed dual arm. Waypoint fields tcp_left and/or tcp_right for the grasp centers (position-only IK for xyz, '
                'yaw_rad for vertical fingers with jaw opening along +Y rotated by yaw, or q for full orientation; local +X points down fingers, Y is jaw opening), '
                'gripper_left/right (open,close or fraction 1 open), or joints map such as L_joint1, R_joint2 in radians instead of that arm TCP. '
                'Each waypoint sends one official synchronous action; gripper settling can cost additional actions. No ticks parameter. '
                'Hooks operate at action boundaries. Measured poses use fixed base axes +X forward +Y left. '),
    'robocasa':('Mobile Panda. Waypoint fields tcp (FULL 6-DoF 3D target: [x,y,z], {p,q}, {p,approach,jaw_axis}, {key,offset_m}, or 4x4 transform; '
                'instead of raw q, prefer semantic orientation: approach:[ax,ay,az] finger-pointing direction in odom + optional jaw_axis:[jx,jy,jz] finger opening/closing axis perpendicular to bar/handle, '
                'e.g. approach:[0,0,-1], jaw_axis:[0,1,0] to straddle an X-aligned bar from above, or approach:[1,0,0], jaw_axis:[0,1,0] for horizontal grasp), '
                'base:[x,y,yaw] for pivot odometry, or planar joints:{lift,reach,wrist_yaw,wrist_pitch,wrist_roll}, '
                'plus optional gripper, keep_arm:true (on gripper commands to preserve the active arm target), '
                'mode ("arrival" default, "contact" to push/pull drawers/doors/racks against resistance without stall-cancel, '
                'or "dwell" for sustained press for exact ticks), stop_on_contact_n (Newtons; stops waypoint cleanly when ee_contact.net_force_n reaches threshold), '
                'and ticks (1..400 at 20 Hz; auto-scaled from motion distance when omitted). '
                'Every job returns postcondition.contact_summary (peak_net_force_n, mean_net_force_n, final_net_force_xyz, in_contact_ticks, finger_contact_both, stopped_on_contact). '
                'Full 3D tcp works anywhere within arm reach (~0.95 m from shoulder, z in [0.40, 2.25] m) — no need to move the mobile base for small sideways adjustments; '
                'you may chain base followed by tcp in one waypoint sequence (the base waypoint automatically gates arrival before the arm moves). '
                'A changed gripper command itself can advance up to 20 extra official steps. ')
}
PLANAR={'lift','reach','wrist_yaw','wrist_roll','wrist_pitch'}
VALID_MOTION_MODES=('arrival','strict_arrival','contact','dwell')
ROBOCASA_LATERAL_TOLERANCE_M=0.01
ROBOCASA_MAX_HORIZONTAL_REACH_M=0.95
ROBOCASA_MIN_Z_M=0.40
ROBOCASA_MAX_Z_M=2.25
MAX_ASYNC_TICKS=400
DEFAULT_MOTION_BUDGET_CONFIG={
    'base_mps':0.30,
    'base_radps':0.50,
    'arm_mps':0.10,
    'arm_radps':0.50,
    'safety_factor':1.5,
    'settle_seconds':0.5,
    'gripper_settle_seconds':0.5,
    'min_ticks':8,
    'max_auto_ticks':MAX_ASYNC_TICKS,
}
ROBOCASA_MOTION_BUDGET_CONFIG={
    'base_mps':0.35,
    'base_radps':0.85,
    'arm_mps':0.20,
    'arm_radps':1.00,
    'safety_factor':1.35,
    'settle_seconds':0.35,
    'gripper_settle_seconds':0.4,
    'min_ticks':8,
    'max_auto_ticks':120,
}


def wrap_pi(angle:float)->float:
    return math.atan2(math.sin(angle),math.cos(angle))


def _tcp_cmd_to_odom_matrix(tcp_cmd,odom=None)->np.ndarray:
    if isinstance(tcp_cmd,dict):
        t_local=rigid(tcp_cmd['position'],rotation(tcp_cmd['orientation']))
        if tcp_cmd.get('frame')=='base' and isinstance(odom,dict) and all(k in odom for k in ('x','y','yaw')):
            return base_pose(odom)@t_local
        return t_local
    return np.asarray(tcp_cmd,dtype=float)


def estimate_motion_ticks(cmd:dict,ref_state:dict,control_hz:float=20.0,config:dict|None=None)->dict:
    cfg=dict(DEFAULT_MOTION_BUDGET_CONFIG)
    if config:
        cfg.update(config)
    hz=number(control_hz)
    if hz<=0:
        raise ValueError('control_hz must be positive')
    ref=ref_state or {}

    base_time=0.0
    has_base='base' in cmd and cmd['base'] is not None
    if has_base:
        tb=cmd['base']
        odom=ref.get('odometry') or {}
        ax=float(odom.get('x',tb[0]))
        ay=float(odom.get('y',tb[1]))
        ayaw=float(odom.get('yaw',tb[2]))
        dist_xy=math.hypot(float(tb[0])-ax,float(tb[1])-ay)
        dyaw=abs(wrap_pi(float(tb[2])-ayaw))
        base_time=max(dist_xy/float(cfg['base_mps']),dyaw/float(cfg['base_radps']))

    arm_time=0.0
    has_tcp='tcp' in cmd and cmd['tcp'] is not None
    if has_tcp:
        target_m=_tcp_cmd_to_odom_matrix(cmd['tcp'],ref.get('odometry'))
        ref_tcp=ref.get('tcp')
        if ref_tcp is not None:
            ref_m=pose(ref_tcp) if isinstance(ref_tcp,dict) else np.asarray(ref_tcp,dtype=float)
            tcp_dist=float(np.linalg.norm(target_m[:3,3]-ref_m[:3,3]))
            r_rel=ref_m[:3,:3].T@target_m[:3,:3]
            tcp_rot=float(Rotation.from_matrix(r_rel).magnitude())
            arm_time=max(arm_time,tcp_dist/float(cfg['arm_mps']),tcp_rot/float(cfg['arm_radps']))
        elif isinstance(cmd['tcp'],dict) and cmd['tcp'].get('frame')=='base':
            ref_j=ref.get('joints') or {}
            if 'lift' in ref_j and 'reach' in ref_j:
                ref_p_base=np.array([0.21+float(ref_j['reach']),0.0,float(ref_j['lift'])],dtype=float)
                tcp_dist=float(np.linalg.norm(np.asarray(cmd['tcp']['position'],dtype=float)-ref_p_base))
                arm_time=max(arm_time,tcp_dist/float(cfg['arm_mps']))

    target_j=cmd.get('joints') or {}
    has_joints=bool(target_j)
    if has_joints:
        ref_j=ref.get('joints') or {}
        if set(target_j)&PLANAR:
            dlift=float(target_j['lift'])-float(ref_j.get('lift',target_j['lift'])) if 'lift' in target_j else 0.0
            dreach=float(target_j['reach'])-float(ref_j.get('reach',target_j['reach'])) if 'reach' in target_j else 0.0
            tcp_dist=math.hypot(dlift,dreach)
            # Reconstruct exact 3D wrist rotation magnitude (including implicit 0.0 pitch/roll reset on RoboCasa planar cmds)
            cur_y=float(ref_j.get('wrist_yaw',0.0))
            cur_p=float(ref_j.get('wrist_pitch',0.0))
            cur_r=float(ref_j.get('wrist_roll',0.0))
            tgt_y=float(target_j.get('wrist_yaw',cur_y))
            tgt_p=float(target_j.get('wrist_pitch',0.0))
            tgt_r=float(target_j.get('wrist_roll',0.0))
            r0=Rotation.from_euler('ZYX',[cur_y,cur_p,cur_r]).as_matrix()
            r1=Rotation.from_euler('ZYX',[tgt_y,tgt_p,tgt_r]).as_matrix()
            tcp_rot=float(Rotation.from_matrix(r0.T@r1).magnitude())
            arm_time=max(arm_time,tcp_dist/float(cfg['arm_mps']),tcp_rot/float(cfg['arm_radps']))
        else:
            max_j=max((abs(float(v)-float(ref_j.get(k,v))) for k,v in target_j.items()),default=0.0)
            arm_time=max(arm_time,max_j/float(cfg['arm_radps']))

    has_arm=has_tcp or has_joints
    has_gripper='gripper' in cmd and cmd['gripper'] is not None
    motion_time=max(base_time,arm_time)
    if has_gripper and not has_base and not has_arm:
        motion_time+=float(cfg.get('gripper_settle_seconds',0.5))

    estimated_seconds=float(cfg['settle_seconds'])+float(cfg['safety_factor'])*motion_time
    raw_ticks=math.ceil(hz*estimated_seconds-1e-9)
    min_ticks=int(cfg['min_ticks'])
    max_auto_ticks=int(cfg['max_auto_ticks'])
    clamped_ticks=max(min_ticks,min(max_auto_ticks,raw_ticks))
    return dict(
        ticks=int(clamped_ticks),
        estimated_seconds=round(float(estimated_seconds),4),
        budget_source='auto',
        budget_clamped=bool(raw_ticks>max_auto_ticks),
    )


class LateralAlignmentError(ValueError):
    """Raised when a RoboCasa TCP target exceeds the forward-axis lateral margin."""

    def __init__(self,message:str,diagnostics:dict):
        super().__init__(message)
        self.diagnostics=diagnostics


class ReachabilityError(ValueError):
    """Raised when a waypoint violates calibrated workspace reachability bounds."""

    def __init__(self, message: str, waypoint_index: int, constraints: list, precheck: dict | None = None):
        super().__init__(message)
        self.waypoint_index = int(waypoint_index)
        self.constraints = [dict(c, waypoint_index=int(waypoint_index)) for c in (constraints or [])]
        self.precheck = precheck


def _load_reachability_precheck():
    import importlib.util
    helper_path = Path(__file__).resolve().parents[3] / "experiments/agentic/hooks/geometry_helpers.py"
    spec = importlib.util.spec_from_file_location("_steward_geometry_helpers", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load geometry_helpers from {helper_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reachability_precheck


_REACHABILITY_PRECHECK = None


def reachability_precheck(target_odom, T_odom_base, limits=None):
    global _REACHABILITY_PRECHECK
    if _REACHABILITY_PRECHECK is None:
        _REACHABILITY_PRECHECK = _load_reachability_precheck()
    return _REACHABILITY_PRECHECK(target_odom, T_odom_base, limits)


def diagnose_robocasa_lateral(odom,target_p,tolerance_m:float=ROBOCASA_LATERAL_TOLERANCE_M)->dict:
    p=np.asarray(target_p,dtype=float)
    local=np.linalg.inv(base_pose(odom))@np.r_[p[:3],1.]
    forward_m=float(local[0])
    lateral_m=float(local[1])
    lateral_mm=lateral_m*1000.0
    tolerance_mm=float(tolerance_m)*1000.0
    excess_mm=max(0.0,abs(lateral_mm)-tolerance_mm)
    yaw=float(odom['yaw'])
    dx=-math.sin(yaw)*lateral_m
    dy=math.cos(yaw)*lateral_m
    delta_yaw=math.atan2(lateral_m,forward_m)
    return dict(
        within_tolerance=abs(lateral_m)<=tolerance_m,
        forward_offset_m=round(forward_m,4),
        lateral_offset_m=round(lateral_m,4),
        lateral_offset_mm=round(lateral_mm,2),
        tolerance_mm=round(tolerance_mm,2),
        excess_mm=round(excess_mm,2),
        direction='left' if lateral_m>0 else ('right' if lateral_m<0 else 'aligned'),
        suggested_base_shift_m=[round(dx,4),round(dy,4)],
        suggested_base_pose_shift=[round(float(odom['x'])+dx,4),round(float(odom['y'])+dy,4),round(yaw,4)],
        suggested_base_yaw_delta_rad=round(delta_yaw,4),
        suggested_base_yaw_rad=round(yaw+delta_yaw,4),
    )


def orient_from_vectors(approach, jaw_axis=None, *, group: str = 'robocasa', base_yaw: float = 0.0, ref_rot=None) -> np.ndarray:
    """Build a right-handed 3x3 rotation matrix in odometry frame from semantic approach & jaw_axis vectors.

    RoboCasa PandaOmron: local +Z = approach (finger pointing), local +X = jaw_axis (actual finger slide axis
    verified from gripper0_right_leftfinger origin R[:,1]=[-1,0,0]), local +Y = local +Z x local +X
    (matches TOOL_DOWN when approach=[0,0,-1], jaw_axis=[0,1,0]).
    LIBERO: local +Z = approach, local +Y = jaw_axis, local +X = local +Y x local +Z.
    RoboTwin: local +X = approach, local +Y = jaw_axis, local +Z = local +X x local +Y.
    When ref_rot (current TCP 3x3 rotation) is given, picks the 180-deg symmetric jaw sign (+j vs -j)
    closest to ref_rot to avoid unnecessary wrist-roll joint limits.
    """
    a = np.asarray(vector(approach, 3), dtype=np.float64)
    an = float(np.linalg.norm(a))
    if an < 1e-6:
        raise ValueError('approach vector must be non-zero')
    a = a / an
    if jaw_axis is not None:
        j_raw = np.asarray(vector(jaw_axis, 3), dtype=np.float64)
    else:
        cand = np.array([-math.sin(base_yaw), math.cos(base_yaw), 0.0], dtype=np.float64) if group == 'robocasa' else np.array([math.cos(base_yaw), math.sin(base_yaw), 0.0], dtype=np.float64)
        if abs(float(np.dot(cand, a))) > 0.9:
            cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(cand, a))) > 0.9:
                cand = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        j_raw = cand
    j_orth = j_raw - float(np.dot(j_raw, a)) * a
    jn = float(np.linalg.norm(j_orth))
    if jn < 1e-4:
        raise ValueError('jaw_axis must not be parallel to approach')
    j = j_orth / jn

    def _build(jv):
        if group == 'robotwin':
            return np.column_stack([a, jv, np.cross(a, jv)])
        if group == 'robocasa':
            return np.column_stack([jv, np.cross(a, jv), a])
        return np.column_stack([np.cross(jv, a), jv, a])

    r_pos = _build(j)
    if ref_rot is not None:
        ref = np.asarray(ref_rot, dtype=np.float64)
        if ref.shape == (3, 3) and np.all(np.isfinite(ref)):
            r_neg = _build(-j)
            if float(np.trace(ref.T @ r_neg)) > float(np.trace(ref.T @ r_pos)):
                return r_neg
    return r_pos


def request(v,tracks,*,group:str='robocasa',base_yaw:float=0.0,ref_rot=None):
    if isinstance(v,list) and len(v)==4 and isinstance(v[0],list):
        t=np.asarray([vector(x,4) for x in v])
        if not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-4) or np.linalg.det(t[:3,:3])<.999:
            raise ValueError('expected rigid 4x4 transform')
        v=xyzq(t)
    if isinstance(v,list):v={'p':v}
    if not isinstance(v,dict) or set(v)-{'key','offset_m','p','q','yaw_rad','approach','jaw_axis'}:
        raise ValueError('invalid TCP. Use xyz, {p, q}, {p, yaw_rad}, or {p, approach, jaw_axis}.')
    has_q = 'q' in v
    has_yaw = 'yaw_rad' in v
    has_sem = ('approach' in v) or ('jaw_axis' in v)
    if sum((has_q, has_yaw, has_sem)) > 1:
        raise ValueError('choose at most one of q, yaw_rad, or approach/jaw_axis')
    if 'key' in v:
        if 'p' in v:raise ValueError('choose p or key')
        track=next((t for t in tracks if t['key']==v['key'] and t['state']=='measured'),None)
        if not track:raise ValueError('track missing or stale. Remeasure using ego_run_python.')
        p=np.array(track['center_m'])+vector(v.get('offset_m',[0.,0.,0.]))
    else:
        if 'offset_m' in v:raise ValueError('offset_m requires key')
        p=np.array(vector(v.get('p')))
    if has_sem:
        q = orient_from_vectors(v.get('approach', [0.0, 0.0, -1.0]), v.get('jaw_axis'), group=group, base_yaw=base_yaw, ref_rot=ref_rot)
        return p, q, None
    q=rotation(vector(v['q'],4)) if has_q else None
    return p,q,number(v['yaw_rad']) if has_yaw else None


def prepare(robot,waypoints,tracks):
    if not isinstance(waypoints,list) or not 1<=len(waypoints)<=40:raise ValueError('supply 1..40 waypoints')
    st=robot.state()
    q=st['joints'].copy()
    cur_ref_state={
        'joints':dict(st.get('joints') or {}),
        'odometry':dict(st.get('odometry') or {}),
    }
    if 'tcp' in st:
        cur_ref_state['tcp']=dict(st['tcp']) if isinstance(st['tcp'],dict) else st['tcp']
    rig=robot.rig
    plans=[]
    moved=False
    for i,wp in enumerate(waypoints):
        if not isinstance(wp,dict):raise ValueError('each waypoint must be an object')
        params=wp.copy();cmd={};errors={}
        twin=robot.group in DUAL_ARM
        mode=params.pop('mode','arrival')
        if not isinstance(mode,str) or mode not in VALID_MOTION_MODES:
            raise ValueError(f'invalid mode {mode!r}; expected one of {list(VALID_MOTION_MODES)}')
        keep_arm=params.pop('keep_arm',False)
        if not isinstance(keep_arm,bool):
            raise ValueError('keep_arm must be a boolean')
        stop_on_contact_n=params.pop('stop_on_contact_n',None)
        if stop_on_contact_n is not None:
            if not isinstance(st.get('ee_contact'),dict):
                raise ValueError('stop_on_contact_n requires ee_contact telemetry from the robot port')
            stop_on_contact_n=number(stop_on_contact_n)
            if not 0.5<=stop_on_contact_n<=200.0:
                raise ValueError('stop_on_contact_n must be between 0.5 and 200.0 N')
        abort_on_stall=params.pop('abort_on_stall',False)
        if not isinstance(abort_on_stall,bool):
            raise ValueError('abort_on_stall must be a boolean')
        require_hold=params.pop('require_hold',False)
        if not isinstance(require_hold,bool):
            raise ValueError('require_hold must be a boolean')
        has_explicit_ticks='ticks' in params
        explicit_ticks=params.pop('ticks',None)
        if twin:
            ticks=1 if not has_explicit_ticks else explicit_ticks
            if type(ticks)!=int or ticks!=1:raise ValueError('invalid ticks for this port')
        elif has_explicit_ticks:
            if type(explicit_ticks)!=int or not 1<=explicit_ticks<=MAX_ASYNC_TICKS:raise ValueError('invalid ticks for this port')
            ticks=explicit_ticks
        for k in ('gripper_left','gripper_right') if twin else ('gripper',):
            if k not in params:continue
            g=params.pop(k)
            if g not in ('open','close') and not (twin and 0<=number(g)<=1):raise ValueError('expected open or close')
            if twin:cmd.setdefault('gripper',{})[k[8].upper()]=g
            else:cmd['gripper']=g
        if not twin and 'tcp' not in params and 'p' in params:
            tcp_alias={'p':params.pop('p')}
            if 'q' in params:tcp_alias['q']=params.pop('q')
            if 'yaw_rad' in params:tcp_alias['yaw_rad']=params.pop('yaw_rad')
            elif 'yaw' in params:tcp_alias['yaw_rad']=params.pop('yaw')
            if 'approach' in params:tcp_alias['approach']=params.pop('approach')
            if 'jaw_axis' in params:tcp_alias['jaw_axis']=params.pop('jaw_axis')
            params['tcp']=tcp_alias
        elif not twin and 'tcp' in params and isinstance(params['tcp'],(list,tuple)) and any(k in params for k in ('q','yaw','yaw_rad','approach','jaw_axis')):
            tcp_alias={'p':params.pop('tcp')}
            if 'q' in params:tcp_alias['q']=params.pop('q')
            if 'yaw_rad' in params:tcp_alias['yaw_rad']=params.pop('yaw_rad')
            elif 'yaw' in params:tcp_alias['yaw_rad']=params.pop('yaw')
            if 'approach' in params:tcp_alias['approach']=params.pop('approach')
            if 'jaw_axis' in params:tcp_alias['jaw_axis']=params.pop('jaw_axis')
            params['tcp']=tcp_alias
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
                p,r,yaw=request(params.pop(k),tracks,group='robotwin')
                if yaw is not None:r=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',math.pi/2).as_matrix()
                values,errors[side]=rig.ik(side,q,p,r)
                jointcmd.update(values)
            if jointcmd:
                q.update(jointcmd);cmd['joints']=jointcmd
        elif robot.group=='libero':
            if 'tcp' in params:
                p,r,yaw=request(params.pop('tcp'),tracks,group='libero')
                if r is None:r=Rotation.from_euler('z',yaw or 0.).as_matrix()@np.array(rig.arm['tcp']['tool_down'])
                cmd['tcp']=rigid(p,r).tolist()
        elif robot.group=='robocasa':
            if 'base' in params:
                cmd['base']=vector(params.pop('base'));moved=True
            elif 'tcp' in params:
                odom=cur_ref_state['odometry']
                cur_tcp=cur_ref_state.get('tcp')
                cur_rot=rotation(cur_tcp['q']) if isinstance(cur_tcp,dict) and 'q' in cur_tcp else None
                p,r,yaw=request(params.pop('tcp'),tracks,group='robocasa',base_yaw=float(odom.get('yaw',0.0)),ref_rot=cur_rot)
                if moved:
                    for prev_p in reversed(plans):
                        if 'base' in prev_p.get('command',{}):
                            prev_p['require_arrived']=True
                            break
                t_bp=base_pose(odom)
                if r is None:
                    r_in_base=Rotation.from_euler('z',yaw or 0.).as_matrix()@np.asarray(rig.arm['tcp']['tool_down'],dtype=float)
                    r_odom=t_bp[:3,:3]@r_in_base
                else:
                    r_odom=r
                t_base=np.linalg.inv(t_bp)@rigid(p,r_odom)
                bx,by,bz=float(t_base[0,3]),float(t_base[1,3]),float(t_base[2,3])
                shoulder_x=float(rig.arm.get('tool_offset',0.21))
                pre=reachability_precheck(
                    p,
                    t_bp,
                    limits={
                        'shoulder_x_m':shoulder_x,
                        'max_horizontal_reach_m':ROBOCASA_MAX_HORIZONTAL_REACH_M,
                        'min_z_m':ROBOCASA_MIN_Z_M,
                        'max_z_m':ROBOCASA_MAX_Z_M,
                    },
                )
                if not pre['reachable']:
                    parts=[]
                    for c in pre['constraints']:
                        if c['name']=='horizontal_reach_m':
                            parts.append(
                                f"TCP target out of Panda 3D arm reach: horizontal distance {c['measured']:.3f} m from shoulder "
                                f"exceeds {c['limit']:.2f} m (base-frame xyz=[{bx:.3f}, {by:.3f}, {bz:.3f}]); {c['suggestion']}"
                            )
                        else:
                            parts.append(
                                f"TCP target z={bz:.3f} m out of Panda vertical reach "
                                f"[{ROBOCASA_MIN_Z_M:.2f}, {ROBOCASA_MAX_Z_M:.2f}] m "
                                f"(base-frame xyz=[{bx:.3f}, {by:.3f}, {bz:.3f}]); {c['suggestion']}"
                            )
                    raise ReachabilityError('; '.join(parts), waypoint_index=i, constraints=pre['constraints'], precheck=pre)
                q_base=np.roll(Rotation.from_matrix(t_base[:3,:3]).as_quat(),1)
                q_base=q_base/float(np.linalg.norm(q_base))
                if q_base[0]<0:
                    q_base=-q_base
                cmd['tcp']={
                    'action':'move_tcp',
                    'frame':'base',
                    'position':[bx,by,bz],
                    'orientation':[float(v) for v in q_base],
                }
            else:
                j=params.pop('joints',{})
                if not isinstance(j,dict) or set(j)-PLANAR:raise ValueError('check planar joint names')
                if j:cmd['joints']={k:number(v) for k,v in j.items()}
        if keep_arm and robot.group=='robocasa' and 'gripper' in cmd:
            cmd['keep_arm']=True
        if params or not cmd:raise ValueError(f'waypoint {i} missing command or unknown fields {list(params)}. Check motionAPI.')
        if twin:
            budget_source='explicit' if has_explicit_ticks else 'synchronous'
            estimated_seconds=None
            budget_clamped=False
        elif has_explicit_ticks:
            budget_source='explicit'
            estimated_seconds=round(ticks/20.0,4)
            budget_clamped=False
        else:
            budget_cfg=ROBOCASA_MOTION_BUDGET_CONFIG if robot.group=='robocasa' else None
            budget=estimate_motion_ticks(cmd,cur_ref_state,config=budget_cfg)
            ticks=budget['ticks']
            budget_source=budget['budget_source']
            estimated_seconds=budget['estimated_seconds']
            budget_clamped=budget['budget_clamped']
        if 'base' in cmd:
            cur_ref_state['odometry']=dict(x=float(cmd['base'][0]),y=float(cmd['base'][1]),yaw=float(cmd['base'][2]))
        if 'tcp' in cmd:
            cur_ref_state['tcp']=xyzq(_tcp_cmd_to_odom_matrix(cmd['tcp'],cur_ref_state.get('odometry')))
        if 'joints' in cmd:
            cur_ref_state['joints'].update({k:float(v) for k,v in cmd['joints'].items()})
        plans.append(dict(
            command=cmd,
            ticks=ticks,
            mode=mode,
            stop_on_contact_n=stop_on_contact_n,
            abort_on_stall=abort_on_stall,
            require_hold=require_hold,
            ik=errors,
            budget_source=budget_source,
            estimated_seconds=estimated_seconds,
            budget_clamped=budget_clamped,
        ))
    return plans
