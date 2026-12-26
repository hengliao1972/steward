"""Minimal sensor, waypoint and execution bridge for public robot ports."""
from __future__ import annotations

import ast, hashlib, io, itertools, json, math, os, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from urllib.parse import urlsplit, parse_qs, quote

import numpy as np
from steward.ego.perception_python import PythonPerception, public_frame
from steward.ego.point_location import LOCATE, PointLocator
from steward.ego.program_tracks import ProgramTracks
from steward.ego.segmenter import Segmenter
from steward.ego.plus_bench_hooks import Hooks
from port_motion import DUAL_ARM, Rig, base_pose, pose, xyzq, rigid, prepare, rotation, COMMON, GUIDES, LateralAlignmentError

try:
    from .geometry_helpers import depth_to_odom as _depth_to_odom, mask_points_3d as _mask_points_3d
except ImportError:
    try:
        from geometry_helpers import depth_to_odom as _depth_to_odom, mask_points_3d as _mask_points_3d
    except ImportError:
        _depth_to_odom = None
        _mask_points_3d = None

depth_to_odom = _depth_to_odom
mask_points_3d = _mask_points_3d

BASE_POS_TOL_M = 0.008
BASE_YAW_TOL_RAD = 0.011
ARM_POS_TOL_M = 0.01
ARM_ANG_TOL_RAD = 0.05
BASE_SETTLE_POS_M = 0.002
BASE_SETTLE_YAW_RAD = 0.005
ARM_SETTLE_POS_M = 0.002
ARM_SETTLE_ANG_RAD = 0.01
BASE_STALL_POS_M = 0.001
BASE_STALL_YAW_RAD = 0.003
ARM_STALL_POS_M = 0.001
ARM_STALL_ANG_RAD = 0.005
STALL_IMPROVE_EPS = 0.001
STALL_GRACE_TICKS = 20
STALL_MAX_WINDOWS = 4
GRIP_SETTLE_FINGER_M = 0.001
GRIP_MOVE_FINGER_M = 0.0005
GRIP_SETTLE_MIN_TICKS = 4
CONTROL_HZ = 20.0
NOMINAL_BASE_MPS = 0.30
NOMINAL_BASE_RADPS = 0.50
NOMINAL_ARM_MPS = 0.10
NOMINAL_ARM_RADPS = 0.50
BUDGET_SAFETY_FACTOR = 1.5
BUDGET_SETTLE_S = 0.5
MIN_SUGGESTED_TICKS = 8
MAX_SUGGESTED_TICKS = 400
PLANAR_LINEAR = ('lift', 'reach')
PLANAR_ANGULAR = ('wrist_yaw', 'wrist_pitch', 'wrist_roll')


def _wrap_pi(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _rot_angle(r_target, r_actual):
    tr = float(np.trace(np.asarray(r_target, float).T @ np.asarray(r_actual, float)))
    return float(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))


def _prepend_python_library(library, source):
    """Prepend helper library source to user code while keeping any __future__ imports at top."""
    future_lines = []
    seen = set()

    def _strip_future(text):
        kept = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith('from __future__ import '):
                if stripped not in seen:
                    seen.add(stripped)
                    future_lines.append(stripped)
            else:
                kept.append(line)
        return '\n'.join(kept)

    lib_body = _strip_future(library).rstrip()
    src_body = _strip_future(source)
    header = ('\n'.join(future_lines) + '\n') if future_lines else ''
    return header + lib_body + '\n' + src_body


def _lookup_gripper_entry(grippers, side_key):
    if not isinstance(grippers, dict):
        return None, None
    low = str(side_key).lower()
    if low in ('l', 'left', 'gripper_left', 'l_link6'):
        candidates = (side_key, 'L_link6', 'L', 'left', 'gripper_left', 'left_gripper')
    elif low in ('r', 'right', 'gripper_right', 'r_link6'):
        candidates = (side_key, 'R_link6', 'R', 'right', 'gripper_right', 'right_gripper')
    else:
        candidates = (side_key, low)
    for k in candidates:
        if k in grippers and isinstance(grippers[k], dict):
            return k, grippers[k]
    return None, None


def _entry_finger_delta(entry0, entry1):
    if not isinstance(entry0, dict) or not isinstance(entry1, dict):
        return None
    q0, q1 = entry0.get('fingerQpos'), entry1.get('fingerQpos')
    if isinstance(q0, list) and isinstance(q1, list) and len(q0) == len(q1) and q0:
        return float(max(abs(float(a) - float(b)) for a, b in zip(q0, q1)))
    if isinstance(entry0.get('openingM'), (int, float)) and isinstance(entry1.get('openingM'), (int, float)):
        return float(abs(float(entry1['openingM']) - float(entry0['openingM'])))
    if isinstance(entry0.get('driveValue'), (int, float)) and isinstance(entry1.get('driveValue'), (int, float)):
        return float(abs(float(entry1['driveValue']) - float(entry0['driveValue'])))
    return None


def _entry_matches_target(entry, val):
    if not isinstance(entry, dict):
        return False, False
    has_pos_signal = any(
        k in entry and entry[k] is not None
        for k in ('openingM', 'fingerQpos', 'driveValue', 'value')
    )
    if not has_pos_signal:
        return False, False
    if isinstance(val, str) and val in ('open', 'close'):
        expected = 'closed' if val == 'close' else 'open'
        if isinstance(entry.get('openingM'), (int, float)):
            opening = float(entry['openingM'])
            if val == 'close':
                ok = bool(entry.get('holding')) or opening <= 0.06
            else:
                ok = opening >= 0.02
            if entry.get('state') is not None and entry['state'] != expected:
                ok = False
            return True, ok
        if entry.get('state') is not None:
            return True, entry['state'] == expected
        return True, True
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        target = float(val)
        if isinstance(entry.get('driveValue'), (int, float)):
            return True, abs(float(entry['driveValue']) - target) <= 0.15
        if isinstance(entry.get('value'), (int, float)):
            return True, abs(float(entry['value']) - target) <= 0.15
        if isinstance(entry.get('openingM'), (int, float)):
            return True, True
    return False, False


def _gripper_status(cmd, prev_state, cur_state, synchronous=False):
    """Evaluate commanded gripper state and finger motion between consecutive snapshots."""
    if not isinstance(cmd, dict) or 'gripper' not in cmd:
        return None
    grip_cmd = cmd['gripper']
    g0 = prev_state.get('grippers') if isinstance(prev_state, dict) and isinstance(prev_state.get('grippers'), dict) else {}
    g1 = cur_state.get('grippers') if isinstance(cur_state, dict) and isinstance(cur_state.get('grippers'), dict) else {}

    pairs = []
    if isinstance(grip_cmd, dict) and grip_cmd:
        for side_key, val in grip_cmd.items():
            matched_key, entry1 = _lookup_gripper_entry(g1, side_key)
            entry0 = g0.get(matched_key) if matched_key is not None else _lookup_gripper_entry(g0, side_key)[1]
            pairs.append((val, entry0, entry1))
    elif isinstance(grip_cmd, str) and grip_cmd in ('open', 'close'):
        if g1:
            for gk, entry1 in g1.items():
                pairs.append((grip_cmd, g0.get(gk), entry1))
        else:
            pairs.append((grip_cmd, None, None))
    else:
        return dict(measured=False, finger_delta=None, state_match=False,
                    fingers_moving=False, fingers_settled=False, at_target=False)

    measured = True
    state_match = True
    deltas = []
    for val, entry0, entry1 in pairs:
        entry_measured, ok = _entry_matches_target(entry1, val)
        if not entry_measured:
            measured = False
            state_match = False
        elif not ok:
            state_match = False
        d = _entry_finger_delta(entry0, entry1)
        if d is not None:
            deltas.append(d)

    finger_delta = float(max(deltas)) if deltas else None
    fingers_moving = bool(finger_delta is not None and finger_delta > GRIP_MOVE_FINGER_M)
    fingers_settled = bool(measured and finger_delta is not None and finger_delta <= GRIP_SETTLE_FINGER_M)
    at_target = bool(measured and state_match and (synchronous or not fingers_moving))
    return dict(
        measured=measured,
        finger_delta=finger_delta,
        state_match=state_match,
        fingers_moving=fingers_moving,
        fingers_settled=fingers_settled,
        at_target=at_target,
    )


def _resolve_tcp_target(tcp_cmd, state):
    """Resolve commanded TCP (4x4 matrix or RoboCasa SE(3) dict) and current TCP into a common frame."""
    if not isinstance(state, dict):
        return None
    if isinstance(tcp_cmd, dict) and 'position' in tcp_cmd and 'orientation' in tcp_cmd:
        try:
            p_cmd = np.asarray(tcp_cmd['position'], float)
            q_cmd = np.asarray(tcp_cmd['orientation'], float)
            if p_cmd.shape != (3,) or q_cmd.shape != (4,):
                return None
            R_cmd = rotation(q_cmd)
        except Exception:
            return None
        frame = tcp_cmd.get('frame', 'base')
        if frame == 'base':
            cur_base = state.get('tcpInBase')
            if isinstance(cur_base, dict) and 'p' in cur_base and 'q' in cur_base:
                return p_cmd, R_cmd, np.asarray(cur_base['p'], float), rotation(cur_base['q'])
            cur = state.get('tcp')
            odom = state.get('odometry')
            if (isinstance(cur, dict) and 'p' in cur and 'q' in cur
                    and isinstance(odom, dict) and all(k in odom for k in ('x', 'y', 'yaw'))):
                t_base = base_pose(odom)
                R0 = t_base[:3, :3]
                p0 = t_base[:3, 3]
                return p0 + R0 @ p_cmd, R0 @ R_cmd, np.asarray(cur['p'], float), rotation(cur['q'])
            return None
        if frame in ('odom', 'world'):
            cur = state.get('tcp')
            if isinstance(cur, dict) and 'p' in cur and 'q' in cur:
                return p_cmd, R_cmd, np.asarray(cur['p'], float), rotation(cur['q'])
        return None
    cur = state.get('tcp')
    try:
        t = np.asarray(tcp_cmd, float)
    except Exception:
        return None
    if isinstance(cur, dict) and t.shape == (4, 4) and 'p' in cur and 'q' in cur:
        return t[:3, 3], t[:3, :3], np.asarray(cur['p'], float), rotation(cur['q'])
    return None


def _measure_residual(cmd, state, prev_state=None, synchronous=False):
    """Compute structured arrival residual for a waypoint command against measured robot state."""
    res = dict(base_pos_m=None, base_yaw_rad=None, tcp_pos_m=None, tcp_rot_rad=None,
               joint_max_rad=None, gripper_delta=None, gripper_settled=None, at_target=True)
    if not isinstance(cmd, dict):
        return res
    has_commanded = any(k in cmd for k in ('base', 'tcp', 'joints', 'gripper'))
    if not isinstance(state, dict):
        if has_commanded:
            res['at_target'] = False
            if 'gripper' in cmd:
                res['gripper_settled'] = False
        return res

    if 'base' in cmd:
        odom = state.get('odometry')
        if isinstance(odom, dict) and all(k in odom for k in ('x', 'y', 'yaw')):
            bx, by, byaw = cmd['base']
            bp = float(math.hypot(float(bx) - float(odom['x']), float(by) - float(odom['y'])))
            by_err = float(abs(_wrap_pi(float(byaw) - float(odom['yaw']))))
            res['base_pos_m'] = bp
            res['base_yaw_rad'] = by_err
            if bp > BASE_POS_TOL_M or by_err > BASE_YAW_TOL_RAD:
                res['at_target'] = False
        else:
            res['at_target'] = False

    if 'tcp' in cmd:
        resolved = _resolve_tcp_target(cmd['tcp'], state)
        if resolved is not None:
            tgt_p, tgt_R, cur_p, cur_R = resolved
            tp = float(np.linalg.norm(tgt_p - cur_p))
            tr = _rot_angle(tgt_R, cur_R)
            res['tcp_pos_m'] = tp
            res['tcp_rot_rad'] = tr
            if tp > ARM_POS_TOL_M or tr > ARM_ANG_TOL_RAD:
                res['at_target'] = False
        else:
            res['at_target'] = False

    if 'joints' in cmd and isinstance(cmd['joints'], dict) and cmd['joints']:
        cur_j = state.get('joints')
        if not isinstance(cur_j, dict):
            res['at_target'] = False
        else:
            lin_errs = []
            ang_errs = []
            other_errs = []
            missing_joint = False
            for k, target in cmd['joints'].items():
                if k not in cur_j:
                    missing_joint = True
                    continue
                if k in PLANAR_LINEAR:
                    lin_errs.append(float(target) - float(cur_j[k]))
                elif k in PLANAR_ANGULAR:
                    ang_errs.append(abs(_wrap_pi(float(target) - float(cur_j[k]))))
                else:
                    other_errs.append(abs(float(target) - float(cur_j[k])))
            if missing_joint:
                res['at_target'] = False
            if lin_errs:
                lp = float(math.hypot(*lin_errs))
                res['tcp_pos_m'] = lp if res['tcp_pos_m'] is None else max(res['tcp_pos_m'], lp)
                if lp > ARM_POS_TOL_M:
                    res['at_target'] = False
            if ang_errs:
                la = float(max(ang_errs))
                res['tcp_rot_rad'] = la if res['tcp_rot_rad'] is None else max(res['tcp_rot_rad'], la)
                if la > ARM_ANG_TOL_RAD:
                    res['at_target'] = False
            if other_errs:
                jm = float(max(other_errs))
                res['joint_max_rad'] = jm
                if jm > ARM_ANG_TOL_RAD:
                    res['at_target'] = False

    gstat = _gripper_status(cmd, prev_state, state, synchronous=synchronous)
    if gstat is not None:
        res['gripper_delta'] = gstat['finger_delta']
        res['gripper_settled'] = gstat['fingers_settled']
        if not gstat['at_target']:
            res['at_target'] = False

    return res


def _residual_scalar(res):
    total = 0.0
    for k, w in (('base_pos_m', 1.0), ('base_yaw_rad', 0.2), ('tcp_pos_m', 1.0),
                 ('tcp_rot_rad', 0.2), ('joint_max_rad', 0.2)):
        if res.get(k) is not None:
            total += w * float(res[k])
    return total


def _remaining_residual(cmd, state, res):
    """Build structured remaining residual (including signed base deltas) for timeout recovery."""
    rem = {}
    if isinstance(res, dict):
        for k in ('base_pos_m', 'base_yaw_rad', 'tcp_pos_m', 'tcp_rot_rad',
                  'joint_max_rad', 'gripper_delta', 'gripper_settled'):
            if res.get(k) is not None:
                rem[k] = res[k]
    if isinstance(cmd, dict) and 'base' in cmd and isinstance(state, dict):
        odom = state.get('odometry')
        if isinstance(odom, dict) and all(k in odom for k in ('x', 'y', 'yaw')):
            bx, by, byaw = cmd['base']
            rem['base_dx_m'] = float(bx) - float(odom['x'])
            rem['base_dy_m'] = float(by) - float(odom['y'])
            rem['base_dyaw_rad'] = float(_wrap_pi(float(byaw) - float(odom['yaw'])))
    return rem


def _suggest_next_ticks(res):
    """Estimate bounded recovery ticks from remaining residual and nominal axis speeds."""
    motion_time = 0.0
    if isinstance(res, dict):
        if res.get('base_pos_m') is not None:
            motion_time = max(motion_time, float(res['base_pos_m']) / NOMINAL_BASE_MPS)
        if res.get('base_yaw_rad') is not None:
            motion_time = max(motion_time, float(res['base_yaw_rad']) / NOMINAL_BASE_RADPS)
        if res.get('tcp_pos_m') is not None:
            motion_time = max(motion_time, float(res['tcp_pos_m']) / NOMINAL_ARM_MPS)
        if res.get('tcp_rot_rad') is not None:
            motion_time = max(motion_time, float(res['tcp_rot_rad']) / NOMINAL_ARM_RADPS)
        if res.get('joint_max_rad') is not None:
            motion_time = max(motion_time, float(res['joint_max_rad']) / NOMINAL_ARM_RADPS)
        if res.get('gripper_settled') is False and motion_time == 0.0:
            motion_time = 0.5
    est_ticks = math.ceil(CONTROL_HZ * (BUDGET_SETTLE_S + BUDGET_SAFETY_FACTOR * motion_time))
    return int(max(MIN_SUGGESTED_TICKS, min(MAX_SUGGESTED_TICKS, est_ticks)))


def _motion_delta(cmd, prev_state, cur_state):
    """Return (stable, moved) between two consecutive state snapshots for the commanded axes."""
    if not isinstance(prev_state, dict) or not isinstance(cur_state, dict):
        return False, True
    checked = False
    stable = True
    moved = False

    if 'base' in cmd and isinstance(prev_state.get('odometry'), dict) and isinstance(cur_state.get('odometry'), dict):
        p0, p1 = prev_state['odometry'], cur_state['odometry']
        dp = float(math.hypot(float(p1['x']) - float(p0['x']), float(p1['y']) - float(p0['y'])))
        dy = float(abs(_wrap_pi(float(p1['yaw']) - float(p0['yaw']))))
        checked = True
        if dp > BASE_SETTLE_POS_M or dy > BASE_SETTLE_YAW_RAD:
            stable = False
        if dp > BASE_STALL_POS_M or dy > BASE_STALL_YAW_RAD:
            moved = True

    if 'tcp' in cmd:
        t0 = prev_state.get('tcp') if isinstance(prev_state.get('tcp'), dict) else prev_state.get('tcpInBase')
        t1 = cur_state.get('tcp') if isinstance(cur_state.get('tcp'), dict) else cur_state.get('tcpInBase')
        if isinstance(t0, dict) and isinstance(t1, dict) and 'p' in t0 and 'p' in t1 and 'q' in t0 and 'q' in t1:
            dp = float(np.linalg.norm(np.asarray(t1['p'], float) - np.asarray(t0['p'], float)))
            dr = _rot_angle(rotation(t1['q']), rotation(t0['q']))
            checked = True
            if dp > ARM_SETTLE_POS_M or dr > ARM_SETTLE_ANG_RAD:
                stable = False
            if dp > ARM_STALL_POS_M or dr > ARM_STALL_ANG_RAD:
                moved = True

    if 'joints' in cmd and isinstance(cmd['joints'], dict):
        j0 = prev_state.get('joints') if isinstance(prev_state.get('joints'), dict) else {}
        j1 = cur_state.get('joints') if isinstance(cur_state.get('joints'), dict) else {}
        lin_d = []
        ang_d = []
        for k in cmd['joints']:
            if k not in j0 or k not in j1:
                continue
            if k in PLANAR_LINEAR:
                lin_d.append(float(j1[k]) - float(j0[k]))
            elif k in PLANAR_ANGULAR:
                ang_d.append(abs(_wrap_pi(float(j1[k]) - float(j0[k]))))
            else:
                ang_d.append(abs(float(j1[k]) - float(j0[k])))
        if lin_d or ang_d:
            checked = True
            dp = float(math.hypot(*lin_d)) if lin_d else 0.0
            da = float(max(ang_d)) if ang_d else 0.0
            if dp > ARM_SETTLE_POS_M or da > ARM_SETTLE_ANG_RAD:
                stable = False
            if dp > ARM_STALL_POS_M or da > ARM_STALL_ANG_RAD:
                moved = True

    if 'gripper' in cmd:
        gstat = _gripper_status(cmd, prev_state, cur_state)
        if gstat is not None and gstat['finger_delta'] is not None:
            checked = True
            if not gstat['fingers_settled']:
                stable = False
            if gstat['fingers_moving']:
                moved = True

    return (stable if checked else True), (moved if checked else False)


def read(f):
    return json.loads(f.read_text())


def save(f,x):
    tmp=f.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(f)


def log(f,**x):
    with f.open('a') as stream:
        stream.write(json.dumps(dict(wall=time.time(),**x),ensure_ascii=False,allow_nan=False)+'\n')


def public(port,path,obj=None,raw=False):
    try:
        req=Request(f'http://127.0.0.1:{port}'+path,data=json.dumps(obj).encode() if obj is not None else None,
                    headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=90) as response:
            return response.read() if raw else json.load(response)
    except HTTPError as exc:
        if exc.code==409:raise RuntimeError('Episode closed') from None
        raise ValueError('Robot port refused '+path+' (HTTP '+str(exc.code)+')') from None


class Robot:
    """Expose only body readings, camera calibration and observations. No evaluator access."""
    def __init__(self,port,group):
        self.port=port
        self.group=group
        self.id=public(port,'/identity')
        self.rig=Rig(self.id['embodiment'])
        self.tracks={};self.version=0;self._ids=itertools.count(1)
        sensors=public(port,'/sensors')
        self.episode=sensors['episode']
        self.cameras={}
        self.intrinsics={}
        for c in sensors['cameras']:
            name=c['id']
            self.cameras[name]=(name,dict(mount=dict(p=[0.,0.,0.],q=[1.,0.,0.,0.])))
            if 'intrinsic_cv' in c:self.intrinsics[name]=np.asarray(c['intrinsic_cv'],float)[:3,:3]
        self.primary_camera=next(iter(self.cameras))
        self.transforms={}
        self.last=None
        self.step_info={}
        self._capture_step_info(sensors)

    def _capture_step_info(self, payload):
        if not isinstance(payload, dict):
            return
        for k in ('steps', 'horizon_steps', 'remaining_steps', 'done'):
            if k in payload and payload[k] is not None:
                self.step_info[k] = payload[k]

    def link_pose(self,name,joints,odometry):
        return self.transforms[name]

    def body(self,s):
        if s['episode']!=self.episode:raise ValueError('robot episode changed')
        self._capture_step_info(s)
        data={k:s[k] for k in ('stamp','joints','grippers','odometry')}
        for k in ('tcpInBase','steps','horizon_steps','remaining_steps','done'):
            if k in s:
                data[k]=s[k]
        for key in self.rig.tips:
            field={'tcp_L':'tcp_left','tcp_R':'tcp_right','tcp':'tcp'}[key]
            if (key=='tcp' and self.group=='robocasa'
                    and isinstance(s.get('tcpInBase'),dict) and 'p' in s['tcpInBase'] and 'q' in s['tcpInBase']
                    and isinstance(s.get('odometry'),dict)):
                data[field]=xyzq(base_pose(s['odometry'])@pose(s['tcpInBase']))
            else:
                data[field]=xyzq(self.rig.tip(key,s['joints'],s['odometry']))
        return data

    def state(self):
        return self.body(public(self.port,'/sensors'))

    def rgbd(self,camera):
        blob=public(self.port,'/sensors/rgbd?camera='+quote(camera,safe=''),raw=True)
        with np.load(io.BytesIO(blob),allow_pickle=False) as packet:
            hdr=json.loads(str(packet['header']))
        km=public(self.port,'/sensors/kinematics')
        if abs(float(hdr['stamp'])-float(km['stamp']))>1e-5:
            raise ValueError('stale calibration, wait for motion to finish and retry')
        self.last=self.body(hdr)
        ref=self.rig.cams[km['reference_camera']]
        opt=rigid(r=np.array([[0,0,1],[-1,0,0],[0,-1,0]]))
        root=self.rig.fk(ref['body'],hdr['joints'],hdr['odometry'])@pose(ref['mount'])
        rel=np.asarray(km['views'][camera]['camera_to_reference']).reshape(4,4)
        self.transforms[camera]=xyzq(root@opt@rel@opt.T)
        self.current_camera=camera
        return blob


class Bridge:
    belief_mode='python-only'
    def __init__(self,d,port,group):
        self.group=group
        self.out_dir=d=Path(d)
        self.link=self.estimator=Robot(port,group)
        self._episode='current'
        self.registry=ProgramTracks()
        self.program_sources={};self.program_keys={}
        self.clock=0;self.sam_cells=0
        self.segmenter=Segmenter.from_files(Path(os.environ['STEWARD_SOURCE'])/'config/segmentation.toml',d/'services.toml')
        self.python=PythonPerception(self)
        self.locator=None
        if 'STEWARD_POINT_SAM_PORT' in os.environ:
            self.locator=PointLocator.configured(self.link.cameras,self.link.primary_camera,self.location_frame)
        self.programs={};self.receipts={};self.jobs={};self.seq=0
        self.tx=threading.RLock()
        self.stop=threading.Event();self.worker=None
        self.hooks=Hooks(d,self.frame)
        self._port_step_info=dict(getattr(self.link,'step_info',None) or {})

    def _update_step_info(self, payload):
        if not isinstance(payload, dict):
            return
        info = self._port_step_info
        if isinstance(payload.get('steps'), (int, float)) and not isinstance(payload.get('steps'), bool):
            info['steps'] = int(payload['steps'])
        if isinstance(payload.get('horizon_steps'), (int, float)) and not isinstance(payload.get('horizon_steps'), bool):
            info['horizon_steps'] = int(payload['horizon_steps'])
        if isinstance(payload.get('remaining_steps'), (int, float)) and not isinstance(payload.get('remaining_steps'), bool):
            info['remaining_steps'] = max(0, int(payload['remaining_steps']))
        elif 'steps' in info and info.get('horizon_steps') is not None:
            info['remaining_steps'] = max(0, int(info['horizon_steps']) - int(info['steps']))
        if isinstance(payload.get('done'), bool):
            info['done'] = payload['done']

    def _horizon_exhausted(self):
        if self._port_step_info.get('done') is True:
            return True
        rem = self.budget().get('remainingSteps')
        return rem is not None and rem <= 0

    def _audit(self,name,data):
        log(self.out_dir/name,**data)

    def _keep_motion_belief(self):
        self.last_track_revision=self.registry.revision

    def _publish_view_scene(self):
        save(self.out_dir/'tracks.json',self.registry.snapshot(self))

    def review_version(self):
        return self.seq,self.registry.revision

    def program_snapshot(self,episode):
        data=dict(robot_json=np.array(json.dumps(self.link.last)),
                  program_tracks_json=np.array(json.dumps(self.registry.snapshot(self))),
                  last_motion_json=np.array(json.dumps(self.registry.last_action)))
        if self.link.current_camera in self.link.intrinsics:
            data['K']=self.link.intrinsics[self.link.current_camera]
        return data

    def finish_program_cell(self,result,episode,handle,sample,version):
        if version!=self.review_version() or episode!=self.link.episode:
            raise ValueError('observation stale')
        out={}
        if isinstance(result,dict) and 'ego_updates' in result:
            rows=result['ego_updates']
            if not isinstance(rows,list) or not 1<=len(rows)<=48:raise ValueError('need 1..48 track updates')
            out['writes']=self.registry.commit(self,rows,handle,float(sample['stamp']),sample)
        if 'sam_mask' in sample:self.sam_cells+=1
        return out

    def frame(self):
        camera=self.link.primary_camera
        _,s=public_frame(self,camera,False)
        if camera in self.link.intrinsics:s['K']=self.link.intrinsics[camera]
        return s,self.link.last

    def location_frame(self,camera):
        episode,sample=public_frame(self,camera,False)
        if episode!=self.link.episode:raise ValueError('Robot episode changed during capture')
        if camera in self.link.intrinsics:sample['K']=self.link.intrinsics[camera]
        return sample

    def done(self):
        d=self.out_dir
        return (d/'terminal.json').exists() or ((d/'start.json').exists() and time.time()>=read(d/'start.json')['deadline'])

    def budget(self):
        f=self.out_dir/'start.json'
        path=self.out_dir/'steps.json'
        steps=read(path) if path.exists() else {}
        info=self._port_step_info
        physics_steps=info['steps'] if 'steps' in info else steps.get('steps',0)
        horizon_steps=info['horizon_steps'] if info.get('horizon_steps') is not None else steps.get('limit',steps.get('horizon_steps'))
        if info.get('remaining_steps') is not None:
            remaining_steps=max(0,int(info['remaining_steps']))
        elif horizon_steps is not None:
            remaining_steps=max(0,int(horizon_steps)-int(physics_steps))
        else:
            remaining_steps=None
        return dict(remainingSeconds=max(0,int(read(f)['deadline']-time.time())) if f.exists() else 1800,
                    physicsSteps=physics_steps,horizonSteps=horizon_steps,remainingSteps=remaining_steps,clockTicks=self.clock)

    def steps(self):
        return self.budget()['physicsSteps'] or 0

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def receipt(self,key):
        r=self.receipts[key]
        return dict(r,now=time.time(),expired=(r.get('programRevoked',False) or time.time()>r['expiresAt'] or self.seq!=r['generation'] or
                    self.registry.revision!=r['trackRevision'] or self.hooks.revision!=r['pluginRevision']))

    def predict(self,q):
        rid='rcpt-'+str(len(self.receipts)+1)
        params=q['params']
        issues=[];wps=[];plans=[];diagnostics=None
        try:
            if not self.sam_cells:raise ValueError('first run a successful ego_run_python(sam=true) on the RGB-D frame')
            if not self.hooks.active:raise ValueError('install your on_estimate, on_plan and on_motion in one plugin before predicting')
            if q['skill']!='move_arms' or len(params)!=1:raise ValueError('Use waypoints OR program_id.')
            if 'program_id' in params:
                token=params['program_id']
                if token not in self.programs:raise ValueError('your program result needs a waypoints array')
                version,wps=self.programs[token]
                if self.review_version()!=version:raise ValueError('State changed since program ran. Re-observe or send revised waypoints.')
            else:wps=params['waypoints']
            tracks=self.registry.snapshot(self)
            plans=prepare(self.link,wps,tracks)
            verdict=self.hooks.event('on_plan',dict(waypoints=wps,commands=[p['command'] for p in plans],tracks=tracks))
            if verdict.get('reject'):raise ValueError('plugin veto: '+verdict['reject'])
        except (TypeError,KeyError,ValueError,RuntimeError,OverflowError) as exc:
            issues.append(str(exc)[:720])
            if isinstance(exc,LateralAlignmentError) or (
                type(exc).__name__=='LateralAlignmentError' and isinstance(getattr(exc,'diagnostics',None),dict)
            ):
                diag=dict(exc.diagnostics) if isinstance(getattr(exc,'diagnostics',None),dict) else {}
                diag.setdefault('error_type','LateralAlignmentError')
                diagnostics=diag
        ok=not issues
        r=dict(id=rid,skill='move_arms',used=False,feasible=ok,risk=int(not ok),maxRisk=.35,
            riskScope='Port schema, explicit arm constraints and hook veto only. No collision or task success guarantee.',
            withinRiskLimit=ok,issues=issues,expiresAt=time.time()+180,pluginRevision=self.hooks.revision,
            trackRevision=self.registry.revision,generation=self.seq,params=params,
            plan={'waypoints':wps,'commands':plans,'ticks':sum(p['ticks'] for p in plans)})
        if diagnostics is not None:
            r['diagnostics']=diagnostics
        self.receipts[rid]=r
        log(self.out_dir/'plans.jsonl',receipt=r)
        return r

    def run(self,rid):
        r=self.receipt(rid)
        if r['used'] or r['expired'] or not r['feasible'] or self.busy():raise ValueError('Receipt stale, used, refused or motion still running')
        self.receipts[rid]['used']=True
        key='job-'+str(len(self.jobs)+1);self.seq+=1;self.stop.clear()
        job=dict(id=key,receipt=rid,skill='move_arms',log=[],timing=[],message='',state='running')
        self.jobs[key]=job
        self.worker=threading.Thread(target=self.execute,args=(job,r['plan']),daemon=True)
        self.worker.start()
        return job.copy()

    def _cancel_active_targets(self):
        """Cancel/hold active arm and base targets on ports that support explicit hold semantics."""
        if self.group != 'robocasa':
            return 'skipped', None
        try:
            reply = public(self.link.port, '/command', {'hold': 'all'})
            if isinstance(reply, dict) and reply.get('ok') is False:
                return 'failed', str(reply.get('error', 'hold command rejected'))[:300]
            return 'ok', None
        except (ConnectionRefusedError, BrokenPipeError, ConnectionResetError):
            return 'closed', None
        except (RuntimeError, ValueError) as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ('closed', 'http 409', 'http 410')):
                return 'closed', None
            return 'failed', str(exc)[:300]
        except Exception as exc:
            return 'failed', str(exc)[:300]

    def execute(self,job,plan):
        start=self.steps()
        status='succeeded';stop_reason='arrived'
        note='Sequence ended. Verify the physical result from fresh RGB-D.'
        params=dict(waypoints=plan['waypoints'],commands=[p['command'] for p in plan['commands']],tracks=self.registry.snapshot(self))
        wp_records=[]
        last_residual=None
        suggested_next_ticks=None
        remaining_residual=None
        cancel_status='skipped';cancel_error=None
        cancelled_already=False
        try:
            for i,w in enumerate(plan['commands']):
                remaining_residual=None
                suggested_next_ticks=None
                cmd=w['command']
                mode=str(w.get('mode') or 'arrival')
                budget_ticks=w['ticks']
                if w.get('budget_source') == 'auto' and self.group != 'robotwin':
                    from port_motion import estimate_motion_ticks
                    fresh_state = self.link.state() if hasattr(self, 'link') and hasattr(self.link, 'state') else None
                    if isinstance(fresh_state, dict):
                        self._update_step_info(fresh_state)
                        fresh_est = estimate_motion_ticks(cmd, fresh_state)
                        budget_ticks = int(fresh_est['ticks'])
                        w = dict(w, ticks=budget_ticks, estimated_seconds=fresh_est['estimated_seconds'], budget_clamped=fresh_est['budget_clamped'])
                left=budget_ticks
                ticks_used=0
                has_gripper='gripper' in cmd
                try:
                    prev_state=self.link.state()
                    self._update_step_info(prev_state)
                except Exception:
                    prev_state=None
                # Freeze latched odometry-frame TCP target at submission time so base drift doesn't mask error
                measure_cmd=cmd
                if isinstance(cmd,dict) and isinstance(cmd.get('tcp'),dict) and isinstance(prev_state,dict) and isinstance(prev_state.get('odometry'),dict):
                    t_spec=cmd['tcp']
                    if 'position' in t_spec and 'orientation' in t_spec:
                        measure_cmd=dict(cmd,tcp=base_pose(prev_state['odometry'])@rigid(t_spec['position'],rotation(t_spec['orientation'])))
                prev_err=_residual_scalar(_measure_residual(measure_cmd,prev_state)) if prev_state is not None else None
                best_err=prev_err
                prev_at_target=False
                stable_checks=0
                stall_checks=0
                wp_reason=None
                wp_res=None
                while left>0:
                    if self._horizon_exhausted():
                        wp_reason='horizon_exhausted'
                        break
                    if self.stop.is_set() or self.done():raise InterruptedError('Stopped')
                    first=left==budget_ticks
                    e=dict(job=job['id'],stage='before_command' if first else 'tracking',waypoint=i,mode=mode,
                           base_motion='possible' if self.group=='robocasa' else 'fixed',
                           command=cmd,elapsed_physics_steps=self.steps()-start,clock_ticks=self.clock,
                           ticks_left=left,residual=wp_res)
                    job['lastMotion']=e
                    verdict=self.hooks.event('on_motion',params,e)
                    if verdict.get('action','continue')!='continue':raise InterruptedError(str(verdict))
                    if self._horizon_exhausted():
                        wp_reason='horizon_exhausted'
                        break
                    if self.stop.is_set() or self.done():raise InterruptedError('Stopped')
                    if first:
                        reply=public(self.link.port,'/command',cmd)
                        self._update_step_info(reply)
                        if isinstance(reply,dict) and reply.get('ok') is False:raise RuntimeError('port did not execute command')
                        if self._horizon_exhausted():
                            wp_reason='horizon_exhausted'
                            break
                    rem_steps=self.budget().get('remainingSteps')
                    if rem_steps is not None:
                        if rem_steps<=0:
                            wp_reason='horizon_exhausted'
                            break
                        n=min(4,left,rem_steps)
                    else:
                        n=min(4,left)
                    if self.group not in DUAL_ARM:
                        wait_reply=public(self.link.port,'/clock/wait',dict(seconds=.05*n,timeoutS=70))
                        self._update_step_info(wait_reply)
                    self.clock+=n;left-=n;ticks_used+=n
                    now=self.link.state()
                    self._update_step_info(now)
                    wp_res=_measure_residual(measure_cmd,now,prev_state,synchronous=(self.group in DUAL_ARM))
                    stable,moved=_motion_delta(cmd,prev_state,now)
                    wp_res['stable']=bool(stable)
                    last_residual=wp_res
                    cur_err=_residual_scalar(wp_res)
                    log(self.out_dir/'actions.jsonl',execution=e,measured=now,residual=wp_res,clock_ticks=self.clock)
                    if mode == 'dwell':
                        if left>0 and self._horizon_exhausted():
                            wp_reason='horizon_exhausted'
                            break
                    elif wp_res['at_target']:
                        stall_checks=0
                        if stable:
                            stable_checks+=1
                        else:
                            stable_checks=0
                        grip_ok=(not has_gripper) or (ticks_used>=GRIP_SETTLE_MIN_TICKS and wp_res.get('gripper_settled',True))
                        if self.group!='robotwin' and grip_ok and ((stable_checks>=2) or (stable_checks>=1 and prev_at_target)):
                            wp_reason='settled'
                            break
                        if left>0 and self._horizon_exhausted():
                            wp_reason='horizon_exhausted'
                            break
                    else:
                        stable_checks=0
                        if left>0 and self._horizon_exhausted():
                            wp_reason='horizon_exhausted'
                            break
                        if mode in ('arrival', 'strict_arrival'):
                            improved=(best_err is None) or (cur_err < best_err - STALL_IMPROVE_EPS)
                            if improved:
                                best_err=cur_err
                                stall_checks=0
                            elif not moved:
                                if ticks_used > STALL_GRACE_TICKS:
                                    stall_checks+=1
                                    if self.group!='robotwin' and stall_checks>=STALL_MAX_WINDOWS:
                                        wp_reason='stalled'
                                        break
                            else:
                                stall_checks=0
                    prev_state=now
                    prev_at_target=bool(wp_res['at_target'])
                if wp_reason is None:
                    if mode == 'dwell':
                        wp_reason='dwell_complete'
                    elif mode == 'contact':
                        if wp_res is None or wp_res.get('at_target',True):
                            grip_ok=(not has_gripper) or (wp_res is None) or wp_res.get('gripper_settled',True)
                            wp_reason='settled' if (grip_ok and wp_res and wp_res.get('stable') and (stable_checks>=1 or self.group=='robotwin')) else 'arrived'
                        else:
                            wp_reason='contact_elapsed'
                    else:
                        if wp_res is None or wp_res.get('at_target',True):
                            grip_ok=(not has_gripper) or (wp_res is None) or wp_res.get('gripper_settled',True)
                            wp_reason='settled' if (grip_ok and wp_res and wp_res.get('stable') and (stable_checks>=1 or self.group=='robotwin')) else 'arrived'
                        elif self._horizon_exhausted():
                            wp_reason='horizon_exhausted'
                        else:
                            wp_reason='timeout'
                last_residual=wp_res
                wp_rec=dict(waypoint=i,mode=mode,stop_reason=wp_reason,arrived=wp_reason in ('arrived','settled'),
                            ticks_used=ticks_used,ticks_budget=budget_ticks,residual=wp_res)
                if wp_reason == 'timeout':
                    remaining_residual=_remaining_residual(cmd,prev_state,wp_res)
                    suggested_next_ticks=_suggest_next_ticks(wp_res)
                    wp_rec['remaining_residual']=remaining_residual
                    wp_rec['suggested_next_ticks']=suggested_next_ticks
                wp_records.append(wp_rec)
                job['log'].append(f'waypoint {i} {wp_reason}')
                if wp_reason == 'horizon_exhausted':
                    status='stopped'
                    stop_reason='horizon_exhausted'
                    note=f'Waypoint {i} stopped: official step horizon exhausted.'
                    break
                if w.get('require_arrived') and not (wp_rec['arrived'] or (isinstance(wp_res, dict) and wp_res.get('at_target'))):
                    status='failed'
                    stop_reason=wp_reason
                    note=f'Waypoint {i} ({wp_reason}) did not reach required base pose before dependent TCP waypoint.'
                    break
                if wp_reason in ('stalled','timeout'):
                    if mode == 'strict_arrival':
                        status='failed'
                        stop_reason=wp_reason
                        note=f'Waypoint {i} {wp_reason} before arrival. Verify the physical result from fresh RGB-D.'
                        break
                    # Default non-destructive telemetry: record residual/stop_reason in wp_rec & last_motion_json
                    # without discarding subsequent waypoints (e.g. push/grasp after approach).
                    stop_reason=wp_reason
                else:
                    stop_reason=wp_reason
                if i + 1 < len(plan['commands']) and self._horizon_exhausted():
                    status='stopped'
                    stop_reason='horizon_exhausted'
                    note=f'Stopped after waypoint {i}: official step horizon exhausted.'
                    break
        except InterruptedError as exc:
            status='stopped';stop_reason='cancelled';note=str(exc)
        except Exception as exc:
            if 'episode closed' in str(exc).lower() and self._horizon_exhausted():
                status='stopped';stop_reason='horizon_exhausted';note='Official step horizon exhausted (episode closed).'
            else:
                status='failed';stop_reason='cancelled';note=str(exc)[:500]
        finally:
            if not cancelled_already:
                cancel_status,cancel_error=self._cancel_active_targets()
                if cancel_status == 'failed' and status == 'succeeded':
                    status='failed'
                    stop_reason='cancelled'
                    note=f'Hold/cancel failed after motion: {cancel_error}'
        try:state=self.link.state()
        except Exception:state={}
        for track in self.link.tracks.values():track.python_needs_pose=True
        all_arrived = bool(wp_records) and all(
            r.get('stop_reason') in ('arrived', 'settled', 'contact_elapsed', 'dwell_complete')
            for r in wp_records
        )
        post={'actual':state,'verification':'all previous object poses require new observation after a motion',
              'stop_reason':stop_reason,'arrived':all_arrived and stop_reason in ('arrived','settled'),
              'residual':last_residual,'waypoints':wp_records,
              'cancel_status':cancel_status,'cancel_error':cancel_error,
              'suggested_next_ticks':suggested_next_ticks,'remaining_residual':remaining_residual}
        self.registry.last_action=dict(job=job['id'],state=status,stop_reason=stop_reason,
                                       arrived=all_arrived and stop_reason in ('arrived','settled'),
                                       residual=last_residual,waypoints=wp_records,
                                       cancel_status=cancel_status,cancel_error=cancel_error,
                                       suggested_next_ticks=suggested_next_ticks,
                                       remaining_residual=remaining_residual,
                                       detail=post,message=note)
        self.registry.revision+=1
        job.update(message=note,postcondition=post,state=status,stop_reason=stop_reason,
                   residual=last_residual,cancel_status=cancel_status,cancel_error=cancel_error,
                   suggested_next_ticks=suggested_next_ticks,remaining_residual=remaining_residual)
        log(self.out_dir/'jobs.jsonl',job=job)
        self._publish_view_scene()

    def with_sandbox_helpers(self, request):
        """Inject safe built-in pure-geometry helpers when referenced by user Python source."""
        source = request.get('source')
        if not isinstance(source, str):
            return request
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return request
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        refs = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        needed_files = []
        if ({'depth_to_odom', 'mask_points_3d', 'summarize_cameras', 'render_multiview_grid', 'reachability_precheck', 'orient_tcp', 'check_placement_3d'} & refs) - defined:
            needed_files.append('geometry_helpers.py')
        if not needed_files:
            return request
        code = source
        changed = False
        here = Path(__file__).resolve()
        for fname in needed_files:
            helper_path = here.with_name(fname)
            if helper_path.is_file():
                code = _prepend_python_library(helper_path.read_text(encoding='utf8'), code)
                changed = True
        return dict(request, source=code) if changed else request

    def with_shared(self, request, component):
        source = request.get('source')
        revision = os.environ.get('RSI_REV')
        if not isinstance(source, str) or not revision or self.out_dir.name == 'probe':
            return request
        module = Path(revision)/component
        if not module.exists():
            return request
        library = module.read_text(encoding='utf8')
        functions = {f.name for f in ast.parse(library).body if isinstance(f, ast.FunctionDef)}
        try:
            calls = {n.func.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id in functions}
        except (SyntaxError, ValueError):
            return request
        if not calls:
            return request
        code = _prepend_python_library(library, source)
        log(self.out_dir/'shared.jsonl', component=component, references=sorted(calls),
            sha256=hashlib.sha256(code.encode()).hexdigest())
        return dict(request, source=code)

    def api(self,path,b):
        u=urlsplit(path);route=u.path
        query={k:v[0] for k,v in parse_qs(u.query).items()}
        if self.done():raise ValueError('Physical trial ended')
        if route=='/ego/control':return dict(assemblyProfile='off',perceptionPython=True,pythonBeliefMode='python-only',runtimePlugins=True,rgbdEstimator='tracks',
                  **(self.locator.capabilities() if self.locator else {}))
        if route=='/ego/summary':return dict(self=self.link.state(),rgbdCameras=list(self.link.cameras),motionAPI=GUIDES[self.group]+COMMON,
                  program_tracks=self.registry.snapshot(self),samCells=self.sam_cells,currentSkill=list(self.jobs.values())[-1] if self.jobs else None,plugin=self.hooks.status())
        if route=='/skill/status':return self.jobs[query['job']].copy()
        if route=='/skill/wait':
            job=self.jobs[b['job']]
            if job['state']=='running':self.worker.join(max(0,min(float(b['timeoutS']),180)))
            return job.copy()
        if route=='/skill/stop':
            self.stop.set()
            return dict(stopping=self.busy())
        if route=='/ego/receipt':return self.receipt(query['id'])
        if route=='/ego/estimator/plugin' and b['action'] in ('inspect','status'):return self.hooks.manage(b)
        if route=='/ego/alert':
            log(self.out_dir/'report.jsonl',body=b)
            return {'id':1}
        with self.tx:
            if self.busy():raise ValueError('Poll the running job before measuring, replanning or changing hooks.')
            if route==LOCATE[1] and self.locator:
                result=self.locator.locate(b)
                if self.done():raise ValueError('Physical trial ended during localization')
                log(self.out_dir/'locations.jsonl',**result)
                return result
            if route=='/ego/perception/python':
                # Reuse the source only. Revoke its earlier actions before frame capture,
                # even if the new run raises, fails, or returns identical waypoints.
                pid=b.get('reuse')
                if isinstance(pid,str):
                    self.programs.pop(pid,None)
                    for receipt in self.receipts.values():
                        if isinstance(receipt['params'],dict) and receipt['params'].get('program_id')==pid:
                            receipt['programRevoked']=True
                r=self.python.run(self.with_sandbox_helpers(self.with_shared(b,'helpers.py')))
                wps=r['result'].get('waypoints') if isinstance(r.get('result'),dict) else None
                if r.get('ok') and isinstance(wps,list) and wps:
                    self.programs[r['program_id']]=(self.review_version(),wps)
                log(self.out_dir/'cells.jsonl',ok=r.get('ok'),sam=bool(b.get('sam')),id=r.get('program_id'),frame=r.get('frame_id'))
                return r
            if route=='/ego/estimator/plugin':return self.hooks.manage(self.with_shared(b,'guards.py'))
            if route=='/ego/predict':return self.predict(b)
            if route=='/skill/run':return self.run(b['receipt'])
        raise ValueError('Unsupported robot operation '+route)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def serve(self):
        try:
            body=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))) or b'{}')
            if urlsplit(self.path).path==LOCATE[1] and self.command!=LOCATE[0]:
                raise ValueError('Localization requires POST')
            reply=self.server.agent.api(self.path,body)
            payload=json.dumps(dict(reply,trialClock=self.server.agent.budget()),allow_nan=False).encode()
            status=200
        except Exception as exc:
            traceback.print_exc()
            payload=json.dumps(dict(error=str(exc)[:600])).encode();status=400
        self.send_response(status);self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(payload)));self.end_headers()
        try:self.wfile.write(payload)
        except OSError:pass
    do_GET=do_POST=serve
