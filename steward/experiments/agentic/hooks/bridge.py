"""Minimal sensor, waypoint and execution bridge for three v2 public robot ports."""
from __future__ import annotations

import io, itertools, json, math, os, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from urllib.parse import urlsplit, parse_qs, quote

import numpy as np
from steward.ego.perception_python import PythonPerception, public_frame
from steward.ego.program_tracks import ProgramTracks
from steward.ego.segmenter import Segmenter
from steward.ego.plus_bench_hooks import Hooks
from port_motion import Rig, pose, xyzq, rigid, prepare, COMMON, GUIDES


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

    def link_pose(self,name,joints,odometry):
        return self.transforms[name]

    def body(self,s):
        if s['episode']!=self.episode:raise ValueError('robot episode changed')
        data={k:s[k] for k in ('stamp','joints','grippers','odometry')}
        for key in self.rig.tips:
            field={'tcp_L':'tcp_left','tcp_R':'tcp_right','tcp':'tcp'}[key]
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
        self.programs={};self.receipts={};self.jobs={};self.seq=0
        self.tx=threading.RLock()
        self.stop=threading.Event();self.worker=None
        self.hooks=Hooks(d,self.frame)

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

    def done(self):
        d=self.out_dir
        return (d/'terminal.json').exists() or ((d/'start.json').exists() and time.time()>=read(d/'start.json')['deadline'])

    def budget(self):
        f=self.out_dir/'start.json'
        path=self.out_dir/'steps.json'
        steps=read(path) if path.exists() else {}
        return dict(remainingSeconds=max(0,int(read(f)['deadline']-time.time())) if f.exists() else 1800,
                    physicsSteps=steps.get('steps',0),horizonSteps=steps.get('limit'),clockTicks=self.clock)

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
        issues=[];wps=[];plans=[]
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
        ok=not issues
        r=dict(id=rid,skill='move_arms',used=False,feasible=ok,risk=int(not ok),maxRisk=.35,
            riskScope='Port schema, explicit arm constraints and hook veto only. No collision or task success guarantee.',
            withinRiskLimit=ok,issues=issues,expiresAt=time.time()+180,pluginRevision=self.hooks.revision,
            trackRevision=self.registry.revision,generation=self.seq,params=params,
            plan={'waypoints':wps,'commands':plans,'ticks':sum(p['ticks'] for p in plans)})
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

    def execute(self,job,plan):
        start=self.steps()
        status='succeeded';note='Sequence ended. Verify the physical result from fresh RGB-D.'
        params=dict(waypoints=plan['waypoints'],commands=[p['command'] for p in plan['commands']],tracks=self.registry.snapshot(self))
        try:
            for i,w in enumerate(plan['commands']):
                cmd=w['command']
                left=w['ticks']
                while left>0:
                    if self.stop.is_set() or self.done():raise InterruptedError('Stopped')
                    first=left==w['ticks']
                    e=dict(job=job['id'],stage='before_command' if first else 'tracking',waypoint=i,
                           base_motion='possible' if self.group=='robocasa' else 'fixed',
                           command=cmd,elapsed_physics_steps=self.steps()-start,clock_ticks=self.clock)
                    job['lastMotion']=e
                    verdict=self.hooks.event('on_motion',params,e)
                    if verdict.get('action','continue')!='continue':raise InterruptedError(str(verdict))
                    if self.stop.is_set() or self.done():raise InterruptedError('Stopped')
                    if first:
                        reply=public(self.link.port,'/command',cmd)
                        if isinstance(reply,dict) and reply.get('ok') is False:raise RuntimeError('port did not execute command')
                    n=min(left,4)
                    if self.group!='robotwin':
                        public(self.link.port,'/clock/wait',dict(seconds=.05*n,timeoutS=70))
                    self.clock+=n;left-=n
                    now=self.link.state()
                    log(self.out_dir/'actions.jsonl',execution=e,measured=now,clock_ticks=self.clock)
                job['log'].append('waypoint '+str(i)+' elapsed')
        except InterruptedError as exc:status='stopped';note=str(exc)
        except Exception as exc:status='failed';note=str(exc)[:500]
        try:state=self.link.state()
        except Exception:state={}
        for track in self.link.tracks.values():track.python_needs_pose=True
        post={'actual':state,'verification':'all previous object poses require new observation after a motion'}
        self.registry.last_action=dict(job=job['id'],state=status,detail=post,message=note)
        self.registry.revision+=1
        job.update(message=note,postcondition=post,state=status)
        log(self.out_dir/'jobs.jsonl',job=job)
        self._publish_view_scene()

    def api(self,path,b):
        u=urlsplit(path);route=u.path
        query={k:v[0] for k,v in parse_qs(u.query).items()}
        if self.done():raise ValueError('Physical trial ended')
        if route=='/ego/control':return dict(assemblyProfile='off',perceptionPython=True,pythonBeliefMode='python-only',runtimePlugins=True,rgbdEstimator='tracks')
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
            if route=='/ego/perception/python':
                # Reuse the source only. Revoke its earlier actions before frame capture,
                # even if the new run raises, fails, or returns identical waypoints.
                pid=b.get('reuse')
                if isinstance(pid,str):
                    self.programs.pop(pid,None)
                    for receipt in self.receipts.values():
                        if isinstance(receipt['params'],dict) and receipt['params'].get('program_id')==pid:
                            receipt['programRevoked']=True
                r=self.python.run(b)
                wps=r['result'].get('waypoints') if isinstance(r.get('result'),dict) else None
                if r.get('ok') and isinstance(wps,list) and wps:
                    self.programs[r['program_id']]=(self.review_version(),wps)
                log(self.out_dir/'cells.jsonl',ok=r.get('ok'),sam=bool(b.get('sam')),id=r.get('program_id'),frame=r.get('frame_id'))
                return r
            if route=='/ego/estimator/plugin':return self.hooks.manage(b)
            if route=='/ego/predict':return self.predict(b)
            if route=='/skill/run':return self.run(b['receipt'])
        raise ValueError('Unsupported robot operation '+route)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def serve(self):
        try:
            body=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))) or b'{}')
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
