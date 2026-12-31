"""Online Python, point localization and per-episode motion guards for Universal."""
import io
import json
import threading
import time
from pathlib import Path
import numpy as np

from steward.ego.perception_python import PythonPerception, public_frame
from steward.ego.plus_bench_hooks import Hooks
from steward.ego.point_location import LOCATE, PointLocator
from steward.ego import universal_hooks, universal_objects
from steward.ego.universal_runtime import _CONTACT_SKILLS


class _SnapshotLink:
    """Read the same timestamp for the RGB-D packet, proprioception and calibration."""
    def __init__(self, engine):
        self.engine = engine
        self.local = threading.local()

    def rgbd(self, camera):
        packet = self.engine.link.rgbd(camera)
        with np.load(io.BytesIO(packet), allow_pickle=False) as z:
            h = json.loads(str(z['header']))
        self.local.header = h
        return packet

    def robot(self):
        h = self.local.header
        state = {k: h[k] for k in ('stamp', 'joints', 'grippers', 'odometry') if k in h}
        for arm in (('left','right') if self.engine.is_dual_arm else (None,)):
            p = self.engine._tcp_map_pos(h, arm=arm)
            state['tcp_' + arm if arm else 'tcp'] = {'p': np.asarray(p).tolist()}
        return state


class _SensorView:
    def __init__(self, engine):
        self.engine = engine
        self.cameras = engine._cameras
        self.primary_camera = engine._primary_camera

    def link_pose(self, link, joints, odometry):
        return self.engine._link_poses(joints=joints, odometry=odometry)[link]


class _Cells:
    belief_mode = 'correct-egostate'

    def __init__(self, engine):
        self.engine = engine
        self.out_dir = engine.out_dir
        self.link = _SnapshotLink(engine)
        self.estimator = _SensorView(engine)
        self.segmenter = engine.segmenter
        self.sam_cells = 0
        self.python = PythonPerception(self)
        self.episode = None
        self.intrinsics = {}
        for c in engine.link.sensors().get('cameras', []):
            if isinstance(c, dict) and c.get('intrinsic_cv') is not None:
                self.intrinsics[c['id']] = np.asarray(c['intrinsic_cv'], float).reshape(3, -1)[:, :3]

    def review_version(self):
        e = self.engine
        return e.binding.generation, e.corrections.revision

    def program_snapshot(self, episode):
        self.episode = episode
        e = self.engine
        def packed(x):
            return np.array(json.dumps(x, ensure_ascii=False, default=str))
        with e._lock:
            objects = [e._obj_to_summary(x, e.stamp) for x in e.objects.values()]
            last = e.current_job.to_dict() if e.current_job else {}
        data = dict(robot_json=packed(self.link.robot()), native_objects_json=packed(objects),
                    program_tracks_json=packed(e.corrections.snapshot()), last_motion_json=packed(last))
        cam = self.link.local.camera
        if cam in self.intrinsics:
            data['K'] = self.intrinsics[cam]
        return data

    def finish_program_cell(self, result, episode, handle, sample, version):
        e = self.engine
        if version != self.review_version() or episode != self.episode or e.binding.busy():
            raise ValueError("State changed, remeasure before committing")
        out = {}
        if isinstance(result, dict) and 'ego_updates' in result:
            out['writes'] = e.corrections.commit(result['ego_updates'], handle, float(sample['stamp']), sample)
            e.binding.invalidate_receipts()
        if 'sam_mask' in sample:
            self.sam_cells += 1
        return out

    def frame(self):
        cam = self.estimator.primary_camera
        _, frame = public_frame(self, cam, False)
        if cam in self.intrinsics:
            frame['K'] = self.intrinsics[cam]
        return frame, self.link.robot()

    def run(self, body):
        e = self.engine
        with e.binding.serial:
            if e.binding.busy():
                raise ValueError("Wait for motion before running a new cell. Installed callbacks remain active.")
            self.link.local.camera = body.get('camera') or self.estimator.primary_camera
            r = self.python.run(body)
            e.audit('cells', ok=r.get('ok'), sam=bool(body.get('sam')), id=r.get('program_id'),
                    frame=r.get('frame_id'), writes=r.get('writes', []))
            return r


class UniversalPrograms:
    """Use unmodified Universal perception, native predict, skills and Robot Port commands."""
    engine_name = 'universal'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.out_dir is None:
            raise ValueError("Universal requires an episode output directory")
        if self._graspnet_enabled():
            self.advertised_skills = (*self.advertised_skills, *_CONTACT_SKILLS)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.corrections = universal_objects.attach(self)
        self.cells = _Cells(self)
        self.locator = PointLocator.configured(self._cameras, self._primary_camera, self.location_frame)
        self.hooks = Hooks(self.out_dir, self.cells.frame)
        self.binding = universal_hooks.install(self, self.hooks, lambda: self.cells.sam_cells > 0, self.after_motion)
        self.trial_clock = None
        self.audit("engine", engine=self.engine_name, runtime=type(self).__name__,
                   body=self.body, cameras=list(self._cameras))

    def audit(self, file, **kw):
        with (self.out_dir/(file+'.jsonl')).open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(wall=time.time(), **kw), ensure_ascii=False, default=str)+'\n')

    def after_motion(self):
        self.corrections.invalidate()

    def summary(self):
        info = super().summary()
        if not hasattr(self,'hooks'):
            return info
        info.update(engine=self.engine_name, program_tracks=self.corrections.snapshot(),
                    rgbdCameras=list(self._cameras), samCells=self.cells.sam_cells,
                    plugin=self.hooks.status())
        if not getattr(self, 'omit_recent_programs', False):
            info['recent_programs'] = self.cells.python.recent_programs(self.cells.episode)
        if self.trial_clock:
            info['trialClock'] = self.trial_clock()
        return info

    def location_frame(self, camera):
        _, sample = public_frame(self.cells, camera, False)
        if camera in self.cells.intrinsics:
            sample['K'] = self.cells.intrinsics[camera]
        return sample

    def locate(self, query, body):
        with self.binding.serial:
            if self.binding.busy():
                raise ValueError("Wait for motion before locating a target")
            if (self.out_dir / "terminal.json").exists():
                raise ValueError("Trial ended before localization")
            self.cells.python._point = None
            version = self.cells.review_version()
            result, frame, mask = self.locator.locate(body, with_sensor=True)
            episode = self.cells.link.local.header['episode']
            if version != self.cells.review_version() or (self.out_dir / "terminal.json").exists():
                raise ValueError("Trial or robot state changed during localization")
            if result['found']:
                snapshot = {k: np.array(frame[k], copy=True) for k in (
                    'camera', 'stamp', 'K', 'T_odom_camera', 'rgb', 'depth_mm')}
                sensor = snapshot, mask.astype(bool), result['target'], result['status'], list(result['point_xy'])
                self.cells.python._point = episode, version, sensor
            self.audit("locations", **result)
            return result

    def control(self):
        return dict(super().control(), engine=self.engine_name, assemblyProfile='off',
                    perceptionPython=True, pythonBeliefMode='correct-egostate', runtimePlugins=True,
                    explicitWaypoints=self.lite is not None, requirePlugin=True,
                    contactSkills=self._graspnet_enabled(),
                    rgbdEstimator='universal', **(self.locator.capabilities() if self.locator else {}))

    def program_routes(self):
        routes = {('POST','/ego/perception/python'): lambda q,b: self.cells.run(b),
                  ('POST','/ego/estimator/plugin'): lambda q,b: self.hooks.manage(b)}
        if self.locator:
            routes[LOCATE] = self.locate
        return routes

    def stop(self):
        try:
            super().stop()
        finally:
            self.hooks.close()
