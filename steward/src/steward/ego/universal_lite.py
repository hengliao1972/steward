"""Universal perception with explicit motion and opt-in native skills."""
import ast
import copy
import json
import os
from pathlib import Path
import numpy as np
from steward.ego.universal_plus import UniversalPlusRuntime
from steward.ego.point_location import LOCATE
from steward.ego.universal_runtime import _SkillAborted
from steward.ego.lite_motion import LiteMotion
from steward.ego.lite_port_motion import Rig, GUIDES, COMMON, xyzq


_LITE_ROUTES = {
    ('GET', '/ego/control'), ('GET', '/ego/state'), ('GET', '/ego/summary'),
    ('POST', '/ego/perception/python'), ('POST', '/ego/estimator/plugin'),
    ('POST', '/ego/predict'), ('GET', '/ego/receipt'), ('POST', '/skill/run'),
    ('GET', '/skill/status'), ('POST', '/skill/wait'), ('POST', '/skill/stop'),
    ('POST', '/ego/alert'), ('POST', '/ego/move-tcp-delta'), ('POST', '/ego/gripper'),
    ('POST', '/ego/base-delta'),
}


def _disabled(*args, **kwargs):
    raise ValueError('Native skills disabled in universal_lite. Use move_arms or atomic commands.')


class _MeasuredBody:
    """Encoder FK in the calibrated odometry frame, independent of object IDs."""
    def __init__(self, rt):
        self.rt = rt
        self.group = rt.body.split('-')[0]
        if self.group not in GUIDES:
            raise ValueError('universal_lite requires a supported external robot profile')
        self.rig = Rig(rt.body)
        # Resolve explicit joint names against the same public identity as the native runtime.
        self.id = dict(rt._identity or {})
        self.id.setdefault('joints', list(self.rig.arm['limits']))

    def body(self,s):
        state = {k:s[k] for k in ('stamp','joints','grippers','odometry','ee_contact') if k in s}
        for key in self.rig.tips:
            field={'tcp_L':'tcp_left','tcp_R':'tcp_right','tcp':'tcp'}[key]
            state[field] = xyzq(self.rig.tip(key, s['joints'], s['odometry']))
        return state

    def state(self):
        return self.body(self.rt.link.sensors())


class UniversalLiteRuntime(UniversalPlusRuntime):
    engine_name = 'universal_lite'
    require_plugin = False

    def __init__(self, *args, **kwargs):
        self.legacy_skills = os.getenv('STEWARD_LITE_LEGACY_SKILLS') == '1'
        if not self.legacy_skills:
            self.allowed_ego_routes = _LITE_ROUTES
            # Plus captures these bound methods when installing its plugin guards.
            self.predict = self.run = self.explore = self.observe = _disabled
        super().__init__(*args, **kwargs)
        if not self.legacy_skills and self.locator:
            self.allowed_ego_routes = _LITE_ROUTES | {LOCATE}
        self.robot = _MeasuredBody(self)
        self.lite = LiteMotion(self)
        self.programs = {}
        self._cell_seq = 0
        self._last_native = None
        native = tuple(self.advertised_skills) if self.legacy_skills else ()
        self.advertised_skills = native + ('move_arms',)
        # Plus wraps bound native methods at construction. Dispatch after that wrapping.
        native_busy = self.binding.busy
        self.binding.busy = lambda: native_busy() or self.lite.busy()
        if self.legacy_skills:
            self._native_predict, self._native_run = self.predict, self.run
        else:
            self._native_predict = self._native_run = self.explore = _disabled
        self.predict, self.run = self._dispatch_predict, self._dispatch_run
        self.move_tcp_delta = lambda req=None: self.lite.atomic('move_tcp_delta', req or {})
        self.actuate_gripper = lambda req=None: self.lite.atomic('gripper', req or {})
        self.base_delta = lambda req=None: self.lite.atomic('base_delta', req or {})
        self.cells.link.robot = lambda: self.robot.body(self.cells.link.local.header)
        self._original_snapshot = self.cells.program_snapshot
        self.cells.program_snapshot = self._snapshot
        self._original_cell = self.cells.run
        self.cells.run = self._cell
        self._manage_hooks = self.hooks.manage
        self.hooks.manage = self._plugin

    def _plugin(self, body):
        reply = self._manage_hooks(body)
        if self.legacy_skills and isinstance(reply.get('api'), str):
            reply['api'] = reply['api'].replace(
                'A mobile base can move inside manipulation skills.',
                'Native manipulation cannot drive the base. Only navigate, explicit base waypoints '
                'or ego_base_delta can request base motion on mobile robots.')
        return reply

    def _snapshot(self, episode):
        data = self._original_snapshot(episode)
        if self.lite.current is not None:
            data['last_motion_json'] = np.array(json.dumps(self.lite.current, default=str))
        return data

    def _cell(self, body):
        with self.binding.serial:
            # A handle reuses source, never a previous action. Revoke before sensor
            # capture, so exceptions, empty output and rejected commits all fail closed.
            reuse = body.get('reuse')
            if isinstance(reuse, str):
                self.programs.pop(reuse, None)
            self._cell_seq += 1
            body_to_run = body
            src = body.get('source') if isinstance(body, dict) else None
            if isinstance(src, str):
                try:
                    tree = ast.parse(src)
                except (SyntaxError, ValueError):
                    tree = None
                if tree is not None:
                    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
                    refs = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                    if ({'depth_to_odom', 'mask_points_3d', 'summarize_cameras', 'render_multiview_grid', 'reachability_precheck', 'orient_tcp', 'check_placement_3d'} & refs) - defined:
                        helper = Path(__file__).resolve().parents[3] / 'experiments/agentic/hooks/geometry_helpers.py'
                        if helper.is_file():
                            lib = helper.read_text(encoding='utf8')
                            # Insert library immediately after any leading module docstring / __future__ imports
                            insert_after = 0
                            for node in tree.body:
                                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and insert_after == 0:
                                    insert_after = getattr(node, 'end_lineno', node.lineno)
                                elif isinstance(node, ast.ImportFrom) and node.module == '__future__':
                                    insert_after = getattr(node, 'end_lineno', node.lineno)
                                else:
                                    break
                            lib_lines = [l for l in lib.splitlines() if not l.strip().startswith('from __future__ import ')]
                            src_lines = src.splitlines()
                            merged = src_lines[:insert_after] + lib_lines + src_lines[insert_after:]
                            body_to_run = dict(body, source='\n'.join(merged) + '\n')
            reply = self._original_cell(body_to_run)
            if 'recent_programs' in reply:
                for pid in list(self.programs):
                    if pid not in self.cells.python.programs:
                        self.programs.pop(pid)
            data = reply.get('result')
            if (reply.get('ok') and reply.get('frame_id') and isinstance(data, dict)
                    and isinstance(data.get('waypoints'), list) and data['waypoints']):
                self.programs[reply['program_id']] = dict(
                    generation=self.binding.generation, version=self._cell_seq,
                    frame=reply['frame_id'], waypoints=copy.deepcopy(data['waypoints']))
                reply['canPlanWaypoints'] = True
                reply['waypointVersion'] = self._cell_seq
            return reply

    def _dispatch_predict(self, skill, params):
        if skill!='move_arms':
            return self._native_predict(skill, params)
        with self.binding.serial:
            self.binding._require()
            return self.lite.predict(params)

    def _dispatch_run(self, rid, owner=None):
        if not self._lite_id(rid):
            return self._native_run(rid, owner)
        with self.binding.serial:
            self.binding._require()
            return self.lite.run(rid, owner)

    def _lite_id(self, key):
        if isinstance(key, str) and key.startswith('lite-'):
            return True
        if not self.legacy_skills:
            _disabled()
        return False

    def receipt(self, rid):
        return self.lite.receipt(rid) if self._lite_id(rid) else super().receipt(rid)

    def job(self, jid):
        return self.lite.job(jid) if self._lite_id(jid) else super().job(jid)

    def wait(self, jid, timeout=120.0):
        return self.lite.wait(jid,timeout) if self._lite_id(jid) else super().wait(jid,timeout)

    def stop_motion(self):
        if self.lite.busy():
            key = self.lite.current['id']
            self.lite.stop()
            return {'stopped':key}
        return super().stop_motion()

    def stop(self):
        self.lite.close()
        super().stop()

    def after_motion(self):
        if self.lite.current is not None:
            # Import measured proprioception only. A closed jaw does not identify a new object.
            try:
                hdr = self._read_proprio()
                for side in (('left','right') if self.is_dual_arm else (None,)):
                    grip = self._extract_side_gripper(hdr, side) if side else hdr.get('gripper')
                    if grip and (grip.get('state')=='open' or grip.get('holding') is False):
                        self._set_arm_held(side,None)
            except Exception as exc:
                self.audit('feedback',error=str(exc)[:220])
        super().after_motion()

    def _atomic_api_hint(self):
        # Universal suggests extra HTTP routes and different delta parameters.
        return super()._atomic_api_hint() if self.legacy_skills else None

    def summary(self):
        s = super().summary()
        if not hasattr(self,'lite'):
            return s
        policy = (' Native manipulation cannot drive. Navigate explicitly. Native pick stops after a miss. '
                  if self.legacy_skills else ' Use move_arms or atomic commands only. ')
        guide = GUIDES[self.robot.group]
        if getattr(self, 'core_rules', None) is not None:
            guide = guide.replace('1..100 default 8 at 20 Hz',
                                  '1..100 at 20 Hz, default chosen by the planner, see predicted ticks')
        s.update(motionAPI=guide+COMMON+policy+
                 'Use ego_run_python for fresh pose checks. Skill completion never verifies task success.',
                 measuredBody=self.robot.state(), engine=self.engine_name)
        if self.lite.current is not None:
            s['currentSkill'] = copy.deepcopy(self.lite.current)
        return s

    def _start_job(self, skill, receipt_id, plan):
        if not self.legacy_skills:
            _disabled()
        self.lite.current = None
        return super()._start_job(skill, receipt_id, plan)

    def _handoff(self, reason):
        ctx = self.binding.local.ctx
        ctx.pause = dict(reason=reason, action='request_agent',commandIndex=ctx.commands,phase=self._skill_phase)
        self.audit('handoff', job=ctx.job, skill=self.binding.local.skill, reason=reason)
        self._stop_event.set()
        raise _SkillAborted(reason)

    def _send_cmd(self, cmd):
        # Native planners sometimes send a base nudge without going through _drive_base.
        if 'base' in cmd and self.binding.local.skill != 'navigate':
            self._handoff(f"Automatic base drive blocked before {cmd['base']}. Navigate explicitly or use waypoints.")
        return super()._send_cmd(cmd)

    def _set_gripper(self, action, settle_ticks=12, *, arm=None):
        ctx = self.binding.local.ctx
        if getattr(ctx,'one_pick',False):
            if action=='open' and getattr(ctx,'closed_side',False)==(arm,):
                self._handoff("First native grasp missed. No automatic regrasp. Inspect the actual gripper, remeasure and replan.")
            if action=='close':
                ctx.closed_side = (arm,)
        return super()._set_gripper(action,settle_ticks,arm=arm)

    def _execute_pick(self, job, plan):
        ctx = self.binding.local.ctx
        ctx.one_pick = not plan.get('handoverFrom') and not (self.holding_left or self.holding_right)
        ctx.closed_side = None
        try:
            return super()._execute_pick(job, plan)
        finally:
            ctx.one_pick = False

    def _execute_job_worker(self, job, skill, plan):
        super()._execute_job_worker(job,skill,plan)
        evidence = job.postcondition or {}
        try:
            actual = self.robot.state()
        except Exception:
            actual = None
        job.postcondition = dict(nativeEvidence=evidence, actual=actual, taskVerified=False,
            verification='Native result covers this skill only. Verify the intended physical effect independently with fresh RGB-D.')
        if job.state=='succeeded':
            job.message += ' [skill only; check task with new RGB-D]'
