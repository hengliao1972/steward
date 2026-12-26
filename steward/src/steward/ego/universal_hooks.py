"""Per-episode callbacks for UniversalEgoRuntime. The native planner and skills still run."""
import copy
import functools
import json
import threading
import time
from types import SimpleNamespace

from steward.ego.universal_runtime import _SkillAborted


_HELP = (
    "skill is the real Universal skill, params contains the original arguments plus "
    "params['plan'] (the native geometric plan, not necessarily a waypoint list). "
    "Use .get for optional keys. During install/test skill='preview' with a synthetic command. "
    "During motion execution.phase is the controller phase and waypoint is a command index. "
    "Inspect execution.command, including base, joints, tcp and gripper as applicable. "
    "A mobile base can move inside manipulation skills. Commands can stay latched. "
    "The callbacks operate at command boundaries and periodic clock samples."
)


def install(runtime, hooks, ready, invalidate):
    """Install once on a new Universal runtime and its dedicated bench_hooks.Hooks instance."""
    if hasattr(runtime, "_universal_callbacks"):
        raise ValueError("Universal callbacks already installed")
    binding = _Binding(runtime, hooks, ready, invalidate)
    runtime._universal_callbacks = binding
    return binding


class _Binding:
    def __init__(self, rt, hooks, ready, invalidate):
        self.rt, self.hooks = rt, hooks
        self.ready, self.invalidate = ready, invalidate
        self.serial = threading.RLock()
        self.local = threading.local()
        self.generation = 0
        self.atomic = False
        self.sync = str(rt.body).startswith("robotwin") or rt._dual_arm_cmd_mode == "joints_map"
        self._sample, self._manage = hooks._sample, hooks.manage
        self._predict, self._run, self._explore = rt.predict, rt.run, rt.explore
        self._worker = rt._execute_job_worker
        self._send, self._step = rt._send_cmd, rt._step_clock
        hooks._sample, hooks.manage = self.sample, self.manage
        rt.predict, rt.run, rt.explore = self.predict, self.run, self.explore
        rt._execute_job_worker = self.worker
        rt._send_cmd, rt._step_clock = self.send, self.step
        for key in ("move_tcp_delta", "actuate_gripper", "base_delta"):
            setattr(rt, key, self.wrap_atomic(key, getattr(rt, key)))

    def busy(self):
        job = self.rt.current_job
        return self.atomic or (job is not None and job.state == "running")

    def invalidate_receipts(self):
        with self.serial:
            self.generation += 1

    def _audit(self, event, **data):
        row = dict(event=event, wall=time.time(), generation=self.generation,
                   revision=self.hooks.revision, **data)
        with (self.hooks.root / "native_hooks.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def sample(self):
        meta, pixels = self._sample()
        return dict(meta, skill=getattr(self.local, "skill", "preview")), pixels

    def manage(self, req):
        if req.get("action") in ("inspect", "status"):
            out = self._manage(req)
            if "api" in out:
                help_text = _HELP if getattr(self.rt, "legacy_skills", True) else (
                    "skill is move_arms, move_tcp_delta, gripper or base_delta. "
                    "During testing skill is preview. Inspect params['waypoints'] and params['commands']. "
                )
                out["api"] = out["api"].replace(
                    "skill='move_arms', params (including waypoints, commands, tracks), execution.",
                    "skill, params, execution. " + help_text)
            return out
        with self.serial:
            if self.busy():
                raise ValueError("Wait for native motion to end before changing plugins")
            return self._manage(req)

    def _require(self):
        if self.busy():
            raise ValueError("A native motion is in progress, wait before replanning")
        if not self.ready():
            raise ValueError("First run a successful sam=true Python cell")
        if getattr(self.rt, "require_plugin", True) and not self.hooks.active:
            raise ValueError("First run a successful sam=true Python cell and install all three callbacks")

    def _check_plan(self, skill, params, plan):
        if not self.hooks.active and not getattr(self.rt, "require_plugin", True):
            return
        self.local.skill = skill
        try:
            out = self.hooks.event("on_plan", dict(params, plan=plan))
            if out.get("reject"):
                raise ValueError("plugin veto: " + out["reject"])
        finally:
            del self.local.skill

    def predict(self, skill, params):
        with self.serial:
            self._require()
            receipt = self._predict(skill, params)
            rid = receipt["id"]
            if receipt["feasible"] and receipt["withinRiskLimit"]:
                # Native predict returns a copy. Persist the decision on the original
                # too, so _consume_receipt and the receipt endpoint agree with it.
                veto = None
                try:
                    self._check_plan(skill, receipt["params"], receipt["plan"])
                except Exception as exc:
                    veto = str(exc)[:1200]
                with self.rt._lock:
                    current = self.rt.receipts[rid]
                    if veto is not None:
                        current.update(feasible=False, withinRiskLimit=False, risk=1.0,
                                       issues=[*current["issues"], veto])
                    current.update(pluginRevision=self.hooks.revision, pluginGeneration=self.generation)
                    receipt = copy.deepcopy(current)
            self._audit("predict", receipt=receipt)
            return receipt

    def run(self, receipt_id, owner=None):
        with self.serial:
            self._require()
            receipt = self.rt.receipt(receipt_id)
            if receipt.get("feasible") and receipt.get("withinRiskLimit") and (
                receipt.get("pluginRevision") != self.hooks.revision or
                receipt.get("pluginGeneration") != self.generation
            ):
                raise ValueError("Native plan invalidated by motion, plugin or perception update. Predict again.")
            return self._run(receipt_id, owner)

    def explore(self, owner=None, timeout_s=120.0):
        with self.serial:
            self._require()
            self._check_plan("look_around", {}, {"timeoutS": timeout_s})
            return self._explore(owner, timeout_s)

    def _begin(self, jid, skill, params, plan):
        self.local.skill = skill
        self.local.ctx = SimpleNamespace(
            job=jid, params=dict(params, plan=plan), initial=int(self.rt._episode_step_count),
            ticks=0, commands=0, last_tick=-4, last_cmd={}, mode=None, pause=None)
        return self.local.ctx

    def _finish(self):
        del self.local.skill, self.local.ctx
        self.invalidate_receipts()
        self.invalidate()

    def worker(self, job, skill, plan):
        # Delay publishing the terminal state and signalling wait() until the
        # plugin reason is attached and the previous pose estimates are stale.
        work = copy.copy(job)
        work.done = threading.Event()
        params = self.rt.receipts.get(job.receipt, {}).get("params", {})
        ctx = self._begin(job.id, skill, params, plan)
        try:
            self._worker(work, skill, plan)
        except Exception as exc:
            work.state, work.message = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            if ctx.pause:
                work.state = "stopped"
                work.message = ctx.pause["reason"]
                work.postcondition = dict(work.postcondition or {}, plugin=ctx.pause)
            try:
                self._audit("job", job=work.to_dict(), commands=ctx.commands, ticks=ctx.ticks)
                self._finish()
            except Exception as exc:
                work.state = "failed"
                work.message += f" / invalidation error: {exc}"
            with self.rt._lock:
                job.log, job.timing = work.log, work.timing
                job.message, job.postcondition = work.message, work.postcondition
                job.state = work.state
                job.done.set()

    def wrap_atomic(self, key, original):
        @functools.wraps(original)
        def guarded(request=None):
            with self.serial:
                self._require()
                params = {k: v for k, v in (request or {}).items() if k != "owner"}
                self._check_plan(key, params, {})
                self.atomic = True
                ctx = self._begin(key, key, params, {})
                try:
                    result = original(request)
                    if ctx.pause:
                        raise RuntimeError(ctx.pause["reason"])
                    return result
                finally:
                    self.atomic = False
                    self._finish()
                    self._audit("atomic", skill=key, pause=ctx.pause, commands=ctx.commands, ticks=ctx.ticks)
        return guarded

    def _monitor(self, command=None):
        rt = self.rt
        ctx = getattr(self.local, "ctx", None)
        if ctx is None:
            raise RuntimeError("Unscoped native motion refused")
        if ctx.pause or rt._stop_event.is_set():
            raise _SkillAborted(ctx.pause["reason"] if ctx.pause else "stopped by operator")
        phase = rt._skill_phase if rt._skill_budget_active else self.local.skill
        new = command is not None
        cmd = command if new else ctx.last_cmd
        mode = (phase, tuple(sorted(cmd)))
        if ctx.ticks - ctx.last_tick < 4 and mode == ctx.mode and not (
            new and (self.sync or "base" in cmd or any(k.startswith("gripper") for k in cmd))
        ):
            return ctx
        execution = dict(
            job=ctx.job, skill=self.local.skill, phase=phase,
            stage="before_command" if new else "tracking",
            base_motion="fixed" if rt.fixed_base else "possible",
            command=cmd, waypoint=ctx.commands if new else max(0, ctx.commands - 1),
            clock_ticks=ctx.ticks,
            elapsed_physics_steps=max(0, int(rt._episode_step_count) - ctx.initial))
        try:
            if not self.hooks.active:
                if not getattr(rt, "require_plugin", True):
                    verdict = {"action": "continue"}
                else:
                    raise RuntimeError("plugin inactive")
            else:
                verdict = self.hooks.event("on_motion", ctx.params, execution)
        except Exception as exc:
            verdict = {"action": "request_agent", "reason": str(exc)[:800]}
        if verdict.get("action", "continue") != "continue":
            action = verdict["action"]
            reason = f"on_motion {action}: {verdict.get('reason') or 're-observe and replan'}"
            ctx.pause = dict(action=action, reason=reason, phase=phase, commandIndex=execution["waypoint"])
            # Even if an intermediate native recovery routine catches the exception,
            # subsequent commands and clock advances are blocked for this job.
            rt._stop_event.set()
            raise _SkillAborted(reason)
        ctx.last_tick, ctx.mode = ctx.ticks, mode
        return ctx

    def send(self, cmd):
        ctx = self._monitor(cmd)
        result = self._send(cmd)
        ctx.last_cmd = cmd
        ctx.commands += 1
        return result

    def step(self, dt=0.04):
        ctx = self._monitor()
        result = self._step(dt)
        ctx.ticks += 1
        return result
