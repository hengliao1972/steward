"""Episode-local Steward sandbox for official robot ports."""
import hashlib
import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from steward.ego.plugin_worker import PluginProcess, resolve_image


NAMES = ("on_estimate", "on_plan", "on_motion")
API = (
    "Define all three functions on_estimate(ctx), on_plan(ctx), on_motion(ctx) in one Python bundle. "
    "Each hook has 0.25 s, no host I/O, np available. ctx['state'] is a shared persistent dict. "
    "ctx also contains stamp, fresh, camera, rgb (uint8), depth_mm (uint16, zero invalid), "
    "K (adjusted for subsampling), T_odom_camera (OpenCV metres to base), robot (proprioception), "
    "skill='move_arms', params (including waypoints, commands, tracks), execution. K and T are lists, use np.asarray. "
    "Use on_estimate before planning and each execution sample. Preview params can be empty. Camera is the primary fixed view. Return {} or {'note':str}. "
    "Use fresh to avoid counting repeated timestamps twice. Store estimates in ctx['state']. "
    "on_plan sees execution={} and returns {} to allow or {'reject':reason} to veto. "
    "on_motion sees execution with stage, base_motion='fixed' or 'possible', waypoint, command, elapsed_physics_steps. "
    "Return {'action':'continue'|'pause'|'request_agent','reason':str}. Reasons/notes <=240 characters. "
    "Minimal valid returns: on_estimate->{} or {'note':'ok'}; on_plan->{} or {'reject':'why'}; on_motion->{'action':'continue','reason':'ok'}. "
    "A pause or request_agent interrupts the sequence for a new prediction. Hooks cannot issue commands. "
    "Test uses current sensors and a synthetic no-op waypoint with execution.preview on the motion sample. "
    "Test never moves the robot. Install, update and rollback reset memory. Check status for the revision."
)


def _validate(phase, out):
    if out is None or out == {}:
        return {}
    if not isinstance(out, dict):
        raise ValueError(f"{phase} must return a dictionary")
    if phase == "on_estimate" and set(out) == {"note"}:
        text = out["note"]
    elif phase == "on_plan" and set(out) == {"reject"}:
        text = out["reject"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("planner veto requires a reason")
    elif phase == "on_plan" and set(out) == {"note"}:
        text = out["note"]
        if not isinstance(text, str) or len(text) > 240:
            raise ValueError("expected a note or reason of at most 240 characters")
        return {}
    elif phase == "on_plan" and set(out) <= {"action", "reason"} and out.get("action") == "continue":
        text = out.get("reason", "")
        if not isinstance(text, str) or len(text) > 240:
            raise ValueError("expected a note or reason of at most 240 characters")
        return {}
    elif phase == "on_motion" and set(out) <= {"action", "reason"} and out.get("action") in (
            "continue", "pause", "request_agent"):
        text = out.get("reason", "")
    else:
        raise ValueError(
            f"unsupported {phase} proposal keys={sorted(out.keys())}; "
            "expected on_estimate: {} or {'note': str}; "
            "on_plan: {} or {'reject': str}; "
            "on_motion: {'action': 'continue'|'pause'|'request_agent', 'reason': str}"
        )
    if not isinstance(text, str) or len(text) > 240:
        raise ValueError("expected a note or reason of at most 240 characters")
    return out


class Hooks:
    def __init__(self, root, frame):
        self.root, self.frame = Path(root), frame
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.revision = 0
        self.worker = self.current = self.previous = self.last = self.fault = None
        self.stats = Counter()

    @property
    def active(self):
        return self.worker is not None and self.fault is None

    def _log(self, event, **fields):
        line = json.dumps(dict(event=event, wall=time.time(), revision=self.revision, **fields),
                          ensure_ascii=False, allow_nan=False)
        with (self.root / "hooks.jsonl").open("a", encoding="utf8") as stream:
            stream.write(line + "\n")

    def _sample(self):
        f, robot = self.frame()
        depth = f["depth_mm"]
        step = max(1, math.ceil(max(depth.shape) / 320))
        z = depth[::step, ::step].astype("<u2", copy=False)
        rgb = f["rgb"][::step, ::step]
        if rgb.shape != (*z.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("inconsistent RGB-D exposure")
        k = np.array(f["K"], dtype=float, copy=True)
        k[:2] /= step
        meta = dict(stamp=float(f["stamp"]), camera=str(f.get("camera", "top")),
                    image_shape=list(z.shape), K=k.tolist(), robot=robot, skill="move_arms",
                    T_odom_camera=np.asarray(f["T_odom_camera"]).tolist())
        return meta, rgb.tobytes() + z.tobytes()

    def _dispatch(self, worker, phase, sample, params, execution, fresh, live=False):
        meta, pixels = sample
        data = dict(meta, fresh=fresh, params=params, execution=execution)
        outputs = {}
        for hook in ("on_estimate", phase):
            if hook in worker.hooks:
                outputs[hook] = _validate(hook, worker.call(dict(data, phase=hook), pixels))
                if live:
                    self.stats[hook] += 1
        return outputs

    def event(self, phase, params, execution=None):
        with self.lock:
            if phase not in ("on_plan", "on_motion"):
                raise ValueError("expected on_plan or on_motion")
            if self.fault:
                raise RuntimeError(self.fault)
            if not self.worker or not {"on_estimate", phase}.intersection(self.worker.hooks):
                return {}
            try:
                sample = self._sample()
                stamp = sample[0]["stamp"]
                fresh = self.last is None or stamp > self.last["stamp"]
                intent = dict(execution or {}) if phase == "on_motion" else {}
                outputs = self._dispatch(self.worker, phase, sample, params, intent, fresh, live=True)
                proposal = outputs.get(phase, {})
                self.last = dict(phase=phase, stamp=stamp, fresh=fresh, execution=intent, proposal=proposal,
                                 note=outputs.get("on_estimate", {}).get("note", ""), revision=self.revision)
                self._log("runtime", decision=self.last)
                return proposal
            except Exception as exc:
                self.fault = f"{phase} fault, update or remove plugin: {exc}"[:1200]
                self.stats["errors"] += 1
                self._log("runtime_fault", reason=self.fault)
                self.close()
                raise RuntimeError(self.fault) from exc

    def status(self):
        with self.lock:
            return dict(active=self.active, revision=self.revision, stats=dict(self.stats),
                        current=self.current["info"] if self.current else None,
                        rollback=self.previous["info"] if self.previous else None,
                        hooks=self.worker.hooks if self.worker else [], last=self.last, fault=self.fault)

    def manage(self, req):
        with self.lock:
            action = req.get("action")
            if action == "inspect":
                return dict(self.status(), api=API)
            if action == "status":
                return self.status()
            if action not in ("test", "install", "update", "remove", "rollback"):
                raise ValueError("unsupported plugin request")
            if req.get("revision", self.revision) != self.revision:
                raise ValueError("revision changed, inspect status")
            name = req.get("name")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
                raise ValueError("expected a short bundle name")
            if action == "install" and self.current:
                raise ValueError("use update for an existing plugin")
            if action in ("update", "remove", "rollback") and (
                    not self.current or self.current["info"]["name"] != name):
                raise ValueError("supply the installed plugin name")
            if action == "remove":
                self.close()
                self.current = self.previous = self.fault = self.last = None
                self.revision += 1
                self._log(action, name=name)
                return self.status()
            if action == "rollback" and not self.previous:
                raise ValueError("no previous revision")
            source = self.previous["source"] if action == "rollback" else req.get("source")
            if not isinstance(source, str) or not 0 < len(source.encode()) <= 65536:
                raise ValueError("supply complete Python source, 1..65536 bytes")
            image = resolve_image()
            digest = hashlib.sha256(source.encode()).hexdigest()
            try:
                sandbox = PluginProcess(source, image)
                try:
                    if set(sandbox.hooks) != set(NAMES):
                        raise ValueError("define all three functions on_estimate, on_plan and on_motion")
                    sample = self._sample()
                    cmd = {}
                    for side in ("left", "right"):
                        tcp = sample[0]["robot"].get("tcp_" + side)
                        if tcp:
                            cmd["tcp_" + side] = tcp
                    params = dict(waypoints=[cmd],commands=[cmd],tracks=[])
                    simulated = dict(preview=True, stage="preview", base_motion="fixed", waypoint=0,
                                     command=cmd, elapsed_physics_steps=0, clock_ticks=0)
                    plan = self._dispatch(sandbox, "on_plan", sample, params, {}, True)
                    motion = self._dispatch(sandbox, "on_motion", sample, params, simulated, False)
                finally:
                    sandbox.close()
                info = dict(name=name, sha256=digest, hooks=sandbox.hooks, image=image[0])
                preview = dict(plan=plan, motion=motion)
                if action == "test":
                    self._log(action, tested=info, preview=preview)
                    return dict(revision=self.revision, tested=info, preview=preview)
                worker = PluginProcess(source, image)
                try:
                    if worker.hooks != sandbox.hooks:
                        raise ValueError("inconsistent hook list")
                    (self.root / f"hook-r{self.revision+1}.py").write_text(source, encoding="utf8", newline="")
                except Exception:
                    worker.close()
                    raise
            except Exception as exc:
                self._log("validation_failed", action=action, name=name, sha256=digest, reason=str(exc)[:1200])
                raise
            self.close()
            self.previous, self.current = self.current, dict(info=info, source=source)
            self.worker = worker
            self.revision += 1
            self.last = self.fault = None
            self._log(action, **info, preview=preview)
            return dict(self.status(), preview=preview)

    def close(self):
        with self.lock:
            worker, self.worker = self.worker, None
            if worker:
                worker.close()
