"""Run a macro robot port so that the original Steward Ego can drive it.

The original Ego commands a fixed-root generated body in planar terms (``lift``, ``reach``, ``wrist_yaw``,
``wrist_roll``, ``wrist_pitch`` and a heading-only ``base``), the same protocol the RoboCasa and SimplerEnv adapters
translate. This wrapper adds that translation on top of the port's own TCP-pose command and reports the planar
values next to the real joint encoders. It also sends the port's evaluator record, one JSON line per change, to
``$STEWARD_EVAL_FD`` (``success_ever`` = the port's own ``success``). The port, its benchmark settings and its
success check are unchanged.

usage: planar_bridge.py <port module> <port args...>   (e.g. planar_bridge.py calvin_port --jobs ... --job ...)
"""
import importlib
import json
import math
import os
import sys

import numpy as np

PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
BASE_TRANSLATION_TOL = 0.02  # m: a base command that translates more than this is refused (the root is fixed)
# Official finger-encoder holding translation (same convention as robocasa_port / simplerenv_port):
# commanded closed, fingers stopped, remaining gap above FINGER_HOLD_GAP_M.
GRIP_SETTLE_STEPS = 20  # max official control steps a gripper change may take to settle, all counted
FINGER_SETTLE_M = 0.0005  # finger gap change over one control step below which the fingers have stopped
FINGER_HOLD_GAP_M = 0.004
TRACE_ENABLED = os.environ.get("STEWARD_BRIDGE_TRACE", "").lower() in ("1", "true", "yes")

with open(os.environ["STEWARD_PROFILE_PATH"]) as f:
    PROFILE = json.load(f)
if not PROFILE["base"].get("fixedRoot"):
    raise SystemExit("planar_bridge: fixed-root profiles only")
_ARM = PROFILE["arms"][0]
TOOL_OFFSET = float(_ARM.get("tool_offset") or 0.0)
PIVOT = (float(PROFILE["base"]["pivot"][0]), float(PROFILE["base"]["pivot"][1]))
LATERAL = float(_ARM.get("lateral") or 0.0)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _wrap_pi(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _tool_down(R):
    """The TCP orientation nearest to R whose approach axis (the TCP axis closest to straight down) points exactly
    down: the zero of the planar wrist angles."""
    down = np.array([0.0, 0.0, -1.0])
    k = int(np.argmax(np.abs(R.T @ down)))
    s = 1.0 if (R[:, k] @ down) > 0 else -1.0
    j = (k + 1) % 3
    u = R[:, j].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    cols = [None, None, None]
    cols[k] = s * down
    cols[j] = u
    i = 3 - k - j
    cols[i] = np.cross(cols[(i + 1) % 3], cols[(i + 2) % 3])
    return np.stack(cols, axis=1)


def _state(self):
    st = getattr(self, "_planar", None)
    if st is None:
        T = self.tcp_root()
        st = {"heading": 0.0, "heading_reached": 0.0, "tool_down": _tool_down(T[:3, :3])}
        self._planar = st
    return st


def _trace_log(self, rec):
    if not TRACE_ENABLED:
        return
    out_dir = getattr(self, "out", None)
    if not out_dir:
        return
    try:
        with open(os.path.join(out_dir, "cmd_trace.jsonl"), "a") as tf:
            tf.write(json.dumps(rec, sort_keys=True) + "\n")
    except OSError:
        pass


def _r5(v):
    return round(float(v), 5)


def _r5_dict(d):
    return {k: _r5(v) for k, v in d.items()}


def _r5_vec(a):
    return [_r5(x) for x in a]


def _finger_gap(self, g):
    """Remaining jaw gap in metres from official finger joint encoders, or None if unavailable.

    Parallel jaws whose finger joints close toward 0 (e.g. Franka Panda) have gap = sum(|q|).
    Jaws whose finger joints open at 0 and close toward their stroke limits (e.g. Sawyer ``r_close``/``l_close``)
    have remaining gap = stroke_sum - sum(|q|), with stroke_sum read from the model's joint limits.
    """
    fq = (g or {}).get("fingerQpos")
    if not fq or len(fq) < 2:
        return None
    s = float(sum(abs(float(x)) for x in fq))
    fnames = tuple(getattr(self, "finger_names", ()) or ())
    if fnames and all("close" in str(n).lower() for n in fnames):
        m = getattr(self, "m", None)
        if m is not None:
            try:
                stroke = sum(float(max(abs(lo), abs(hi))) for lo, hi in (m.joint(n).range for n in fnames))
                return stroke - s
            except Exception:
                return None
        return None
    return s


def _enrich_gripper(self, g):
    if not isinstance(g, dict):
        return g
    if g.get("holding") is None and g.get("fingerQpos"):
        gap = _finger_gap(self, g)
        if gap is not None:
            st = _state(self)
            gap_prev = st.get("gap_prev")
            settled = st.get("grip_steps", 0) >= 2 and (gap_prev is None or abs(gap - gap_prev) < FINGER_SETTLE_M)
            g = dict(g)
            g["holding"] = bool(st.get("closed") and settled and gap > FINGER_HOLD_GAP_M)
    return g


def virtual_joints(self):
    st = _state(self)
    T = self.tcp_root()
    Rp = _rz(st["heading"])
    p0 = np.array([PIVOT[0], PIVOT[1], 0.0])
    p = Rp.T @ (T[:3, 3] - p0)
    Rt = Rp.T @ T[:3, :3] @ st["tool_down"].T
    return {"lift": float(T[2, 3]), "reach": float(p[0] - TOOL_OFFSET),
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}


def _goal(self, v):
    st = _state(self)
    Rp = _rz(st["heading"])
    p = np.array([PIVOT[0], PIVOT[1], 0.0]) + Rp @ np.array([TOOL_OFFSET + v["reach"], LATERAL, 0.0])
    p[2] = v["lift"]
    T = np.eye(4)
    T[:3, :3] = Rp @ _rz(v["wrist_yaw"]) @ _ry(-v["wrist_pitch"]) @ _rx(v["wrist_roll"]) @ st["tool_down"]
    T[:3, 3] = p
    return T


def _actual_heading(self):
    """Reported odometry yaw: 0.0 at startup; during a pure-base turn tracks the slower of physical TCP azimuth
    and wrist-orientation heading so a turn waits for the physical arm to finish swinging, snapping to commanded
    heading once ``_moving(self)`` becomes False (arrived or stalled)."""
    st = _state(self)
    target = float(st["heading"])
    turn_vj = st.get("turn_vj")
    if turn_vj is None:
        return float(st.get("heading_reached", target))
    if not _moving(self):
        st["heading_reached"] = target
        return target
    T = self.tcp_root()
    dx = float(T[0, 3]) - PIVOT[0]
    dy = float(T[1, 3]) - PIVOT[1]
    cands = []
    if math.hypot(dx, dy) > 0.05:
        r_eff = max(1e-6, TOOL_OFFSET + float(turn_vj["reach"]))
        cands.append(_wrap_pi(math.atan2(dy, dx) - math.atan2(LATERAL, r_eff)))
    Rt = T[:3, :3] @ st["tool_down"].T
    cands.append(_wrap_pi(math.atan2(Rt[1, 0], Rt[0, 0]) - float(turn_vj["wrist_yaw"])))
    best = max(cands, key=lambda h: abs(_wrap_pi(target - h)))
    st["heading_reached"] = best
    return best


def make_wrap_command(unsupported_cls):
    def wrap_command(cls):
        orig = cls.__dict__["command"]

        def command(self, cmd):
            joints = dict(cmd.get("joints") or {})
            unknown = sorted(set(cmd) - {*PLANAR, "joints", "gripper", "base", "tcp"}) + sorted(set(joints) - set(PLANAR))
            if unknown:
                raise unsupported_cls(
                    f"not translatable to the benchmark's action (fixed-root arm, TCP pose + gripper): {unknown}"
                )
            st = _state(self)
            out = {k: cmd[k] for k in ("gripper", "tcp") if k in cmd}
            heading_before = float(st["heading"])
            T_before = self.tcp_root()
            # Snapshot live virtual joints before updating heading so a turn does not inject spurious wrist_yaw.
            prev_vj = virtual_joints(self)
            turn = False
            if "base" in cmd:
                bx, by, byaw = (float(x) for x in cmd["base"])
                if math.hypot(bx, by) > BASE_TRANSLATION_TOL:
                    raise unsupported_cls(
                        f"the root is fixed: a base translation of ({bx:.3f}, {by:.3f}) m is not translatable; "
                        f"only the heading of the arm's plane turns"
                    )
                st["heading"] = _wrap_pi(byaw)
                turn = True
            heading_after = float(st["heading"])
            planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
            planar.update({k: float(x) for k, x in joints.items()})
            target_planar = None
            goal_tcp_pos = None
            if turn and not planar and "tcp" not in cmd:
                # Hold the turn-start planar pose across consecutive pure-base ramp ticks so tracking lag does not
                # accumulate into wrist_yaw or reach.
                if st.get("turn_vj") is None:
                    st["turn_vj"] = dict(prev_vj)
                target_planar = {k: float(st["turn_vj"][k]) for k in PLANAR}
                goal_T = _goal(self, target_planar)
                out["tcp"] = goal_T.tolist()
                goal_tcp_pos = [float(x) for x in goal_T[:3, 3]]
            else:
                st["turn_vj"] = None
                st["heading_reached"] = float(st["heading"])
                if planar:
                    # Merge directly onto live virtual joints so an unreachable axis command never poisons later axes.
                    v = {**prev_vj, **planar}
                    target_planar = {k: float(v[k]) for k in PLANAR}
                    goal_T = _goal(self, target_planar)
                    out["tcp"] = goal_T.tolist()
                    goal_tcp_pos = [float(x) for x in goal_T[:3, 3]]
            if "tcp" in out:
                new = np.asarray(out["tcp"], float).reshape(4, 4)
                if goal_tcp_pos is None:
                    goal_tcp_pos = [float(x) for x in new[:3, 3]]
                old = st.get("goal_T")
                if old is None or np.linalg.norm(new[:3, 3] - old[:3, 3]) > 0.002 or np.abs(new[:3, :3] - old[:3, :3]).max() > 0.02:
                    st["hist"] = []  # a new goal: the arm gets STALL_STEPS fresh steps before it can count as stopped
                st["goal_T"] = new
            grip_changed = False
            if "gripper" in out:
                g = out["gripper"]
                closed = (next(iter(g.values())) if isinstance(g, dict) else g) == "close"
                if closed != st.get("closed"):
                    grip_changed = True
                st["closed"] = closed
            ik_fail_before = getattr(self, "ik_fail", None)
            r = orig(self, out)
            grip_after = None
            if grip_changed:
                orig_wait = getattr(self.__class__, "_orig_wait_until", None)
                st["grip_steps"] = 0
                prev_gap = _finger_gap(self, self.gripper()) if hasattr(self, "gripper") else None
                st["gap_prev"] = prev_gap
                if orig_wait is not None:
                    sim = None
                    for _ in range(GRIP_SETTLE_STEPS):
                        prev_gap = _finger_gap(self, self.gripper()) if hasattr(self, "gripper") else None
                        sim = orig_wait(self, None, 1e-6, 600.0)
                        st["grip_steps"] += 1
                        st["gap_prev"] = prev_gap
                        cur_gap = _finger_gap(self, self.gripper()) if hasattr(self, "gripper") else None
                        if (st["grip_steps"] >= 2 and cur_gap is not None and prev_gap is not None
                                and abs(cur_gap - prev_gap) < FINGER_SETTLE_M):
                            break
                    if sim is not None and isinstance(r, dict) and "t" in r:
                        r["t"] = float(sim)
                if hasattr(self, "gripper"):
                    grip_after = _enrich_gripper(self, self.gripper())
            if isinstance(r, dict) and "t" in r:
                r["t"] = float(r["t"]) + st.get("toff", 0.0)
            if TRACE_ENABLED:
                st["cmd_pending_trace"] = True
                rec = {
                    "event": "command",
                    "t": _r5(r["t"]) if isinstance(r, dict) and "t" in r else None,
                    "steps": getattr(self, "steps", None),
                    "cmd_in": cmd,
                    "heading_before": _r5(heading_before),
                    "heading_after": _r5(heading_after),
                    "prev_vj": _r5_dict(prev_vj),
                    "target_planar": _r5_dict(target_planar) if target_planar is not None else None,
                    "goal_tcp_pos": _r5_vec(goal_tcp_pos) if goal_tcp_pos is not None else None,
                    "actual_tcp_pos_before": _r5_vec(T_before[:3, 3]),
                }
                if grip_after is not None:
                    rec["gripper_after"] = grip_after
                if ik_fail_before is not None:
                    ik_fail_after = int(getattr(self, "ik_fail", ik_fail_before))
                    rec["ik_ok"] = (ik_fail_after == int(ik_fail_before))
                    rec["ik_fail_total"] = ik_fail_after
                _trace_log(self, rec)
            return r
        cls.command = command
    return wrap_command


def wrap_joints(cls):
    orig = cls.__dict__["joints"]

    def joints(self):
        out = orig(self)
        out.update(virtual_joints(self))
        return out
    cls.joints = joints


def wrap_proprio(cls):
    orig = cls.__dict__["proprioception"]

    def proprioception(self):
        r = orig(self)
        r["joints"] = self.joints()
        if "gripper" in r:
            r["gripper"] = _enrich_gripper(self, r["gripper"])
        if isinstance(r.get("grippers"), dict):
            r["grippers"] = {k: _enrich_gripper(self, v) for k, v in r["grippers"].items()}
        if "stamp" in r:
            r["stamp"] = float(r["stamp"]) + _state(self).get("toff", 0.0)
        r["odometry"] = {"x": 0.0, "y": 0.0, "yaw": float(_actual_heading(self)), "sigma": {"pos": 0.0, "yaw": 0.0}}
        return r
    cls.proprioception = proprioception


# ---- clock: the benchmark advances only while the robot acts --------------------------------------------------
# Every env.step still counts against the official horizon. While the robot stands still (arm at its commanded pose
# or no longer moving, gripper settled) a clock wait does not step the benchmark: the world is frozen and only
# Steward's clock moves (an offset added to every time stamp the port reports). Thinking and observing therefore
# cost no benchmark steps, the way a policy's inference time costs none in the official evaluators.
ARM_AT_GOAL_M, ARM_AT_GOAL_RAD = 0.005, 0.03
STALL_STEPS, STALL_M = 20, 0.0003  # stopped: the distance to the goal shrank by less than STALL_M over STALL_STEPS steps


def _moving(self):
    st = _state(self)
    goal = st.get("goal_T")
    if goal is None:
        return False
    T = self.tcp_root()
    dp = float(np.linalg.norm(T[:3, 3] - goal[:3, 3]))
    dR = T[:3, :3].T @ goal[:3, :3]
    da = float(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0))))
    if dp < ARM_AT_GOAL_M and da < ARM_AT_GOAL_RAD:
        return False
    hist = st.setdefault("hist", [])  # distance to the goal after each stepped step since the goal was set
    return len(hist) < STALL_STEPS or hist[-STALL_STEPS] - hist[-1] >= STALL_M  # still closing in on the goal


def wrap_wait(cls):
    orig = cls.__dict__["wait_until"]
    cls._orig_wait_until = orig

    def wait_until(self, until, seconds, wall_timeout):
        st = _state(self)
        toff = st.setdefault("toff", 0.0)
        steps_before = getattr(self, "steps", None)
        now = orig(self, None, 0.0, wall_timeout) + toff
        target = (now if until is None else float(until)) + float(seconds)
        ret = now
        try:
            while now < target - 1e-9:
                if not _moving(self):
                    st["toff"] = toff = toff + (target - now)
                    ret = target
                    return ret
                if hasattr(self, "gripper"):
                    st["gap_prev"] = _finger_gap(self, self.gripper())
                sim = orig(self, None, 1e-6, wall_timeout)  # exactly one official step
                st["grip_steps"] = st.get("grip_steps", GRIP_SETTLE_STEPS) + 1
                goal = st.get("goal_T")
                if goal is not None:
                    st.setdefault("hist", []).append(float(np.linalg.norm(self.tcp_root()[:3, 3] - goal[:3, 3])))
                    del st["hist"][:-STALL_STEPS]
                now = sim + toff
            ret = now
            return ret
        finally:
            if TRACE_ENABLED:
                steps_after = getattr(self, "steps", None)
                pending = st.pop("cmd_pending_trace", False)
                if pending or steps_after != steps_before:
                    T_after = self.tcp_root()
                    vj_after = virtual_joints(self)
                    goal = st.get("goal_T")
                    dp = float(np.linalg.norm(T_after[:3, 3] - goal[:3, 3])) if goal is not None else None
                    _trace_log(self, {
                        "event": "wait_done",
                        "t": _r5(ret),
                        "steps_before": steps_before,
                        "steps_after": steps_after,
                        "heading": _r5(st["heading"]),
                        "actual_tcp_pos": _r5_vec(T_after[:3, 3]),
                        "actual_vj": _r5_dict(vj_after),
                        "goal_tcp_pos": _r5_vec(goal[:3, 3]) if goal is not None else None,
                        "dp_m": _r5(dp) if dp is not None else None,
                        "moving": bool(_moving(self)),
                    })
    cls.wait_until = wait_until


def wrap_kin(cls):
    orig = cls.__dict__["kinematics"]

    def kinematics(self):
        r = orig(self)
        if "stamp" in r:
            r["stamp"] = float(r["stamp"]) + _state(self).get("toff", 0.0)
        r["joint_encoders"] = self.joints()
        return r
    cls.kinematics = kinematics


def install_wrappers(mod, lb, pipe=None):
    last = [None]

    def wrap_dump(cls):
        orig = cls.__dict__["_dump"]

        def _dump(self):
            orig(self)
            if pipe is None:
                return
            try:
                with open(os.path.join(self.out, "eval.json")) as f:
                    rec = json.load(f)
                line = {k: rec.get(k) for k in ("lang", "steps", "horizon_steps", "success_now", "success_step", "task")}
                line["success_ever"] = bool(rec.get("success"))
                key = json.dumps(line, sort_keys=True)
                if key != last[0]:
                    last[0] = key
                    pipe.write(key + "\n")
            except (OSError, ValueError):
                pass
        cls._dump = _dump

    wrap_command = make_wrap_command(lb.Unsupported)
    for m in {id(mod): mod, id(lb): lb}.values():
        for obj in list(vars(m).values()):
            if isinstance(obj, type) and hasattr(obj, "tcp_root"):
                for meth, wrap in (("command", wrap_command), ("joints", wrap_joints), ("kinematics", wrap_kin),
                                   ("proprioception", wrap_proprio), ("_dump", wrap_dump), ("wait_until", wrap_wait)):
                    if meth in obj.__dict__:
                        wrap(obj)


if __name__ == "__main__":
    name = sys.argv[1]
    sys.argv = [name + ".py"] + sys.argv[2:]
    from renderer_factory import configure_port

    configure_port(name.removesuffix("_port"))
    mod = importlib.import_module(name)
    lb = sys.modules.get("libero_port", sys.modules.get("lb_macro_port", mod))
    fd = os.environ.get("STEWARD_EVAL_FD")
    pipe = os.fdopen(int(fd), "w", buffering=1) if fd else None
    install_wrappers(mod, lb, pipe=pipe)
    mod.main()
