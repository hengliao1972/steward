"""Unit tests for fast ContinuousCartesianIKWrapper and DeepSeek Vision helper guards."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from steward.ego.continuous_ik import ContinuousCartesianIKWrapper


class _FakePose:
    def __init__(self, mat: np.ndarray):
        self._mat = np.asarray(mat, dtype=np.float64).reshape(4, 4)

    def to_transformation_matrix(self) -> np.ndarray:
        return self._mat.copy()


class _FakeEntity:
    def __init__(self, T_root: np.ndarray):
        self._T_root = np.asarray(T_root, dtype=np.float64).reshape(4, 4)
        self.root_pose_calls = 0

    def get_root_pose(self) -> _FakePose:
        self.root_pose_calls += 1
        return _FakePose(self._T_root)


def _se3(xyz: tuple[float, float, float], rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


class _MockCpuIKPlanner:
    """Minimal CpuIKPlanner-compatible 6-DoF revolute chain with fixed joints interspersed."""

    def __init__(self):
        self.dt = 1.0 / 250.0
        self.indices = np.array([1, 2, 3, 4, 5, 6], dtype=int)
        self.revolute = np.ones(6, dtype=bool)
        self.lower = np.full(6, -np.pi, dtype=np.float64)
        self.upper = np.full(6, np.pi, dtype=np.float64)
        self.entity = _FakeEntity(_se3((0.1, -0.2, 0.75), (0.0, 0.0, 0.3)))
        # Mix fixed joints (idx=None) and active revolute joints about local +X.
        self.chain = [
            ("fixed", None, _se3((0.0, 0.0, 0.08)), np.linalg.inv(_se3((0.0, 0.0, 0.01)))),
            ("revolute", 1, _se3((0.0, 0.0, 0.05), (0.0, -np.pi / 2, 0.0)), _se3((0.0, 0.0, -0.02))),
            ("revolute", 2, _se3((0.0, 0.12, 0.0), (0.0, np.pi / 2, 0.0)), np.eye(4)),
            ("fixed", None, _se3((0.05, 0.0, 0.02), (0.1, 0.0, 0.0)), np.eye(4)),
            ("revolute", 3, _se3((0.22, 0.0, 0.0), (0.0, 0.0, 0.2)), np.eye(4)),
            ("revolute", 4, _se3((0.20, 0.0, 0.0), (np.pi / 2, 0.0, 0.0)), np.eye(4)),
            ("revolute", 5, _se3((0.0, 0.0, 0.08), (-np.pi / 2, 0.0, 0.0)), np.eye(4)),
            ("revolute", 6, _se3((0.0, 0.0, 0.06), (0.0, 0.2, 0.1)), _se3((0.01, 0.0, 0.0))),
        ]
        self.ee_frame = _se3((0.05, 0.0, 0.04), (0.0, 0.0, -0.15))
        self.audit = []

    def fk(self, full_qpos: np.ndarray) -> np.ndarray:
        matrix = self.entity.get_root_pose().to_transformation_matrix()
        for kind, index, parent, child_inv in self.chain:
            motion = np.eye(4, dtype=np.float64)
            if index is not None:
                if kind.startswith("revolute"):
                    c, s = np.cos(full_qpos[index]), np.sin(full_qpos[index])
                    motion[1:3, 1:3] = [[c, -s], [s, c]]
                elif kind == "prismatic":
                    motion[0, 3] = full_qpos[index]
            matrix = matrix @ parent @ motion @ child_inv
        return matrix @ self.ee_frame

    def plan_grippers(self, now_val: float, target_val: float):
        return {"result": np.linspace(now_val, target_val, 5)}


def test_folded_fk_and_analytical_jacobian_match_reference():
    base = _MockCpuIKPlanner()
    w = ContinuousCartesianIKWrapper(base)
    assert w._folded_A is not None
    T_root = base.entity.get_root_pose().to_transformation_matrix()

    rng = np.random.default_rng(42)
    for _ in range(10):
        q_full = np.zeros(8, dtype=np.float64)
        x = rng.uniform(-1.2, 1.2, size=6)
        q_full[w.indices] = x
        T_ref = base.fk(q_full)
        T_fast = w._fk_fast(T_root, x)
        T_jac, J = w._fk_and_jac(T_root, x)
        assert np.max(np.abs(T_fast - T_ref)) < 1e-12
        assert np.max(np.abs(T_jac - T_ref)) < 1e-12

        eps = 1e-7
        J_fd = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            xp = x.copy()
            xm = x.copy()
            xp[j] += eps
            xm[j] -= eps
            Tp = w._fk_fast(T_root, xp)
            Tm = w._fk_fast(T_root, xm)
            J_fd[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
            dR = Tp[:3, :3] @ Tm[:3, :3].T
            # Small-angle spatial angular velocity vector
            J_fd[3:6, j] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (4.0 * eps)
        assert np.max(np.abs(J - J_fd)) < 1e-6


def test_continuous_ik_reachable_cache_and_fast_unreachable():
    base = _MockCpuIKPlanner()
    w = ContinuousCartesianIKWrapper(base)
    q0 = np.zeros(8, dtype=np.float64)
    q0[w.indices] = np.array([0.2, -0.4, 0.5, 0.1, -0.3, 0.25])
    q_tgt = q0.copy()
    q_tgt[w.indices] = q0[w.indices] + np.array([0.12, 0.08, -0.1, 0.05, 0.07, -0.06])
    T_tgt = base.fk(q_tgt)

    base.entity.root_pose_calls = 0
    r_full = w.plan_path(q0, T_tgt, arms_tag="left")
    assert r_full["status"] == "Success"
    assert base.entity.root_pose_calls == 1
    assert r_full["ik"]["position_error_m"] <= w.pos_tol_m
    assert r_full["ik"]["rotation_error_rad"] <= w.rot_tol_rad

    # Repeated plan_path hits LRU cache (reads root pose once for cache key, no re-solve).
    n_audit_before = len(w.audit)
    r_cached = w.plan_path(q0, T_tgt, arms_tag="left")
    assert r_cached is r_full
    assert len(w.audit) == n_audit_before

    # solve_only reuses full-traj cache entry.
    r_so = w.plan_path(q0, T_tgt, arms_tag="left", solve_only=True)
    assert r_so is r_full

    # check_pose_ik succeeds and reads root pose once.
    base.entity.root_pose_calls = 0
    r_chk = w.check_pose_ik(q0, T_tgt)
    assert r_chk["status"] == "Success"
    assert base.entity.root_pose_calls == 1
    assert r_chk["q_end"] is not None

    # Hopelessly unreachable pose fails quickly (< 100 ms).
    T_far = _se3((2.5, 2.5, 2.5))
    t0 = time.perf_counter()
    r_fail = w.check_pose_ik(q0, T_far)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert r_fail["status"] == "Fail"
    assert dt_ms < 100.0


def test_deepseek_vision_effort_override_and_null_json_retry(monkeypatch):
    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as mod

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_EFFORT", "low")
    seen_payloads = []
    responses = [
        b"null",
        json.dumps({"content": [{"type": "text", "text": '{"holding": true}'}], "stop_reason": "end_turn"}).encode(),
    ]

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=45.0):
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(responses.pop(0))

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen), patch("time.sleep", return_value=None):
        out = mod._call_deepseek_vision_json("sys", "user", [("cam", img)], effort_override="off")

    assert out == {"holding": True}
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["thinking"] == {"type": "disabled"}
    assert "output_config" not in seen_payloads[0]


def test_check_pose_ik_tolerance_override_and_single_shot_fallback():
    import math

    base = _MockCpuIKPlanner()
    w = ContinuousCartesianIKWrapper(base)
    q0 = np.zeros(8, dtype=np.float64)
    q0[w.indices] = np.array([0.0, 0.4, -0.5, 0.2, 0.3, -0.2], dtype=np.float64)
    q_tgt = np.zeros(8, dtype=np.float64)
    q_tgt[w.indices] = np.array([0.45, 0.65, -0.8, 0.4, -0.2, 0.3], dtype=np.float64)
    T_tgt = w.fk(q_tgt)

    # 1. Explicit loose pos_tol_m / rot_tol_rad overrides are honored.
    T_off = T_tgt.copy()
    T_off[:3, 3] += np.array([0.006, 0.0, 0.0])
    # Force a deterministic residual between tight default (0.002m) and loose override (0.015m).
    orig_solve = w._solve_substep

    def _biased_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=None):
        x, pe, re, md, nf = orig_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=T_root)
        return x, max(pe, 0.006), max(re, 0.12), md, nf

    w._solve_substep = _biased_solve
    assert w.check_pose_ik(q0, T_tgt)["status"] == "Fail"
    r_loose = w.check_pose_ik(q0, T_tgt, pos_tol_m=0.015, rot_tol_rad=math.radians(10.0))
    assert r_loose["status"] == "Success", r_loose

    # 2. allow_single_shot_fallback succeeds when straight-line continuation fails at midpoint.
    w._solve_substep = orig_solve
    calls = {"n": 0}

    def _mid_fail_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=None):
        calls["n"] += 1
        if w_reg > 0.0:
            # Simulate midpoint singularity during continuation.
            return q_prev.copy(), 0.20, 0.9, 0.0, 5
        return orig_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=T_root)

    w._solve_substep = _mid_fail_solve
    assert w.check_pose_ik(q0, T_tgt, allow_single_shot_fallback=False)["status"] == "Fail"
    r_ss = w.check_pose_ik(
        q0,
        T_tgt,
        pos_tol_m=0.015,
        rot_tol_rad=math.radians(10.0),
        allow_single_shot_fallback=True,
    )
    assert r_ss["status"] == "Success", r_ss
    assert calls["n"] >= 2


def test_vlm_select_grasp_pose_uses_real_vision_wrapper(monkeypatch):
    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    import eval_libero_route_a as mod

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    seen_payloads = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=45.0):
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(
            json.dumps({"content": [{"type": "text", "text": '{"choice": 3, "reason": "clean handle"}'}], "stop_reason": "end_turn"}).encode()
        )

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        choice = mod._vlm_select_grasp_pose(img, "lift the pot", "pot handle", "left", 4)
    assert choice == 3
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["thinking"] == {"type": "disabled"}


def test_plan_path_single_shot_fallback_flag():
    base = _MockCpuIKPlanner()
    w = ContinuousCartesianIKWrapper(base)
    q0 = np.zeros(8, dtype=np.float64)
    q0[w.indices] = np.array([0.0, 0.4, -0.5, 0.2, 0.3, -0.2], dtype=np.float64)
    q_tgt = np.zeros(8, dtype=np.float64)
    q_tgt[w.indices] = np.array([0.35, 0.60, -0.75, 0.35, -0.15, 0.25], dtype=np.float64)
    T_tgt = w.fk(q_tgt)

    orig_solve = w._solve_substep

    def _mid_fail_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=None):
        if w_reg > 0.005:
            return q_prev.copy(), 0.20, 0.9, 0.0, 5
        return orig_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=T_root)

    w._solve_substep = _mid_fail_solve
    assert w.plan_path(q0, T_tgt, allow_single_shot_fallback=False)["status"] == "Fail"
    res = w.plan_path(q0, T_tgt, allow_single_shot_fallback=True)
    assert res["status"] == "Success", res
    assert res["ik"].get("single_shot_fallback") is True
    assert res["position"].shape[0] >= 2


def test_plan_path_one_shot_preflight_handoff_is_isolated():
    base = _MockCpuIKPlanner()
    w = ContinuousCartesianIKWrapper(base)
    q0 = np.zeros(8, dtype=np.float64)
    q0[w.indices] = np.array([0.0, 0.4, -0.5, 0.2, 0.3, -0.2], dtype=np.float64)
    q_tgt = np.zeros(8, dtype=np.float64)
    q_tgt[w.indices] = np.array([0.35, 0.60, -0.75, 0.35, -0.15, 0.25], dtype=np.float64)
    T_tgt = w.fk(q_tgt)
    orig_solve = w._solve_substep

    def _mid_fail_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=None):
        if w_reg > 0.005:
            return q_prev.copy(), 0.20, 0.9, 0.0, 5
        return orig_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=T_root)

    w._solve_substep = _mid_fail_solve
    pre = w.plan_path(q0, T_tgt, allow_single_shot_fallback=True)
    assert pre["status"] == "Success"
    # Immediate strict call consumes the one-shot preflight trajectory.
    consumed = w.plan_path(q0, T_tgt, allow_single_shot_fallback=False)
    assert consumed["status"] == "Success"
    # A second strict call MUST NOT reuse the loose cached trajectory.
    second = w.plan_path(q0, T_tgt, allow_single_shot_fallback=False)
    assert second["status"] == "Fail"


def test_dual_arm_move_ik_error_missing_midpoint_and_nan():
    from types import SimpleNamespace as NS
    from steward.ego.graspnet_runtime import GraspNetRuntime

    def _run(mode):
        arms = {}
        for s, y in (("left", 0.12), ("right", -0.12)):
            t = np.eye(4)
            t[:3, 3] = [0.5, y, 0.85]
            arms[s] = {"tcp_root": t}
        cmds = []

        def _send(cmd):
            cmds.append(cmd)
            for s in ("left", "right"):
                arms[s] = {"tcp_root": np.asarray(cmd["arms"][s]["tcp"], dtype=np.float64).copy()}
            if mode == "midpoint" and len(cmds) == 1:
                arms.pop("right")
            if mode == "nan":
                arms["right"]["tcp_root"][2, 3] = np.nan

        def _ik(chains, **kw):
            assert kw.get("strict_path") is True
            assert kw.get("allow_single_shot") is False
            assert kw.get("skip_sym_fallback") is True
            if mode == "timeout":
                return None
            return {"results": [[{"reachable": True} for _ in chains[0]]]}

        rt = GraspNetRuntime.__new__(GraspNetRuntime)
        rt._arm_names = ["left", "right"]
        rt.ws_x_range = (0.0, 1.0)
        rt.ws_y_range = (-1.0, 1.0)
        rt.ws_z_range = (0.7, 1.18)
        rt.embodiment = NS(z_ceiling_m=1.18)
        rt.port = NS(_trajectory_mode=True, proprioception=lambda: {"arms": arms}, step=lambda: None, command=_send, ik_check=_ik)
        res = rt.dual_arm_move(dz_m=0.14)
        return res, len(cmds)

    res_t, n_t = _run("timeout")
    assert (not res_t["ok"]) and n_t == 0, (res_t, n_t)
    res_m, n_m = _run("midpoint")
    assert (not res_m["ok"]) and n_m == 1, (res_m, n_m)
    res_n, n_n = _run("nan")
    assert (not res_n["ok"]) and n_n == 1, (res_n, n_n)


def test_strict_check_ik_and_select_ignore_prior_loose_preflight():
    import sys
    from pathlib import Path
    from types import SimpleNamespace as NS

    ports_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports")
    if ports_dir not in sys.path:
        sys.path.insert(0, ports_dir)
    from robotwin_ee_port import RoboTwinEEPort

    w = ContinuousCartesianIKWrapper(_MockCpuIKPlanner())
    q = np.zeros(8, dtype=np.float64)
    q[w.indices] = np.array([0.0, 0.4, -0.5, 0.2, 0.3, -0.2], dtype=np.float64)
    q_tgt = q.copy()
    q_tgt[w.indices] = np.array([0.35, 0.60, -0.75, 0.35, -0.15, 0.25], dtype=np.float64)
    T_tgt = w.fk(q_tgt)
    orig_solve = w._solve_substep

    def _mid_fail(q_full, q_prev, target, w_reg, max_nfev, T_root=None):
        if w_reg > 0.005:
            return q_prev.copy(), 0.20, 0.9, 0.0, 5
        return orig_solve(q_full, q_prev, target, w_reg, max_nfev, T_root=T_root)

    w._solve_substep = _mid_fail
    p = RoboTwinEEPort.__new__(RoboTwinEEPort)
    p.env = NS(robot=NS(left_entity=NS(get_qpos=lambda: q), left_planner=w))
    p._sapien = NS(Pose=lambda x: x)
    p._ee_link_pose_world_from_tcp_base = lambda _arm, t: t

    assert w.plan_path(q, T_tgt, allow_single_shot_fallback=True)["status"] == "Success"
    pre = p.check_ik({"chains": [[T_tgt.tolist()]], "arm": "left", "strict_path": True, "allow_single_shot": False, "skip_sym_fallback": True})
    actual = p._select_best_sym_tcp_base("left", T_tgt, allow_single_shot=False, allow_sym_flip=False)
    assert pre["results"][0][0]["reachable"] is False
    assert actual[1] is False




