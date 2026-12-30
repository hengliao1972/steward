"""Continuous Cartesian path-continuation IK wrapper (fast analytical LM + branch-safe).

Wraps any ``CpuIKPlanner``-compatible object (``.fk(full_qpos)``, ``.indices``, ``.lower``,
``.upper``, ``.revolute``, ``.dt``, ``.plan_grippers(...)``) and interpolates poses along
Cartesian linear + SLERP substeps with ``q_{k-1}`` warm-starting and joint-jump gating
to prevent single-shot least-squares IK from flipping wrist branches.

Performance optimizations (mathematically equivalent to ``CpuIKPlanner.fk``):
  - Folds consecutive fixed joints + ``child_inv @ parent`` into ``len(indices) + 1``
    static 4x4 matrices when ``.chain``, ``.ee_frame``, ``.entity`` are exposed, reading
    ``entity.get_root_pose()`` ONCE per ``plan_path`` / ``check_pose_ik`` call.
  - Uses closed-form Rodrigues log map (``_rotvec_from_mat``) and exact analytical
    6xN geometric Jacobian with SO(3) left-Jacobian-inverse.
  - Solves each substep with box-constrained Levenberg-Marquardt (max 25 iters),
    falling back to SciPy ``least_squares`` with analytical Jacobian only when needed.
  - Aborts hopelessly unreachable substeps early and caches recent ``(q0, target, T_root)``
    solutions so symmetry checks reuse results without re-solving.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def _to_mat4(pose: Any) -> np.ndarray:
    if hasattr(pose, "to_transformation_matrix"):
        return np.asarray(pose.to_transformation_matrix(), dtype=np.float64).reshape(4, 4)
    return np.asarray(pose, dtype=np.float64).reshape(4, 4)


def _geodesic_rad(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(Ra @ Rb.T)) - 1.0)))
    return float(math.acos(c))


def _rotvec_from_mat(R: np.ndarray) -> np.ndarray:
    """Fast closed-form SO(3) log map matching scipy Rotation.as_rotvec()."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(c)
    v0 = float(R[2, 1] - R[1, 2])
    v1 = float(R[0, 2] - R[2, 0])
    v2 = float(R[1, 0] - R[0, 1])
    if theta < 1e-6:
        s = 0.5 + (theta * theta) / 12.0
        return np.array([s * v0, s * v1, s * v2], dtype=np.float64)
    if theta > math.pi - 1e-4:
        diag = np.array([R[0, 0], R[1, 1], R[2, 2]], dtype=np.float64)
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = math.sqrt(max(0.0, 0.5 * (diag[k] + 1.0)))
        denom = 2.0 * max(axis[k], 1e-12)
        for j in range(3):
            if j != k:
                axis[j] = 0.5 * (float(R[k, j] + R[j, k])) / denom
        if v0 * axis[0] + v1 * axis[1] + v2 * axis[2] < 0.0:
            axis = -axis
        nrm = float(np.linalg.norm(axis))
        if nrm > 1e-12:
            axis /= nrm
        return theta * axis
    s = 0.5 * theta / math.sin(theta)
    return np.array([s * v0, s * v1, s * v2], dtype=np.float64)


def _so3_left_jac_inv(rv: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian of SO(3) mapping spatial angular error to d(rotvec)."""
    theta2 = float(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
    K = np.array(
        [
            [0.0, -rv[2], rv[1]],
            [rv[2], 0.0, -rv[0]],
            [-rv[1], rv[0], 0.0],
        ],
        dtype=np.float64,
    )
    if theta2 < 1e-8:
        return np.eye(3, dtype=np.float64) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    theta = math.sqrt(theta2)
    half = 0.5 * theta
    if theta > math.pi - 1e-3:
        return np.eye(3, dtype=np.float64) - 0.5 * K
    coef = (1.0 - half * math.cos(half) / math.sin(half)) / theta2
    return np.eye(3, dtype=np.float64) - 0.5 * K + coef * (K @ K)


class ContinuousCartesianIKWrapper:
    """Drop-in wrapper around a CPU IK planner enforcing Cartesian path continuation."""

    def __init__(
        self,
        base_planner: Any,
        *,
        joint_lower: Optional[Sequence[float]] = None,
        joint_upper: Optional[Sequence[float]] = None,
        max_step_pos_m: float = 0.05,
        max_step_rot_rad: float = 0.35,
        max_substeps: int = 16,
        max_joint_vel_rad_s: float = 0.5,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.03,
        branch_soft_jump_rad: float = 1.35,
        branch_hard_jump_rad: float = 1.85,
    ):
        self._base = base_planner
        self.indices = np.asarray(base_planner.indices, dtype=int)
        self.revolute = np.asarray(base_planner.revolute, dtype=bool)
        self.dt = float(getattr(base_planner, "dt", 1.0 / 250.0))
        self.audit: List[dict] = list(getattr(base_planner, "audit", []))

        lo = np.asarray(base_planner.lower, dtype=np.float64).copy()
        hi = np.asarray(base_planner.upper, dtype=np.float64).copy()
        if joint_lower is not None and len(joint_lower) == lo.shape[0]:
            lo = np.maximum(lo, np.asarray(joint_lower, dtype=np.float64))
        if joint_upper is not None and len(joint_upper) == hi.shape[0]:
            hi = np.minimum(hi, np.asarray(joint_upper, dtype=np.float64))
        if not np.all(hi > lo):
            raise ValueError("Invalid clamped joint limits: upper must be > lower")
        self.lower = lo
        self.upper = hi
        if hasattr(base_planner, "lower") and np.asarray(base_planner.lower).shape == lo.shape:
            base_planner.lower = lo.copy()
        if hasattr(base_planner, "upper") and np.asarray(base_planner.upper).shape == hi.shape:
            base_planner.upper = hi.copy()

        self.max_step_pos_m = float(max_step_pos_m)
        self.max_step_rot_rad = float(max_step_rot_rad)
        self.max_substeps = max(1, int(max_substeps))
        self.max_joint_vel_rad_s = max(0.05, float(max_joint_vel_rad_s))
        self.pos_tol_m = float(pos_tol_m)
        self.rot_tol_rad = float(rot_tol_rad)
        self.branch_soft_jump_rad = float(branch_soft_jump_rad)
        self.branch_hard_jump_rad = float(branch_hard_jump_rad)

        self._folded_A: Optional[List[np.ndarray]] = None
        self._folded_kinds: Optional[List[tuple[int, bool]]] = None  # (loc_idx, is_rev)
        self._compile_fast_chain()
        self._cache: OrderedDict[tuple[bytes, bytes, bytes, bool], dict] = OrderedDict()
        # One-shot handoff for an immediately preceding preflight plan_path(..., allow_single_shot_fallback=True).
        self._pending_preflight: Optional[Tuple[Tuple[bytes, bytes, bytes], dict]] = None

    def _compile_fast_chain(self) -> None:
        """Fold ``CpuIKPlanner.chain`` into static 4x4 segments between active joints."""
        chain = getattr(self._base, "chain", None)
        ee_frame = getattr(self._base, "ee_frame", None)
        if chain is None or ee_frame is None or not hasattr(self._base, "entity"):
            return
        idx_map = {int(full_i): loc_i for loc_i, full_i in enumerate(self.indices.tolist())}
        A_list: List[np.ndarray] = []
        kinds: List[tuple[int, bool]] = []
        acc = np.eye(4, dtype=np.float64)
        for kind, full_idx, parent, child_inv in chain:
            p_mat = np.asarray(parent, dtype=np.float64)
            ci_mat = np.asarray(child_inv, dtype=np.float64)
            if full_idx is None:
                acc = acc @ p_mat @ ci_mat
                continue
            if int(full_idx) not in idx_map:
                return
            is_rev = str(kind).startswith("revolute")
            is_prism = str(kind) == "prismatic"
            if not (is_rev or is_prism):
                return
            A_list.append(acc @ p_mat)
            kinds.append((idx_map[int(full_idx)], is_rev))
            acc = ci_mat.copy()
        A_list.append(acc @ np.asarray(ee_frame, dtype=np.float64))
        self._folded_A = A_list
        self._folded_kinds = kinds

    def _fk_and_jac(self, T_root: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact folded-chain FK and analytical 6xN geometric Jacobian in root frame."""
        assert self._folded_A is not None and self._folded_kinds is not None
        n_act = len(x)
        T = T_root.copy()
        j_meta = self._folded_kinds
        A_list = self._folded_A
        axes = np.empty((len(j_meta), 3), dtype=np.float64)
        origins = np.empty((len(j_meta), 3), dtype=np.float64)
        for step_i, (loc_i, is_rev) in enumerate(j_meta):
            T = T @ A_list[step_i]
            axes[step_i] = T[:3, 0]
            origins[step_i] = T[:3, 3]
            q_val = float(x[loc_i])
            if is_rev:
                c = math.cos(q_val)
                s = math.sin(q_val)
                col1 = T[:, 1].copy()
                col2 = T[:, 2].copy()
                T[:, 1] = c * col1 + s * col2
                T[:, 2] = -s * col1 + c * col2
            else:
                T[:3, 3] += q_val * T[:3, 0]
        T = T @ A_list[-1]
        p_ee = T[:3, 3]
        J = np.zeros((6, n_act), dtype=np.float64)
        for step_i, (loc_i, is_rev) in enumerate(j_meta):
            ax = axes[step_i]
            if is_rev:
                d = p_ee - origins[step_i]
                J[0, loc_i] = ax[1] * d[2] - ax[2] * d[1]
                J[1, loc_i] = ax[2] * d[0] - ax[0] * d[2]
                J[2, loc_i] = ax[0] * d[1] - ax[1] * d[0]
                J[3:6, loc_i] = ax
            else:
                J[0:3, loc_i] = ax
        return T, J

    def _fk_fast(self, T_root: np.ndarray, x: np.ndarray) -> np.ndarray:
        assert self._folded_A is not None and self._folded_kinds is not None
        T = T_root.copy()
        A_list = self._folded_A
        for step_i, (loc_i, is_rev) in enumerate(self._folded_kinds):
            T = T @ A_list[step_i]
            q_val = float(x[loc_i])
            if is_rev:
                c = math.cos(q_val)
                s = math.sin(q_val)
                col1 = T[:, 1].copy()
                col2 = T[:, 2].copy()
                T[:, 1] = c * col1 + s * col2
                T[:, 2] = -s * col1 + c * col2
            else:
                T[:3, 3] += q_val * T[:3, 0]
        return T @ A_list[-1]

    def _read_root_pose(self) -> Optional[np.ndarray]:
        if self._folded_A is None:
            return None
        try:
            return np.asarray(
                self._base.entity.get_root_pose().to_transformation_matrix(), dtype=np.float64
            )
        except Exception:  # noqa: BLE001
            return None

    def _store_cache(self, key: tuple[bytes, bytes, bytes, bool], val: dict) -> None:
        self._cache[key] = val
        self._cache.move_to_end(key)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)

    def fk(self, full_qpos: np.ndarray) -> np.ndarray:
        return np.asarray(self._base.fk(full_qpos), dtype=np.float64)

    def plan_grippers(self, now_val: float, target_val: float):
        return self._base.plan_grippers(now_val, target_val)

    def _wrap_near(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        out = x.copy()
        for i in np.flatnonzero(self.revolute):
            cands = out[i] + 2.0 * math.pi * np.arange(-2, 3)
            cands = cands[(cands >= self.lower[i]) & (cands <= self.upper[i])]
            if cands.size > 0:
                out[i] = float(cands[int(np.argmin(np.abs(cands - ref[i])))])
        return out

    def _solve_substep_lm(
        self,
        T_root: np.ndarray,
        q_prev: np.ndarray,
        target: np.ndarray,
        w_reg: float,
        max_iter: int = 25,
    ) -> tuple[np.ndarray, float, float, float, int]:
        """Fast box-constrained Levenberg-Marquardt using analytical 6xN Jacobian."""
        tgt_p = target[:3, 3]
        tgt_R = target[:3, :3]
        tgt_RT = tgt_R.T
        n = len(q_prev)
        eye_n = np.eye(n, dtype=np.float64)
        w2 = float(w_reg * w_reg)

        x = np.clip(q_prev, self.lower + 1e-8, self.upper - 1e-8)
        lam = 1e-3
        evals = 0

        T_cur, J_geom = self._fk_and_jac(T_root, x)
        evals += 1
        pe = T_cur[:3, 3] - tgt_p
        rv = _rotvec_from_mat(tgt_RT @ T_cur[:3, :3])
        r = np.empty(6, dtype=np.float64)
        r[:3] = pe
        r[3:] = 0.25 * rv
        cost = 0.5 * (float(np.dot(r, r)) + w2 * float(np.dot(x - q_prev, x - q_prev)))

        for _ in range(max_iter):
            pos_err = float(math.sqrt(pe[0] * pe[0] + pe[1] * pe[1] + pe[2] * pe[2]))
            rot_err = float(math.sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]))
            if pos_err < 0.4 * self.pos_tol_m and rot_err < 0.4 * self.rot_tol_rad:
                break
            J = np.empty_like(J_geom)
            J[:3, :] = J_geom[:3, :]
            J[3:, :] = 0.25 * (_so3_left_jac_inv(rv) @ (tgt_RT @ J_geom[3:, :]))
            JTJ = J.T @ J
            g = J.T @ r + w2 * (x - q_prev)
            accepted = False
            for _ls in range(6):
                H = JTJ + (w2 + lam) * eye_n
                try:
                    dx = -np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    lam = min(lam * 10.0, 1e6)
                    continue
                x_try = np.clip(x + dx, self.lower, self.upper)
                step_norm = float(np.max(np.abs(x_try - x)))
                if step_norm < 1e-7:
                    accepted = False
                    break
                T_try, J_try = self._fk_and_jac(T_root, x_try)
                evals += 1
                pe_t = T_try[:3, 3] - tgt_p
                rv_t = _rotvec_from_mat(tgt_RT @ T_try[:3, :3])
                r_t = np.empty(6, dtype=np.float64)
                r_t[:3] = pe_t
                r_t[3:] = 0.25 * rv_t
                diff_prev = x_try - q_prev
                cost_t = 0.5 * (float(np.dot(r_t, r_t)) + w2 * float(np.dot(diff_prev, diff_prev)))
                if cost_t < cost:
                    x, T_cur, J_geom, pe, rv, r, cost = x_try, T_try, J_try, pe_t, rv_t, r_t, cost_t
                    lam = max(lam * 0.3, 1e-8)
                    accepted = True
                    break
                lam = min(lam * 5.0, 1e5)
            if not accepted:
                break

        x_sol = self._wrap_near(x, q_prev)
        pos_err = float(np.linalg.norm(T_cur[:3, 3] - tgt_p))
        rot_err = _geodesic_rad(tgt_R, T_cur[:3, :3])
        max_delta = float(np.max(np.abs(x_sol - q_prev)))
        return x_sol, pos_err, rot_err, max_delta, evals

    def _solve_substep(
        self,
        q_full_template: np.ndarray,
        q_prev: np.ndarray,
        target: np.ndarray,
        w_reg: float,
        max_nfev: int,
        T_root: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float, float, float, int]:
        tgt_p = target[:3, 3]
        tgt_R = target[:3, :3]
        tgt_RT = tgt_R.T

        if T_root is not None and self._folded_A is not None:
            x_sol, pos_err, rot_err, max_d, evals = self._solve_substep_lm(
                T_root, q_prev, target, w_reg, max_iter=25
            )
            if pos_err <= self.pos_tol_m and rot_err <= self.rot_tol_rad:
                return x_sol, pos_err, rot_err, max_d, evals
            if pos_err > 0.12:
                return x_sol, pos_err, rot_err, max_d, evals

            def res_fast(x: np.ndarray) -> np.ndarray:
                act = self._fk_fast(T_root, x)
                pe = act[:3, 3] - tgt_p
                rv = 0.25 * _rotvec_from_mat(tgt_RT @ act[:3, :3])
                if w_reg > 0.0:
                    return np.concatenate([pe, rv, w_reg * (x - q_prev)])
                return np.concatenate([pe, rv])

            def jac_fast(x: np.ndarray) -> np.ndarray:
                act, J_g = self._fk_and_jac(T_root, x)
                rv = _rotvec_from_mat(tgt_RT @ act[:3, :3])
                J_top = np.empty_like(J_g)
                J_top[:3, :] = J_g[:3, :]
                J_top[3:, :] = 0.25 * (_so3_left_jac_inv(rv) @ (tgt_RT @ J_g[3:, :]))
                if w_reg > 0.0:
                    return np.vstack([J_top, w_reg * np.eye(len(x), dtype=np.float64)])
                return J_top

            x0 = np.clip(x_sol, self.lower + 1e-8, self.upper - 1e-8)
            res = least_squares(
                res_fast,
                x0,
                jac=jac_fast,
                bounds=(self.lower, self.upper),
                max_nfev=min(int(max_nfev), 60),
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            x_fb = self._wrap_near(res.x.copy(), q_prev)
            act_fb = self._fk_fast(T_root, x_fb)
            pe_fb = float(np.linalg.norm(act_fb[:3, 3] - tgt_p))
            re_fb = _geodesic_rad(tgt_R, act_fb[:3, :3])
            md_fb = float(np.max(np.abs(x_fb - q_prev)))
            if (pe_fb + 0.25 * re_fb) < (pos_err + 0.25 * rot_err):
                return x_fb, pe_fb, re_fb, md_fb, evals + int(res.nfev)
            return x_sol, pos_err, rot_err, max_d, evals + int(res.nfev)

        def residual(x: np.ndarray) -> np.ndarray:
            q = q_full_template.copy()
            q[self.indices] = x
            actual = self.fk(q)
            pos_err = actual[:3, 3] - tgt_p
            rot_err = 0.25 * _rotvec_from_mat(tgt_RT @ actual[:3, :3])
            if w_reg > 0.0:
                return np.concatenate([pos_err, rot_err, w_reg * (x - q_prev)])
            return np.concatenate([pos_err, rot_err])

        x0 = np.clip(q_prev, self.lower + 1e-8, self.upper - 1e-8)
        res = least_squares(
            residual,
            x0,
            bounds=(self.lower, self.upper),
            max_nfev=min(int(max_nfev), 80),
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        x_sol = self._wrap_near(res.x.copy(), q_prev)
        q_check = q_full_template.copy()
        q_check[self.indices] = x_sol
        act = self.fk(q_check)
        pos_err = float(np.linalg.norm(act[:3, 3] - tgt_p))
        rot_err = _geodesic_rad(tgt_R, act[:3, :3])
        max_delta = float(np.max(np.abs(x_sol - q_prev)))
        return x_sol, pos_err, rot_err, max_delta, int(res.nfev)

    def _build_trajectory(self, waypoints: List[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        pos_chunks: List[np.ndarray] = []
        vel_chunks: List[np.ndarray] = []
        total_dur = 0.0
        for q_a, q_b in zip(waypoints[:-1], waypoints[1:]):
            delta = q_b - q_a
            max_d = float(np.max(np.abs(delta)))
            if max_d < 1e-7:
                continue
            seg_dur = max(0.04, 1.875 * max_d / self.max_joint_vel_rad_s)
            count = max(2, int(math.ceil(seg_dur / self.dt)))
            seg_dur = count * self.dt
            u = np.arange(1, count + 1, dtype=np.float64) / float(count)
            blend = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            speed = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / seg_dur
            pos_chunks.append(q_a[None, :] + blend[:, None] * delta[None, :])
            vel_chunks.append(speed[:, None] * delta[None, :])
            total_dur += seg_dur

        if not pos_chunks:
            q_hold = waypoints[-1][None, :].copy()
            return q_hold, np.zeros_like(q_hold), self.dt
        return np.vstack(pos_chunks), np.vstack(vel_chunks), float(total_dur)

    def _try_single_shot_plan(
        self,
        q0: np.ndarray,
        target: np.ndarray,
        T_root: Optional[np.ndarray],
        arms_tag: Optional[str],
        solve_only: bool,
        total_nfev: int,
    ) -> Optional[dict]:
        """Bounded free-space single-shot LM fallback when Cartesian midpoint continuation stalls."""
        q_cur_act = q0[self.indices]
        q_mid = 0.5 * (self.lower + self.upper)
        best: Optional[Tuple[np.ndarray, float, float, float, int]] = None
        nf_acc = int(total_nfev)
        for seed in (q_cur_act, q_mid):
            x_ss, pe_ss, re_ss, _md, nf_ss = self._solve_substep(
                q0, seed, target, 0.002, 200, T_root=T_root
            )
            nf_acc += nf_ss
            if pe_ss > self.pos_tol_m or re_ss > self.rot_tol_rad:
                x_p, pe_p, re_p, _md_p, nf_p = self._solve_substep(
                    q0, x_ss, target, 0.0, 220, T_root=T_root
                )
                nf_acc += nf_p
                if (pe_p + 0.25 * re_p) < (pe_ss + 0.25 * re_ss):
                    x_ss, pe_ss, re_ss = x_p, pe_p, re_p
            max_jd = float(np.max(np.abs(x_ss - q_cur_act)))
            if pe_ss <= self.pos_tol_m and re_ss <= self.rot_tol_rad and max_jd <= 2.2:
                if best is None or max_jd < best[3]:
                    best = (x_ss.copy(), float(pe_ss), float(re_ss), max_jd, nf_acc)
        if best is None:
            return None
        x_sol, pe_f, re_f, max_jd, nf_tot = best
        audit = {
            "arm": arms_tag,
            "substeps": 1,
            "single_shot_fallback": True,
            "position_error_m": pe_f,
            "rotation_error_rad": re_f,
            "max_joint_delta_rad": max_jd,
            "total_nfev": nf_tot,
            "success": True,
        }
        self.audit.append(audit)
        if solve_only:
            return {
                "status": "Success",
                "position": x_sol[None, :].copy(),
                "velocity": np.zeros((1, len(x_sol)), dtype=np.float64),
                "duration": 0.0,
                "collision_checked": False,
                "ik": audit,
            }
        pos_traj, vel_traj, duration = self._build_trajectory([q_cur_act.copy(), x_sol.copy()])
        return {
            "status": "Success",
            "position": pos_traj,
            "velocity": vel_traj,
            "duration": duration,
            "collision_checked": False,
            "ik": audit,
        }

    def clear_pending_preflight(self) -> None:
        self._pending_preflight = None

    def plan_path(
        self,
        curr_joint_pos: np.ndarray,
        target_gripper_pose: Any,
        constraint_pose: Any = None,
        arms_tag: Optional[str] = None,
        solve_only: bool = False,
        allow_single_shot_fallback: bool = False,
        consume_pending_preflight: bool = True,
        record_pending_preflight: bool = True,
    ) -> dict:
        if constraint_pose is not None:
            raise NotImplementedError("continuous_ik does not implement constrained/collision-aware paths")

        q0 = np.asarray(curr_joint_pos, dtype=np.float64).copy()
        target = _to_mat4(target_gripper_pose)
        if not np.isfinite(q0).all() or not np.isfinite(target).all():
            return {"status": "Fail", "reason": "nonfinite input"}

        T_root = self._read_root_pose()
        cache_key = (
            q0.tobytes(),
            target.tobytes(),
            T_root.tobytes() if T_root is not None else b"",
            bool(solve_only),
            bool(allow_single_shot_fallback),
        )
        base_key = (cache_key[0], cache_key[1], cache_key[2])
        if solve_only and consume_pending_preflight:
            self._pending_preflight = None
        if consume_pending_preflight and (not allow_single_shot_fallback) and (not solve_only):
            pending = self._pending_preflight
            self._pending_preflight = None
            if pending is not None and pending[0] == base_key:
                return pending[1]
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            cached_res = self._cache[cache_key]
            if record_pending_preflight and allow_single_shot_fallback and not solve_only:
                self._pending_preflight = (base_key, cached_res) if str(cached_res.get("status", "")) == "Success" else None
            return cached_res
        if solve_only:
            full_key = (cache_key[0], cache_key[1], cache_key[2], False, bool(allow_single_shot_fallback))
            if full_key in self._cache:
                self._cache.move_to_end(full_key)
                return self._cache[full_key]

        T0 = self._fk_fast(T_root, q0[self.indices]) if T_root is not None else self.fk(q0)
        d_pos = float(np.linalg.norm(target[:3, 3] - T0[:3, 3]))
        d_rot = _geodesic_rad(T0[:3, :3], target[:3, :3])
        n_sub = max(
            1,
            min(
                self.max_substeps,
                int(max(math.ceil(d_pos / self.max_step_pos_m), math.ceil(d_rot / self.max_step_rot_rad))),
            ),
        )

        slerp = None
        if d_rot >= 1e-6:
            slerp = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], target[:3, :3]]))

        q_prev = q0[self.indices].copy()
        waypoints: List[np.ndarray] = [q_prev.copy()]
        total_nfev = 0
        final_pos_err = float("inf")
        final_rot_err = float("inf")
        max_step_jump = 0.0
        polish_used = False

        for k in range(1, n_sub + 1):
            u = float(k) / float(n_sub)
            is_last = k == n_sub
            T_sub = np.eye(4, dtype=np.float64)
            T_sub[:3, 3] = (1.0 - u) * T0[:3, 3] + u * target[:3, 3]
            if slerp is not None:
                T_sub[:3, :3] = slerp([u]).as_matrix()[0]
            else:
                T_sub[:3, :3] = target[:3, :3]

            w_reg = 0.002 if is_last else 0.015
            max_nfev = 220 if is_last else 120
            x_sol, pos_err, rot_err, max_d, nfev = self._solve_substep(
                q0, q_prev, T_sub, w_reg, max_nfev, T_root=T_root
            )
            total_nfev += nfev

            if max_d > self.branch_soft_jump_rad:
                x_r, pe_r, re_r, md_r, nf_r = self._solve_substep(
                    q0, q_prev, T_sub, 0.08, max_nfev, T_root=T_root
                )
                total_nfev += nf_r
                if md_r < max_d:
                    x_sol, pos_err, rot_err, max_d = x_r, pe_r, re_r, md_r

            if not is_last:
                if max_d > self.branch_hard_jump_rad:
                    audit = {
                        "arm": arms_tag,
                        "substeps": n_sub,
                        "failed_substep": k,
                        "position_error_m": pos_err,
                        "rotation_error_rad": rot_err,
                        "max_substep_jump_rad": max_d,
                        "total_nfev": total_nfev,
                        "success": False,
                    }
                    if allow_single_shot_fallback:
                        fb = self._try_single_shot_plan(q0, target, T_root, arms_tag, solve_only, total_nfev)
                        if fb is not None:
                            self._store_cache(cache_key, fb)
                            if record_pending_preflight and not solve_only:
                                self._pending_preflight = (base_key, fb)
                            return fb
                    if record_pending_preflight and allow_single_shot_fallback and not solve_only:
                        self._pending_preflight = None
                    self.audit.append(audit)
                    out_fail = {"status": "Fail", "reason": "branch_jump_exceeded", "ik": audit}
                    self._store_cache(cache_key, out_fail)
                    return out_fail
                if pos_err > 0.04 or rot_err > 0.5:
                    audit = {
                        "arm": arms_tag,
                        "substeps": n_sub,
                        "failed_substep": k,
                        "position_error_m": pos_err,
                        "rotation_error_rad": rot_err,
                        "max_substep_jump_rad": max_d,
                        "total_nfev": total_nfev,
                        "success": False,
                    }
                    if allow_single_shot_fallback:
                        fb = self._try_single_shot_plan(q0, target, T_root, arms_tag, solve_only, total_nfev)
                        if fb is not None:
                            self._store_cache(cache_key, fb)
                            if record_pending_preflight and not solve_only:
                                self._pending_preflight = (base_key, fb)
                            return fb
                    if record_pending_preflight and allow_single_shot_fallback and not solve_only:
                        self._pending_preflight = None
                    self.audit.append(audit)
                    out_fail = {"status": "Fail", "reason": "substep_unreachable", "ik": audit}
                    self._store_cache(cache_key, out_fail)
                    return out_fail

            if is_last and (pos_err > self.pos_tol_m or rot_err > self.rot_tol_rad) and pos_err <= 0.12:
                polish_used = True
                x_p, pe_p, re_p, md_p, nf_p = self._solve_substep(
                    q0, q_prev, target, 0.0, 220, T_root=T_root
                )
                total_nfev += nf_p
                if (pe_p + 0.25 * re_p) < (pos_err + 0.25 * rot_err) and md_p <= self.branch_hard_jump_rad:
                    x_sol, pos_err, rot_err, max_d = x_p, pe_p, re_p, md_p

            if is_last:
                final_pos_err = pos_err
                final_rot_err = rot_err
                if max_d > self.branch_hard_jump_rad:
                    audit = {
                        "arm": arms_tag,
                        "substeps": n_sub,
                        "failed_substep": k,
                        "position_error_m": pos_err,
                        "rotation_error_rad": rot_err,
                        "max_substep_jump_rad": max_d,
                        "total_nfev": total_nfev,
                        "polish_used": polish_used,
                        "success": False,
                    }
                    if allow_single_shot_fallback:
                        fb = self._try_single_shot_plan(q0, target, T_root, arms_tag, solve_only, total_nfev)
                        if fb is not None:
                            self._store_cache(cache_key, fb)
                            if record_pending_preflight and not solve_only:
                                self._pending_preflight = (base_key, fb)
                            return fb
                    if record_pending_preflight and allow_single_shot_fallback and not solve_only:
                        self._pending_preflight = None
                    self.audit.append(audit)
                    out_fail = {"status": "Fail", "reason": "branch_jump_exceeded", "ik": audit}
                    self._store_cache(cache_key, out_fail)
                    return out_fail

            max_step_jump = max(max_step_jump, max_d)
            q_prev = x_sol
            waypoints.append(x_sol.copy())

        ok = bool(final_pos_err <= self.pos_tol_m and final_rot_err <= self.rot_tol_rad)
        audit = {
            "arm": arms_tag,
            "substeps": n_sub,
            "position_error_m": final_pos_err,
            "rotation_error_rad": final_rot_err,
            "max_substep_jump_rad": max_step_jump,
            "max_joint_delta_rad": float(np.max(np.abs(waypoints[-1] - waypoints[0]))),
            "total_nfev": total_nfev,
            "polish_used": polish_used,
            "success": ok,
        }
        if not ok:
            if allow_single_shot_fallback:
                fb = self._try_single_shot_plan(q0, target, T_root, arms_tag, solve_only, total_nfev)
                if fb is not None:
                    self._store_cache(cache_key, fb)
                    if record_pending_preflight and not solve_only:
                        self._pending_preflight = (base_key, fb)
                    return fb
            if record_pending_preflight and allow_single_shot_fallback and not solve_only:
                self._pending_preflight = None
            self.audit.append(audit)
            out_fail = {"status": "Fail", "reason": "IK residual above tolerance", "ik": audit}
            self._store_cache(cache_key, out_fail)
            return out_fail
        self.audit.append(audit)

        if solve_only:
            out_ok = {
                "status": "Success",
                "position": waypoints[-1][None, :].copy(),
                "velocity": np.zeros((1, len(waypoints[-1])), dtype=np.float64),
                "duration": 0.0,
                "collision_checked": False,
                "ik": audit,
            }
            self._store_cache(cache_key, out_ok)
            return out_ok

        pos_traj, vel_traj, duration = self._build_trajectory(waypoints)
        out_ok = {
            "status": "Success",
            "position": pos_traj,
            "velocity": vel_traj,
            "duration": duration,
            "collision_checked": False,
            "ik": audit,
        }
        self._store_cache(cache_key, out_ok)
        if record_pending_preflight and allow_single_shot_fallback:
            self._pending_preflight = (base_key, out_ok)
        return out_ok

    def check_pose_ik(
        self,
        curr_joint_pos: np.ndarray,
        target_gripper_pose: Any,
        *,
        max_substeps: int = 6,
        max_nfev_step: int = 70,
        max_nfev_last: int = 130,
        max_nfev_polish: int = 200,
        pos_tol_m: Optional[float] = None,
        rot_tol_rad: Optional[float] = None,
        allow_single_shot_fallback: bool = False,
    ) -> dict:
        """Fast feasibility IK using Cartesian path continuation without trajectory building."""
        self._pending_preflight = None
        eff_pos_tol = self.pos_tol_m if pos_tol_m is None else float(pos_tol_m)
        eff_rot_tol = self.rot_tol_rad if rot_tol_rad is None else float(rot_tol_rad)
        q0 = np.asarray(curr_joint_pos, dtype=np.float64).copy()
        target = _to_mat4(target_gripper_pose)
        if not np.isfinite(q0).all() or not np.isfinite(target).all():
            return {"status": "Fail", "reason": "nonfinite input", "pos_err_m": float("inf"), "rot_err_rad": float("inf")}

        T_root = self._read_root_pose()

        def _try_single_shot() -> Optional[dict]:
            q_cur_ind = q0[self.indices].copy()
            q_mid = np.clip(0.5 * (self.lower + self.upper), self.lower + 0.05, self.upper - 0.05)
            for q_seed_try in (q_cur_ind, q_mid):
                x_s, pe_s, re_s, _md_s, _ = self._solve_substep(
                    q0, q_seed_try, target, 0.0, max_nfev_polish, T_root=T_root
                )
                if pe_s <= eff_pos_tol and re_s <= eff_rot_tol:
                    return {
                        "status": "Success",
                        "reason": "",
                        "q_end": x_s.copy(),
                        "pos_err_m": pe_s,
                        "rot_err_rad": re_s,
                    }
            return None

        T0 = self._fk_fast(T_root, q0[self.indices]) if T_root is not None else self.fk(q0)
        d_pos = float(np.linalg.norm(target[:3, 3] - T0[:3, 3]))
        d_rot = _geodesic_rad(T0[:3, :3], target[:3, :3])
        n_sub = max(
            1,
            min(
                max(1, int(max_substeps)),
                int(max(math.ceil(d_pos / self.max_step_pos_m), math.ceil(d_rot / self.max_step_rot_rad))),
            ),
        )
        slerp = None
        if d_rot >= 1e-6:
            slerp = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], target[:3, :3]]))

        q_prev = q0[self.indices].copy()
        final_pos_err = float("inf")
        final_rot_err = float("inf")
        fail_reason = ""
        for k in range(1, n_sub + 1):
            u = float(k) / float(n_sub)
            is_last = k == n_sub
            T_sub = np.eye(4, dtype=np.float64)
            T_sub[:3, 3] = (1.0 - u) * T0[:3, 3] + u * target[:3, 3]
            T_sub[:3, :3] = slerp([u]).as_matrix()[0] if slerp is not None else target[:3, :3]

            w_reg = 0.002 if is_last else 0.015
            max_nfev = max_nfev_last if is_last else max_nfev_step
            x_sol, pos_err, rot_err, max_d, _nfev = self._solve_substep(
                q0, q_prev, T_sub, w_reg, max_nfev, T_root=T_root
            )
            if max_d > self.branch_soft_jump_rad:
                x_r, pe_r, re_r, md_r, _ = self._solve_substep(
                    q0, q_prev, T_sub, 0.08, max_nfev, T_root=T_root
                )
                if md_r < max_d:
                    x_sol, pos_err, rot_err, max_d = x_r, pe_r, re_r, md_r
            if not is_last:
                if max_d > self.branch_hard_jump_rad:
                    fail_reason = "branch_jump_exceeded"
                    final_pos_err, final_rot_err = pos_err, rot_err
                    break
                if pos_err > 0.04 or rot_err > 0.5:
                    fail_reason = "substep_unreachable"
                    final_pos_err, final_rot_err = pos_err, rot_err
                    break
            if is_last and (pos_err > eff_pos_tol or rot_err > eff_rot_tol) and pos_err <= 0.12:
                x_p, pe_p, re_p, md_p, _ = self._solve_substep(
                    q0, q_prev, target, 0.0, max_nfev_polish, T_root=T_root
                )
                if (pe_p + 0.25 * re_p) < (pos_err + 0.25 * rot_err) and md_p <= self.branch_hard_jump_rad:
                    x_sol, pos_err, rot_err, max_d = x_p, pe_p, re_p, md_p
            if is_last:
                final_pos_err = pos_err
                final_rot_err = rot_err
                if max_d > self.branch_hard_jump_rad:
                    fail_reason = "branch_jump_exceeded"
                    break
            q_prev = x_sol

        if not fail_reason and final_pos_err <= eff_pos_tol and final_rot_err <= eff_rot_tol:
            return {
                "status": "Success",
                "reason": "",
                "q_end": q_prev.copy(),
                "pos_err_m": final_pos_err,
                "rot_err_rad": final_rot_err,
            }
        if allow_single_shot_fallback:
            fb = _try_single_shot()
            if fb is not None:
                return fb
        return {
            "status": "Fail",
            "reason": fail_reason or "IK residual above tolerance",
            "q_end": q_prev.copy(),
            "pos_err_m": final_pos_err,
            "rot_err_rad": final_rot_err,
        }

    def plan_batch(
        self,
        curr_joint_pos: np.ndarray,
        target_gripper_pose_list: Sequence[Any],
        constraint_pose: Any = None,
        arms_tag: Optional[str] = None,
    ) -> dict:
        results = [
            self.plan_path(curr_joint_pos, p, constraint_pose, arms_tag)
            for p in target_gripper_pose_list
        ]
        return {
            "status": np.array([r["status"] for r in results]),
            "position": [r.get("position") for r in results],
            "velocity": [r.get("velocity") for r in results],
        }
