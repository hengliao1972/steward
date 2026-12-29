"""Continuous Cartesian path-continuation IK wrapper (branch-safe, non-stalling).

Wraps any ``CpuIKPlanner``-compatible object (``.fk(full_qpos)``, ``.indices``, ``.lower``,
``.upper``, ``.revolute``, ``.dt``, ``.plan_grippers(...)``) and interpolates poses along
Cartesian linear + SLERP substeps with ``q_{k-1}`` warm-starting and joint-jump gating
to prevent single-shot least-squares IK from flipping wrist branches.
"""
from __future__ import annotations

import math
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

    def _solve_substep(
        self,
        q_full_template: np.ndarray,
        q_prev: np.ndarray,
        target: np.ndarray,
        w_reg: float,
        max_nfev: int,
    ) -> tuple[np.ndarray, float, float, float, int]:
        tgt_p = target[:3, 3]
        tgt_R = target[:3, :3]

        def residual(x: np.ndarray) -> np.ndarray:
            q = q_full_template.copy()
            q[self.indices] = x
            actual = self.fk(q)
            pos_err = actual[:3, 3] - tgt_p
            rot_err = 0.25 * Rotation.from_matrix(tgt_R.T @ actual[:3, :3]).as_rotvec()
            if w_reg > 0.0:
                return np.concatenate([pos_err, rot_err, w_reg * (x - q_prev)])
            return np.concatenate([pos_err, rot_err])

        x0 = np.clip(q_prev, self.lower + 1e-8, self.upper - 1e-8)
        res = least_squares(
            residual,
            x0,
            bounds=(self.lower, self.upper),
            max_nfev=int(max_nfev),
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

    def plan_path(
        self,
        curr_joint_pos: np.ndarray,
        target_gripper_pose: Any,
        constraint_pose: Any = None,
        arms_tag: Optional[str] = None,
    ) -> dict:
        if constraint_pose is not None:
            raise NotImplementedError("continuous_ik does not implement constrained/collision-aware paths")

        q0 = np.asarray(curr_joint_pos, dtype=np.float64).copy()
        target = _to_mat4(target_gripper_pose)
        if not np.isfinite(q0).all() or not np.isfinite(target).all():
            return {"status": "Fail", "reason": "nonfinite input"}

        T0 = self.fk(q0)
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
            x_sol, pos_err, rot_err, max_d, nfev = self._solve_substep(q0, q_prev, T_sub, w_reg, max_nfev)
            total_nfev += nfev

            if max_d > self.branch_soft_jump_rad:
                x_r, pe_r, re_r, md_r, nf_r = self._solve_substep(q0, q_prev, T_sub, 0.08, max_nfev)
                total_nfev += nf_r
                if md_r < max_d:
                    x_sol, pos_err, rot_err, max_d = x_r, pe_r, re_r, md_r

            if (not is_last) and max_d > self.branch_hard_jump_rad:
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
                self.audit.append(audit)
                return {
                    "status": "Fail",
                    "reason": "branch_jump_exceeded",
                    "ik": audit,
                }

            if is_last and (pos_err > self.pos_tol_m or rot_err > self.rot_tol_rad):
                polish_used = True
                x_p, pe_p, re_p, md_p, nf_p = self._solve_substep(q0, q_prev, target, 0.0, 350)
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
                    self.audit.append(audit)
                    return {
                        "status": "Fail",
                        "reason": "branch_jump_exceeded",
                        "ik": audit,
                    }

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
        self.audit.append(audit)
        if not ok:
            return {
                "status": "Fail",
                "reason": "IK residual above tolerance",
                "ik": audit,
            }

        pos_traj, vel_traj, duration = self._build_trajectory(waypoints)
        return {
            "status": "Success",
            "position": pos_traj,
            "velocity": vel_traj,
            "duration": duration,
            "collision_checked": False,
            "ik": audit,
        }

    def check_pose_ik(
        self,
        curr_joint_pos: np.ndarray,
        target_gripper_pose: Any,
        *,
        max_substeps: int = 6,
        max_nfev_step: int = 70,
        max_nfev_last: int = 130,
        max_nfev_polish: int = 200,
    ) -> dict:
        """Fast feasibility IK using Cartesian path continuation without trajectory building."""
        q0 = np.asarray(curr_joint_pos, dtype=np.float64).copy()
        target = _to_mat4(target_gripper_pose)
        if not np.isfinite(q0).all() or not np.isfinite(target).all():
            return {"status": "Fail", "reason": "nonfinite input", "pos_err_m": float("inf"), "rot_err_rad": float("inf")}

        T0 = self.fk(q0)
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
        for k in range(1, n_sub + 1):
            u = float(k) / float(n_sub)
            is_last = k == n_sub
            T_sub = np.eye(4, dtype=np.float64)
            T_sub[:3, 3] = (1.0 - u) * T0[:3, 3] + u * target[:3, 3]
            T_sub[:3, :3] = slerp([u]).as_matrix()[0] if slerp is not None else target[:3, :3]

            w_reg = 0.002 if is_last else 0.015
            max_nfev = max_nfev_last if is_last else max_nfev_step
            x_sol, pos_err, rot_err, max_d, _nfev = self._solve_substep(q0, q_prev, T_sub, w_reg, max_nfev)
            if max_d > self.branch_soft_jump_rad:
                x_r, pe_r, re_r, md_r, _ = self._solve_substep(q0, q_prev, T_sub, 0.08, max_nfev)
                if md_r < max_d:
                    x_sol, pos_err, rot_err, max_d = x_r, pe_r, re_r, md_r
            if (not is_last) and max_d > self.branch_hard_jump_rad:
                return {"status": "Fail", "reason": "branch_jump_exceeded", "pos_err_m": pos_err, "rot_err_rad": rot_err}
            if is_last and (pos_err > self.pos_tol_m or rot_err > self.rot_tol_rad):
                x_p, pe_p, re_p, md_p, _ = self._solve_substep(q0, q_prev, target, 0.0, max_nfev_polish)
                if (pe_p + 0.25 * re_p) < (pos_err + 0.25 * rot_err) and md_p <= self.branch_hard_jump_rad:
                    x_sol, pos_err, rot_err, max_d = x_p, pe_p, re_p, md_p
            if is_last:
                final_pos_err = pos_err
                final_rot_err = rot_err
                if max_d > self.branch_hard_jump_rad:
                    return {"status": "Fail", "reason": "branch_jump_exceeded", "pos_err_m": pos_err, "rot_err_rad": rot_err}
            q_prev = x_sol

        ok = bool(final_pos_err <= self.pos_tol_m and final_rot_err <= self.rot_tol_rad)
        return {
            "status": "Success" if ok else "Fail",
            "reason": "" if ok else "IK residual above tolerance",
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
