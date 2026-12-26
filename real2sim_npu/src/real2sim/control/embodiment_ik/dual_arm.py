"""Dedicated Fixed Dual-Arm Tabletop Controller (ALOHA / VX300s / Bimanual) with Exact Site TCP."""
from __future__ import annotations

from typing import Sequence

import mujoco as mj
import numpy as np

from .base import (
    BaseEmbodimentController,
    ChainSpec,
    EmbodimentSpec,
    IKResult,
    actuator_ctrl_limits,
    actuator_joint_and_limits,
    approach_axis_2dof_task,
    dls_nullspace_step,
    smoothstep5,
    tcp_jacobian,
    tcp_kinematics,
)


class DualArmTabletopController(BaseEmbodimentController):
    """Dedicated dual-arm tabletop controller with independent left/right 6-DOF IK & exact declared TCP sites."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        super().__init__(m, d, spec, keyframe=keyframe)
        self.local_approach_axes: dict[str, np.ndarray] = {}
        self._build_chains()

    def _build_chains(self) -> None:
        self.chains: dict[str, ChainSpec] = {}
        for side, prefixes in (("left", ("arm_left/", "left_", "l_")), ("right", ("arm_right/", "right_", "r_"))):
            arm_aids: list[int] = []
            grip_aids: list[int] = []
            for a in range(self.m.nu):
                an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
                if not an.startswith(prefixes):
                    continue
                is_joint = int(self.m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT)
                jid_cand = int(self.m.actuator_trnid[a, 0]) if is_joint else -1
                is_slide = is_joint and 0 <= jid_cand < self.m.njnt and int(self.m.jnt_type[jid_cand]) == int(mj.mjtJoint.mjJNT_SLIDE)
                if (not is_joint) or is_slide or any(k in an for k in ("grip", "finger", "jaw")):
                    grip_aids.append(a)
                else:
                    arm_aids.append(a)

            jids, qadrs, dadrs, los, his = [], [], [], [], []
            for aid in arm_aids:
                jid, lo, hi = actuator_joint_and_limits(self.m, aid)
                jids.append(jid)
                qadrs.append(int(self.m.jnt_qposadr[jid]))
                dadrs.append(int(self.m.jnt_dofadr[jid]))
                los.append(lo)
                his.append(hi)

            # Prefer explicit MJCF TCP site (e.g. `arm_left/gripper`, `arm_right/gripper` -> 0.0 mm TCP error!)
            tcp_site_id = None
            for pfx in prefixes:
                for tail in ("gripper", "pinch", "tcp", "ee_site", "grip_site"):
                    s = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, f"{pfx}{tail}")
                    if s >= 0:
                        tcp_site_id = int(s)
                        break
                if tcp_site_id is not None:
                    break

            ee_bid = -1
            if tcp_site_id is not None:
                ee_bid = int(self.m.site_bodyid[tcp_site_id])
            else:
                for pfx in prefixes:
                    for tail in ("gripper_link", "gripper_base", "ee_gripper_link", "wrist_link", "hand", "link6", "link7"):
                        b = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, f"{pfx}{tail}")
                        if b > 0:
                            ee_bid = int(b)
                            break
                    if ee_bid > 0:
                        break
            if ee_bid < 0 and jids:
                ee_bid = int(self.m.jnt_bodyid[jids[-1]])

            if tcp_site_id is not None:
                ee_offset = np.zeros(3, dtype=np.float64)
                self.local_approach_axes[side] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                # Infer actual fingertip offset & approach axis from gripper finger bodies when available (e.g. dual Piper +Z vs ALOHA +X)
                finger_bids = [
                    int(self.m.jnt_bodyid[int(self.m.actuator_trnid[ga, 0])])
                    for ga in grip_aids
                    if int(self.m.actuator_trntype[ga]) == int(mj.mjtTrn.mjTRN_JOINT)
                    and 0 <= int(self.m.actuator_trnid[ga, 0]) < self.m.njnt
                ]
                if finger_bids and ee_bid > 0:
                    R_ee = self.d.xmat[ee_bid].reshape(3, 3)
                    p_f = np.mean([self.d.xpos[fb] for fb in finger_bids], axis=0)
                    v_loc = R_ee.T @ (p_f - self.d.xpos[ee_bid])
                    vn = float(np.linalg.norm(v_loc))
                    if vn > 0.02:
                        ee_offset = v_loc
                        self.local_approach_axes[side] = v_loc / vn
                    else:
                        ee_offset = np.array([0.13, 0.0, -0.003], dtype=np.float64)
                        self.local_approach_axes[side] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    ee_offset = np.array([0.13, 0.0, -0.003], dtype=np.float64)
                    self.local_approach_axes[side] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            g_open, g_close = [], []
            for aid in grip_aids:
                lo, hi = actuator_ctrl_limits(self.m, aid)
                g_open.append(hi * 0.92)
                g_close.append(lo)

            comfort = np.array([self.d.qpos[a] for a in qadrs], dtype=np.float64)
            comfort = np.clip(comfort, np.array(los), np.array(his))
            self.chains[side] = ChainSpec(
                name=side,
                joint_ids=jids,
                qpos_adrs=qadrs,
                dof_adrs=dadrs,
                act_ids=arm_aids,
                q_min=np.array(los, dtype=np.float64),
                q_max=np.array(his, dtype=np.float64),
                q_comfort=comfort,
                ee_body_id=ee_bid,
                ee_local_offset=ee_offset,
                tcp_site_id=tcp_site_id,
                gripper_act_ids=grip_aids,
                gripper_open_ctrl=np.array(g_open, dtype=np.float64),
                gripper_close_ctrl=np.array(g_close, dtype=np.float64),
            )
        self.spec.chains = self.chains

    def tcp_pos(self, side: str, d: mj.MjData | None = None) -> np.ndarray:
        dd = self.d if d is None else d
        p, _ = tcp_kinematics(self.m, dd, self.chains[side])
        return p

    def select_arm_for_point(self, target_pos: Sequence[float]) -> str:
        p = np.asarray(target_pos, dtype=np.float64)
        best_side = "left"
        best_dist = 1e9
        for side, ch in self.chains.items():
            if not ch.joint_ids:
                continue
            base_bid = int(self.m.jnt_bodyid[ch.joint_ids[0]])
            dist = float(np.linalg.norm(self.d.xpos[base_bid] - p))
            if dist < best_dist:
                best_dist = dist
                best_side = side
        return best_side

    def solve_arm_ik(
        self,
        side: str,
        target_pos: Sequence[float],
        *,
        approach_axis: Sequence[float] | None = (0.0, 0.0, -1.0),
        max_iters: int = 80,
        pos_tol_m: float = 0.002,
        ori_tol_rad: float = 0.10,
        ori_weight: float = 0.25,
        null_gain: float = 0.16,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        ch = self.chains[side]
        p_des = np.asarray(target_pos, dtype=np.float64)
        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        q = np.array([dk.qpos[a] for a in ch.qpos_adrs], dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        q = np.clip(q, ch.q_min, ch.q_max)
        loc_ax = self.local_approach_axes[side]
        has_ori = approach_axis is not None

        def _eval_fk(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            for idx, qa in enumerate(ch.qpos_adrs):
                dk.qpos[qa] = q_vec[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            p_cur, R = tcp_kinematics(self.m, dk, ch)
            pe = float(np.linalg.norm(p_des - p_cur))
            if has_ori:
                _, _, oe = approach_axis_2dof_task(R @ loc_ax, np.asarray(approach_axis, dtype=np.float64), np.zeros((3, 1)))
            else:
                oe = 0.0
            return p_cur, R, pe, oe

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            p_cur, R, pos_err, ori_err = _eval_fk(q)
            if pos_err <= pos_tol_m and ((not has_ori) or ori_err <= ori_tol_rad):
                break
            e_p = p_des - p_cur
            Jp, Jr = tcp_jacobian(self.m, dk, ch, jacp, jacr)
            if has_ori:
                J_ax, e_ax, _ = approach_axis_2dof_task(R @ loc_ax, np.asarray(approach_axis, dtype=np.float64), Jr)
                J = np.vstack([Jp, ori_weight * J_ax])
                err = np.concatenate([e_p, ori_weight * e_ax])
            else:
                J = Jp
                err = e_p

            q = dls_nullspace_step(
                J, err, q, ch.q_comfort, ch.q_min, ch.q_max,
                damping=0.02, null_gain=null_gain, max_step=0.22,
            )

        _, _, final_pos_err, final_ori_err = _eval_fk(q)
        ok_pos = final_pos_err <= max(pos_tol_m * 3.0, 0.006)
        ok_ori = (not has_ori) or (final_ori_err <= max(ori_tol_rad * 1.5, 0.15))
        return IKResult(
            converged=bool(ok_pos and ok_ori),
            q_sol=q.copy(),
            pos_err_m=final_pos_err,
            ori_err_rad=final_ori_err,
            iters=iters,
            chain_name=side,
        )

    def make_ctrl(
        self,
        *,
        left_q: np.ndarray | None = None,
        right_q: np.ndarray | None = None,
        left_grip: float | None = None,
        right_grip: float | None = None,
    ) -> np.ndarray:
        u = self.d.ctrl.copy()
        for side, q_arm, g_frac in (("left", left_q, left_grip), ("right", right_q, right_grip)):
            ch = self.chains[side]
            if q_arm is not None:
                for idx, aid in enumerate(ch.act_ids):
                    u[aid] = float(q_arm[idx])
            if g_frac is not None and ch.gripper_act_ids:
                f = float(np.clip(g_frac, 0.0, 1.0))
                vals = (1.0 - f) * ch.gripper_close_ctrl + f * ch.gripper_open_ctrl
                for idx, aid in enumerate(ch.gripper_act_ids):
                    u[aid] = float(vals[idx])
        return u

    def move_to_ctrl(self, u_target: np.ndarray, duration_s: float) -> None:
        u0 = self.d.ctrl.copy()
        n = max(1, int(round(duration_s / self.dt)))
        for k in range(1, n + 1):
            s = smoothstep5(k / n)
            self.step_ctrl((1.0 - s) * u0 + s * u_target)
