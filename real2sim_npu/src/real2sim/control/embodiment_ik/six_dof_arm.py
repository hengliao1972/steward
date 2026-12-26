"""Dedicated 5-DOF (SO-101) & 6-DOF (Piper) Tabletop Arm Controller with Exact Site TCP & Approach-Axis IK."""
from __future__ import annotations

from typing import Sequence

import mujoco as mj
import numpy as np

from .base import (
    BaseEmbodimentController,
    ChainSpec,
    EmbodimentFamily,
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


class SixDofArmController(BaseEmbodimentController):
    """Dedicated controller for 5-DOF SO-101 and 6-DOF Piper tabletop arms."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        super().__init__(m, d, spec, keyframe=keyframe)
        self.is_so101 = (spec.family == EmbodimentFamily.SO101_5DOF)
        self._build_chain()

    def _build_chain(self) -> None:
        arm_aids: list[int] = []
        grip_aids: list[int] = []
        for a in range(self.m.nu):
            an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
            if any(k in an for k in ("belt", "conv", "roller")):
                continue
            is_joint = int(self.m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT)
            jid = int(self.m.actuator_trnid[a, 0]) if is_joint else -1
            jn = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, jid) or "").lower() if jid >= 0 else ""
            jtype = int(self.m.jnt_type[jid]) if jid >= 0 else -1
            if (not is_joint) or any(k in an or k in jn for k in ("grip", "finger", "jaw", "act7", "act8")) or jtype == int(mj.mjtJoint.mjJNT_SLIDE):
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

        # Prefer explicit MJCF TCP site (e.g. SO-101's `arm_gripperframe` -> 0.0 mm TCP error!)
        tcp_site_id = None
        for sn in ("arm_gripperframe", "gripperframe", "arm_tcp", "tcp", "grip_site", "arm_gripper_site"):
            s = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, sn)
            if s >= 0:
                tcp_site_id = int(s)
                break

        ee_cands = (
            ("arm_gripper", "gripper", "arm_wrist", "wrist")
            if self.is_so101
            else ("arm_link6", "link6", "arm_gripper_base", "gripper_base", "arm_hand")
        )
        ee_bid = -1
        if tcp_site_id is not None:
            ee_bid = int(self.m.site_bodyid[tcp_site_id])
        else:
            for cn in ee_cands:
                b = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, cn)
                if b > 0:
                    ee_bid = int(b)
                    break
        if ee_bid < 0 and jids:
            ee_bid = int(self.m.jnt_bodyid[jids[-1]])

        # Explicit per-embodiment TCP offset & approach axis when no declared MJCF site exists
        if tcp_site_id is not None:
            ee_offset = np.zeros(3, dtype=np.float64)
            # SO-101 arm_gripperframe local -Z points out of jaws; Piper/others use +Z
            self.local_approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64) if self.is_so101 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        elif self.is_so101:
            ee_offset = np.array([-0.0079, -0.0002, -0.0981], dtype=np.float64)
            self.local_approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            # Piper 6-DOF link6 flange +Z extends ~0.12m to fingertip pinch center
            ee_offset = np.array([0.0, 0.0, 0.120], dtype=np.float64)
            self.local_approach_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        g_open, g_close = [], []
        for aid in grip_aids:
            lo, hi = actuator_ctrl_limits(self.m, aid)
            if abs(lo) > abs(hi) * 2.0:
                g_open.append(lo * 0.9)
                g_close.append(hi)
            else:
                g_open.append(hi * 0.9)
                g_close.append(lo)

        comfort = np.array([self.d.qpos[a] for a in qadrs], dtype=np.float64)
        comfort = np.clip(comfort, np.array(los), np.array(his))

        self.chain = ChainSpec(
            name="arm",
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
        self.spec.chains = {"arm": self.chain}

    def tcp_pos(self, d: mj.MjData | None = None) -> np.ndarray:
        dd = self.d if d is None else d
        p, _ = tcp_kinematics(self.m, dd, self.chain)
        return p

    def solve_ik(
        self,
        target_pos: Sequence[float],
        *,
        approach_axis: Sequence[float] | None = (0.0, 0.0, -1.0),
        wrist_roll_rad: float | None = None,
        max_iters: int = 90,
        pos_tol_m: float = 0.002,
        ori_tol_rad: float = 0.12,
        ori_weight: float = 0.25,
        null_gain: float = 0.14,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        """Solve 5-DOF approach-axis IK; locks wrist_roll_rad INSIDE solver and verifies exact FK."""
        ch = self.chain
        p_des = np.asarray(target_pos, dtype=np.float64)
        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        q = np.array([dk.qpos[a] for a in ch.qpos_adrs], dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        q = np.clip(q, ch.q_min, ch.q_max)

        locked = np.zeros(len(q), dtype=bool)
        if wrist_roll_rad is not None and len(q) >= 5:
            q[-1] = float(np.clip(wrist_roll_rad, ch.q_min[-1], ch.q_max[-1]))
            locked[-1] = True

        has_ori = approach_axis is not None
        eff_ori_w = (ori_weight * 0.55) if self.is_so101 else ori_weight

        def _eval_fk(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            for idx, qa in enumerate(ch.qpos_adrs):
                dk.qpos[qa] = q_vec[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            p_cur, R = tcp_kinematics(self.m, dk, ch)
            pe = float(np.linalg.norm(p_des - p_cur))
            if has_ori:
                _, _, oe = approach_axis_2dof_task(R @ self.local_approach_axis, np.asarray(approach_axis, dtype=np.float64), np.zeros((3, 1)))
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
                J_ax, e_ax, _ = approach_axis_2dof_task(R @ self.local_approach_axis, np.asarray(approach_axis, dtype=np.float64), Jr)
                J = np.vstack([Jp, eff_ori_w * J_ax])
                err = np.concatenate([e_p, eff_ori_w * e_ax])
            else:
                J = Jp
                err = e_p

            q = dls_nullspace_step(
                J, err, q, ch.q_comfort, ch.q_min, ch.q_max,
                damping=0.02, null_gain=null_gain, max_step=0.20, locked_mask=locked,
            )

        _, _, final_pos_err, final_ori_err = _eval_fk(q)
        ok_pos = final_pos_err <= max(pos_tol_m * 3.0, 0.006)
        ok_ori = (not has_ori) or (final_ori_err <= max(ori_tol_rad * 1.5, 0.18))
        return IKResult(
            converged=bool(ok_pos and ok_ori),
            q_sol=q.copy(),
            pos_err_m=final_pos_err,
            ori_err_rad=final_ori_err,
            iters=iters,
            chain_name="arm",
        )

    def make_ctrl(self, q_arm: np.ndarray, gripper_open_frac: float = 1.0) -> np.ndarray:
        u = self.d.ctrl.copy()
        for idx, aid in enumerate(self.chain.act_ids):
            u[aid] = float(q_arm[idx])
        if self.chain.gripper_act_ids:
            f = float(np.clip(gripper_open_frac, 0.0, 1.0))
            vals = (1.0 - f) * self.chain.gripper_close_ctrl + f * self.chain.gripper_open_ctrl
            for idx, aid in enumerate(self.chain.gripper_act_ids):
                u[aid] = float(vals[idx])
        return u

    def move_to(self, q_arm: np.ndarray, duration_s: float, gripper_open_frac: float = 1.0) -> None:
        u0 = self.d.ctrl.copy()
        u1 = self.make_ctrl(q_arm, gripper_open_frac=gripper_open_frac)
        n = max(1, int(round(duration_s / self.dt)))
        for k in range(1, n + 1):
            s = smoothstep5(k / n)
            self.step_ctrl((1.0 - s) * u0 + s * u1)
