"""Dedicated 7-DOF Franka Panda Controller with ergonomic elbow-up swivel-angle nullspace IK."""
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
    rot_error_vec,
    smoothstep5,
    tcp_jacobian,
    tcp_kinematics,
)


_FRANKA_COMFORT_Q = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.75, 0.785], dtype=np.float64)


class FrankaPandaController(BaseEmbodimentController):
    """Dedicated 7-DOF Franka Panda controller with ergonomic nullspace and tendon/joint gripper."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        super().__init__(m, d, spec, keyframe=keyframe)
        self._build_chain()

    def _build_chain(self) -> None:
        arm_aids: list[int] = []
        grip_aids: list[int] = []
        for a in range(self.m.nu):
            an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
            if any(k in an for k in ("belt", "conv", "roller")):
                continue
            trntype = int(self.m.actuator_trntype[a])
            is_joint = (trntype == int(mj.mjtTrn.mjTRN_JOINT))
            jid = int(self.m.actuator_trnid[a, 0]) if is_joint else -1
            jtype = int(self.m.jnt_type[jid]) if jid >= 0 else -1
            if (not is_joint) or any(k in an for k in ("grip", "finger", "actuator8")) or jtype == int(mj.mjtJoint.mjJNT_SLIDE):
                grip_aids.append(a)
            elif len(arm_aids) < 7:
                arm_aids.append(a)
            else:
                grip_aids.append(a)

        if len(arm_aids) != 7:
            raise ValueError(f"FrankaPandaController expected 7 arm joint actuators, found {len(arm_aids)}")

        jids, qadrs, dadrs, los, his = [], [], [], [], []
        for aid in arm_aids:
            jid, lo, hi = actuator_joint_and_limits(self.m, aid)
            jids.append(jid)
            qadrs.append(int(self.m.jnt_qposadr[jid]))
            dadrs.append(int(self.m.jnt_dofadr[jid]))
            los.append(lo)
            his.append(hi)

        tcp_site_id = None
        for sn in ("arm_pinch", "pinch", "tcp", "grip_site", "arm_grip_site"):
            s = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, sn)
            if s >= 0:
                tcp_site_id = int(s)
                break

        ee_bid = -1
        for cn in ("arm_hand", "hand", "panda_hand", "arm_link7", "link7"):
            b = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, cn)
            if b > 0:
                ee_bid = int(b)
                break
        if ee_bid < 0:
            ee_bid = int(self.m.jnt_bodyid[jids[-1]])
        ee_offset = np.array([0.0, 0.0, 0.103], dtype=np.float64)

        # Correctly read actuator ctrlrange (e.g. [0, 255] for Franka tendon actuator8!) without mixing joint limits
        g_open, g_close = [], []
        for aid in grip_aids:
            lo, hi = actuator_ctrl_limits(self.m, aid)
            g_open.append(hi)
            g_close.append(lo)

        comfort = np.clip(_FRANKA_COMFORT_Q.copy(), np.array(los), np.array(his))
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
        target_rot: np.ndarray | None = None,
        max_iters: int = 80,
        pos_tol_m: float = 0.0015,
        ori_tol_rad: float = 0.05,
        ori_weight: float = 0.35,
        null_gain: float = 0.16,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        ch = self.chain
        p_des = np.asarray(target_pos, dtype=np.float64)
        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        q = np.array([dk.qpos[a] for a in ch.qpos_adrs], dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        q = np.clip(q, ch.q_min, ch.q_max)
        has_ori = (target_rot is not None) or (approach_axis is not None)

        def _eval_fk(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            for idx, qa in enumerate(ch.qpos_adrs):
                dk.qpos[qa] = q_vec[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            p_cur, R = tcp_kinematics(self.m, dk, ch)
            pe = float(np.linalg.norm(p_des - p_cur))
            if target_rot is not None:
                oe = float(np.linalg.norm(rot_error_vec(R, target_rot)))
            elif approach_axis is not None:
                _, _, oe = approach_axis_2dof_task(R[:, 2], np.asarray(approach_axis, dtype=np.float64), np.zeros((3, 1)))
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
            if target_rot is not None:
                e_r = rot_error_vec(R, target_rot)
                J = np.vstack([Jp, ori_weight * Jr])
                err = np.concatenate([e_p, ori_weight * e_r])
            elif approach_axis is not None:
                J_ax, e_ax, _ = approach_axis_2dof_task(R[:, 2], np.asarray(approach_axis, dtype=np.float64), Jr)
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
        ok_pos = final_pos_err <= max(pos_tol_m * 3.0, 0.005)
        ok_ori = (not has_ori) or (final_ori_err <= max(ori_tol_rad * 2.0, 0.10))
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
