"""Dedicated Unitree G1 Humanoid Controller (7-DOF Elbow-Down Dual-Arm IK + CoM Balance + Dex1/Dex3)."""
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
    rot_error_vec,
    smoothstep5,
    tcp_kinematics,
)


_G1_ARM_JOINTS = {
    "left": [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    "right": [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
}

_G1_COMFORT_Q = {
    "left": np.array([0.28, 0.24, 0.08, 0.85, 0.0, 0.0, 0.0], dtype=np.float64),
    "right": np.array([0.28, -0.24, -0.08, 0.85, 0.0, 0.0, 0.0], dtype=np.float64),
}

_G1_WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
_G1_LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]


class G1HumanoidController(BaseEmbodimentController):
    """Unitree G1 dedicated controller: ergonomic 7-DOF elbow-down arm IK + standing balance + Dex1/Dex3."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        super().__init__(m, d, spec, keyframe=keyframe)
        self.is_dex1 = (spec.family == EmbodimentFamily.G1_DEX1)
        self._act_by_joint: dict[int, int] = {}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT):
                jid = int(m.actuator_trnid[a, 0])
                if jid >= 0:
                    self._act_by_joint[jid] = a

        self.stand_ctrl = self.d.ctrl.copy()
        self.stand_qpos = self.d.qpos.copy()
        self._build_chains()
        self.torso_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")

    def _find_act_for_joint_name(self, jname: str) -> tuple[int, int] | None:
        jid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0 and jid in self._act_by_joint:
            return jid, self._act_by_joint[jid]
        for a in range(self.m.nu):
            if int(self.m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT):
                continue
            an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
            if jname.replace("_joint", "") in an:
                return int(self.m.actuator_trnid[a, 0]), a
        return None

    def _build_chains(self) -> None:
        self.chains: dict[str, ChainSpec] = {}
        self.waist_acts: list[int] = []
        self.waist_jids: list[int] = []
        for jn in _G1_WAIST_JOINTS:
            res = self._find_act_for_joint_name(jn)
            if res is not None:
                self.waist_jids.append(res[0])
                self.waist_acts.append(res[1])

        self.leg_acts: list[int] = []
        self.leg_jids: list[int] = []
        for jn in _G1_LEG_JOINTS:
            res = self._find_act_for_joint_name(jn)
            if res is not None:
                self.leg_jids.append(res[0])
                self.leg_acts.append(res[1])

        for side in ("left", "right"):
            jids, qadrs, dadrs, aids, los, his = [], [], [], [], [], []
            missing: list[str] = []
            for jn in _G1_ARM_JOINTS[side]:
                res = self._find_act_for_joint_name(jn)
                if res is None:
                    missing.append(jn)
                    continue
                jid, aid = res
                _, lo, hi = actuator_joint_and_limits(self.m, aid)
                if "elbow" in jn:
                    hi = min(hi, 1.45)
                jids.append(jid)
                qadrs.append(int(self.m.jnt_qposadr[jid]))
                dadrs.append(int(self.m.jnt_dofadr[jid]))
                aids.append(aid)
                los.append(lo)
                his.append(hi)
            if missing:
                raise ValueError(f"G1 {side} arm missing required actuated joints: {missing}")

            ee_cands = (
                [f"{side}_dex1_base_link", f"{side}_wrist_yaw_link"]
                if self.is_dex1
                else [f"{side}_hand_palm_link", f"{side}_rubber_hand", f"{side}_wrist_yaw_link"]
            )
            ee_bid = -1
            for cn in ee_cands:
                b = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, cn)
                if b > 0:
                    ee_bid = int(b)
                    break
            if ee_bid < 0:
                ee_bid = int(self.m.jnt_bodyid[jids[-1]])
            ee_offset = np.array([0.095, 0.0, 0.0], dtype=np.float64) if self.is_dex1 else np.array([0.08, 0.0, 0.0], dtype=np.float64)

            g_aids: list[int] = []
            g_open: list[float] = []
            g_close: list[float] = []
            for a in range(self.m.nu):
                an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
                if not an.startswith(side):
                    continue
                if self.is_dex1 and "dex1" in an:
                    lo, hi = actuator_ctrl_limits(self.m, a)
                    g_aids.append(a)
                    g_open.append(hi * 0.92)
                    g_close.append(lo * 0.85)
                elif (not self.is_dex1) and ("hand_" in an or "thumb" in an or "index" in an or "middle" in an):
                    lo, hi = actuator_ctrl_limits(self.m, a)
                    g_aids.append(a)
                    sign = -1.0 if side == "right" else 1.0
                    if "thumb_0" in an:
                        g_open.append(0.0)
                        g_close.append(float(np.clip(0.35 * sign, lo, hi)))
                    elif "thumb" in an:
                        g_open.append(0.0)
                        g_close.append(float(np.clip(0.65 * sign if abs(hi) > abs(lo) else lo * 0.7, lo, hi)))
                    else:
                        g_open.append(0.0)
                        g_close.append(lo * 0.85 if abs(lo) > abs(hi) else hi * 0.85)

            comfort = np.clip(_G1_COMFORT_Q[side].copy(), np.array(los), np.array(his))
            self.chains[side] = ChainSpec(
                name=side,
                joint_ids=jids,
                qpos_adrs=qadrs,
                dof_adrs=dadrs,
                act_ids=aids,
                q_min=np.array(los, dtype=np.float64),
                q_max=np.array(his, dtype=np.float64),
                q_comfort=comfort,
                ee_body_id=ee_bid,
                ee_local_offset=ee_offset,
                gripper_act_ids=g_aids,
                gripper_open_ctrl=np.array(g_open, dtype=np.float64),
                gripper_close_ctrl=np.array(g_close, dtype=np.float64),
            )
        self.spec.chains = self.chains

    def torso_forward(self, d: mj.MjData | None = None) -> np.ndarray:
        """Return horizontal world unit vector pointing forward from G1's torso."""
        dd = self.d if d is None else d
        fwd = dd.xmat[self.torso_bid].reshape(3, 3)[:, 0].copy()
        fwd[2] = 0.0
        n = float(np.linalg.norm(fwd))
        return (fwd / n) if n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    def tcp_pos(self, side: str, d: mj.MjData | None = None) -> np.ndarray:
        dd = self.d if d is None else d
        p, _ = tcp_kinematics(self.m, dd, self.chains[side])
        return p

    def solve_arm_ik(
        self,
        side: str,
        target_pos: Sequence[float],
        *,
        target_rot: np.ndarray | None = None,
        approach_axis: Sequence[float] | None = None,
        local_approach_axis: Sequence[float] = (1.0, 0.0, 0.0),
        use_waist: bool = False,
        max_iters: int = 80,
        pos_tol_m: float = 0.002,
        ori_tol_rad: float = 0.08,
        ori_weight: float = 0.35,
        null_gain: float = 0.16,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        """Solve ergonomic 7-DOF elbow-down G1 arm IK with exact post-solve FK verification."""
        ch = self.chains[side]
        p_des = np.asarray(target_pos, dtype=np.float64)
        qadrs = list(ch.qpos_adrs)
        dadrs = list(ch.dof_adrs)
        q_min = ch.q_min.copy()
        q_max = ch.q_max.copy()
        q_comfort = ch.q_comfort.copy()
        weights = np.array([1.0, 1.3, 1.1, 0.9, 1.2, 1.2, 1.2], dtype=np.float64)

        if use_waist and self.waist_jids:
            w_qadrs = [int(self.m.jnt_qposadr[j]) for j in self.waist_jids]
            w_dadrs = [int(self.m.jnt_dofadr[j]) for j in self.waist_jids]
            w_min = np.array([-0.45, -0.15, -0.05][: len(w_qadrs)], dtype=np.float64)
            w_max = np.array([0.45, 0.15, 0.32][: len(w_qadrs)], dtype=np.float64)
            w_comf = np.zeros(len(w_qadrs), dtype=np.float64)
            qadrs = w_qadrs + qadrs
            dadrs = w_dadrs + dadrs
            q_min = np.concatenate([w_min, q_min])
            q_max = np.concatenate([w_max, q_max])
            q_comfort = np.concatenate([w_comf, q_comfort])
            weights = np.concatenate([np.full(len(w_qadrs), 4.0), weights])

        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        q_cur_seed = np.array([dk.qpos[a] for a in qadrs], dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        seeds = [np.clip(q_cur_seed, q_min, q_max)]
        if q_init is None:
            seeds.append(q_comfort.copy())
        loc_ax = np.asarray(local_approach_axis, dtype=np.float64)
        loc_ax /= max(1e-9, float(np.linalg.norm(loc_ax)))
        has_ori = (target_rot is not None) or (approach_axis is not None)

        def _eval_fk(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            for idx, qa in enumerate(qadrs):
                dk.qpos[qa] = q_vec[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            p_cur, R = tcp_kinematics(self.m, dk, ch)
            pe = float(np.linalg.norm(p_des - p_cur))
            if target_rot is not None:
                oe = float(np.linalg.norm(rot_error_vec(R, target_rot)))
            elif approach_axis is not None:
                _, _, oe = approach_axis_2dof_task(R @ loc_ax, np.asarray(approach_axis, dtype=np.float64), np.zeros((3, 1)))
            else:
                oe = 0.0
            return p_cur, R, pe, oe

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        best_res: IKResult | None = None
        for seed in seeds:
            q = seed.copy()
            iters = 0
            for it in range(1, max_iters + 1):
                iters = it
                p_cur, R, pos_err, ori_err = _eval_fk(q)
                if pos_err <= pos_tol_m and ((not has_ori) or ori_err <= ori_tol_rad):
                    break
                e_p = p_des - p_cur
                mj.mj_jac(self.m, dk, jacp, jacr, p_cur, ch.ee_body_id)
                Jp = jacp[:, dadrs]
                Jr = jacr[:, dadrs]

                if target_rot is not None:
                    e_r = rot_error_vec(R, target_rot)
                    J = np.vstack([Jp, ori_weight * Jr])
                    err = np.concatenate([e_p, ori_weight * e_r])
                elif approach_axis is not None:
                    J_ax, e_ax, _ = approach_axis_2dof_task(R @ loc_ax, np.asarray(approach_axis, dtype=np.float64), Jr)
                    J = np.vstack([Jp, ori_weight * J_ax])
                    err = np.concatenate([e_p, ori_weight * e_ax])
                else:
                    J = Jp
                    err = e_p

                q = dls_nullspace_step(
                    J, err, q, q_comfort, q_min, q_max,
                    damping=0.02, null_gain=null_gain, max_step=0.22, joint_weights=weights,
                )

            # Recompute exact FK residuals on the returned q (NEVER report pre-update residuals!)
            _, _, final_pos_err, final_ori_err = _eval_fk(q)
            ok_pos = final_pos_err <= max(pos_tol_m * 2.5, 0.006)
            ok_ori = (not has_ori) or (final_ori_err <= max(ori_tol_rad * 1.5, 0.12))
            cand = IKResult(
                converged=bool(ok_pos and ok_ori),
                q_sol=q.copy(),
                pos_err_m=final_pos_err,
                ori_err_rad=final_ori_err,
                iters=iters,
                chain_name=side,
            )
            if best_res is None:
                best_res = cand
            else:
                cand_key = (0 if cand.converged else 1, cand.pos_err_m + 0.05 * cand.ori_err_rad)
                best_key = (0 if best_res.converged else 1, best_res.pos_err_m + 0.05 * best_res.ori_err_rad)
                if cand_key < best_key:
                    best_res = cand
            if cand.converged:
                break

        assert best_res is not None
        return best_res

    def split_waist_arm_q(self, q_sol: np.ndarray, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
        """Split a `[waist, arm]` solution returned by `solve_arm_ik(..., use_waist=True)` into `(waist_q, arm_q)`."""
        arr = np.asarray(q_sol, dtype=np.float64).ravel()
        n_w = len(self.waist_acts)
        n_a = len(self.chains[side].act_ids)
        if arr.size != n_w + n_a:
            raise ValueError(f"Expected {n_w + n_a} DOFs ([waist({n_w}), arm({n_a})]), got {arr.size}")
        return arr[:n_w].copy(), arr[n_w:].copy()

    def make_standing_ctrl(
        self,
        *,
        left_q: np.ndarray | None = None,
        right_q: np.ndarray | None = None,
        waist_q: np.ndarray | None = None,
        left_grip: float | None = None,
        right_grip: float | None = None,
        base_ctrl: np.ndarray | None = None,
    ) -> np.ndarray:
        """Assemble full actuator vector keeping G1 legs rock-steady in standing balance."""
        u = (self.stand_ctrl if base_ctrl is None else base_ctrl).copy()
        if waist_q is not None:
            wq = np.asarray(waist_q, dtype=np.float64).ravel()
            if wq.size != len(self.waist_acts):
                raise ValueError(f"waist_q expects {len(self.waist_acts)} values, got {wq.size}")
            for idx, aid in enumerate(self.waist_acts):
                u[aid] = float(wq[idx])
        for side, q_arm, g_frac in (("left", left_q, left_grip), ("right", right_q, right_grip)):
            ch = self.chains[side]
            if q_arm is not None:
                aq = np.asarray(q_arm, dtype=np.float64).ravel()
                if aq.size != len(ch.act_ids):
                    raise ValueError(
                        f"{side}_q expects {len(ch.act_ids)} arm joints, got {aq.size}. "
                        "If from solve_arm_ik(..., use_waist=True), split with split_waist_arm_q() first."
                    )
                for idx, aid in enumerate(ch.act_ids):
                    u[aid] = float(aq[idx])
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
