"""Dedicated Wheeled Mobile-Base + Arm(s) IK & Manipulation Controller.

Supports both:
  - ``MOBILE_DUAL_ARM`` (e.g. AgileX Cobot Magic: TRACER 2.0 base + lift + dual 6-DoF Piper arms)
  - ``MOBILE_SINGLE_ARM`` (e.g. Mobile Panda: Omron base + torso lift + 7-DoF Franka Panda arm)

Drives planar base actuators ``(x, y, yaw)`` and optional vertical ``lift`` via C2 smoothstep5
interpolation on native actuators, solves arm IK at the current driven base/lift pose using
exact MJCF TCP site kinematics & active-set DLS-IK, and provides pure-contact pick-and-place
primitives.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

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
    detect_planar_mobile_base,
    dls_nullspace_step,
    rot_error_vec,
    smoothstep5,
    tcp_jacobian,
    tcp_kinematics,
)


def _body_depth(m: mj.MjModel, bid: int) -> int:
    depth = 0
    cur = int(bid)
    while cur > 0:
        cur = int(m.body_parentid[cur])
        depth += 1
    return depth


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


class MobileBaseController(BaseEmbodimentController):
    """Dedicated controller for wheeled mobile manipulators (1-arm or 2-arm + planar base + lift)."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        super().__init__(m, d, spec, keyframe=keyframe)
        self.is_dual_arm: bool = (spec.family == EmbodimentFamily.MOBILE_DUAL_ARM)
        self.local_approach_axes: dict[str, np.ndarray] = {}
        self.chains: dict[str, ChainSpec] = {}
        self._build_mobile_spec()

    def _build_mobile_spec(self) -> None:
        info = detect_planar_mobile_base(self.m, self.spec.conveyor_act_ids)
        if info is None:
            raise ValueError("MobileBaseController requires a planar mobile base (x, y, yaw actuators)")

        self.base_x_aid: int = int(info["base_x_aid"])
        self.base_y_aid: int = int(info["base_y_aid"])
        self.base_yaw_aid: int = int(info["base_yaw_aid"])
        self.lift_aid: int | None = int(info["lift_aid"]) if info["lift_aid"] is not None else None

        self.base_x_jid, *self.base_x_lim = actuator_joint_and_limits(self.m, self.base_x_aid)
        self.base_y_jid, *self.base_y_lim = actuator_joint_and_limits(self.m, self.base_y_aid)
        self.base_yaw_jid, *self.base_yaw_lim = actuator_joint_and_limits(self.m, self.base_yaw_aid)
        self.base_x_qadr = int(self.m.jnt_qposadr[self.base_x_jid])
        self.base_y_qadr = int(self.m.jnt_qposadr[self.base_y_jid])
        self.base_yaw_qadr = int(self.m.jnt_qposadr[self.base_yaw_jid])

        if self.lift_aid is not None:
            self.lift_jid, *self.lift_lim = actuator_joint_and_limits(self.m, self.lift_aid)
            self.lift_qadr: int | None = int(self.m.jnt_qposadr[self.lift_jid])
        else:
            self.lift_jid = -1
            self.lift_lim = [0.0, 0.0]
            self.lift_qadr = None

        excluded_acts = {
            self.base_x_aid,
            self.base_y_aid,
            self.base_yaw_aid,
            *self.spec.conveyor_act_ids,
        }
        if self.lift_aid is not None:
            excluded_acts.add(self.lift_aid)

        if self.is_dual_arm:
            for side, prefixes in (
                ("left", ("arm_left/", "left_", "l_")),
                ("right", ("arm_right/", "right_", "r_")),
            ):
                self.chains[side] = self._build_one_chain(side, excluded_acts, prefixes=prefixes)
        else:
            self.chains["arm"] = self._build_one_chain("arm", excluded_acts, prefixes=None)
        self.spec.chains = self.chains

    def _build_one_chain(
        self,
        chain_name: str,
        excluded_acts: set[int],
        *,
        prefixes: tuple[str, ...] | None,
    ) -> ChainSpec:
        arm_aids: list[int] = []
        grip_aids: list[int] = []

        for a in range(self.m.nu):
            if a in excluded_acts:
                continue
            an = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
            is_joint = int(self.m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT)
            jid = int(self.m.actuator_trnid[a, 0]) if is_joint else -1
            jn = (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, jid) or "").lower() if jid >= 0 else ""
            if prefixes is not None and not (an.startswith(prefixes) or jn.startswith(prefixes)):
                continue
            jtype = int(self.m.jnt_type[jid]) if jid >= 0 else -1
            is_grip = (
                (not is_joint)
                or any(tok in an or tok in jn for tok in ("grip", "finger", "jaw", "joint7_finger", "joint8"))
                or jtype == int(mj.mjtJoint.mjJNT_SLIDE)
            )
            if is_grip:
                grip_aids.append(a)
            elif jtype == int(mj.mjtJoint.mjJNT_HINGE):
                arm_aids.append(a)

        # Sort arm actuators along the kinematic tree from base toward EE
        arm_aids.sort(
            key=lambda aid: (
                _body_depth(self.m, int(self.m.jnt_bodyid[int(self.m.actuator_trnid[aid, 0])])),
                aid,
            )
        )

        jids, qadrs, dadrs, los, his = [], [], [], [], []
        for aid in arm_aids:
            jid, lo, hi = actuator_joint_and_limits(self.m, aid)
            jids.append(jid)
            qadrs.append(int(self.m.jnt_qposadr[jid]))
            dadrs.append(int(self.m.jnt_dofadr[jid]))
            los.append(lo)
            his.append(hi)

        # Prefer explicit MJCF TCP site
        tcp_site_id: int | None = None
        if prefixes is not None:
            for pfx in prefixes:
                for tail in ("grip_site", "gripper", "pinch", "tcp", "ee_site"):
                    s = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, f"{pfx}{tail}")
                    if s >= 0:
                        tcp_site_id = int(s)
                        break
                if tcp_site_id is not None:
                    break
        else:
            for sn in (
                "gripper0_right_grip_site",
                "grip_site",
                "arm_grip_site",
                "arm_pinch",
                "pinch",
                "tcp",
                "ee_site",
            ):
                s = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, sn)
                if s >= 0:
                    tcp_site_id = int(s)
                    break

        ee_bid = -1
        if tcp_site_id is not None:
            ee_bid = int(self.m.site_bodyid[tcp_site_id])
        elif jids:
            ee_bid = int(self.m.jnt_bodyid[jids[-1]])

        ee_offset = np.zeros(3, dtype=np.float64) if tcp_site_id is not None else np.array([0.0, 0.0, 0.12], dtype=np.float64)
        self.local_approach_axes[chain_name] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Handle both positive-open [0, +open] and negative-open [-open, 0] parallel fingers cleanly
        g_open, g_close = [], []
        for aid in grip_aids:
            lo, hi = actuator_ctrl_limits(self.m, aid)
            if abs(lo) > abs(hi) * 2.0:
                g_open.append(lo)
                g_close.append(hi)
            else:
                g_open.append(hi)
                g_close.append(lo)

        comfort = np.array([self.d.qpos[a] for a in qadrs], dtype=np.float64)
        comfort = np.clip(comfort, np.array(los, dtype=np.float64), np.array(his, dtype=np.float64))

        return ChainSpec(
            name=chain_name,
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

    def _resolve_chain_name(self, side_or_arm: str | None) -> str:
        if side_or_arm is None:
            return "arm" if not self.is_dual_arm else "left"
        key = str(side_or_arm).strip().lower()
        if key in self.chains:
            return key
        if not self.is_dual_arm and key in ("arm", "right", "left", "main"):
            return "arm"
        raise ValueError(f"Unknown arm chain {side_or_arm!r}; available chains: {sorted(self.chains)}")

    def base_state(self, d: mj.MjData | None = None) -> tuple[float, float, float, float]:
        """Return current planar mobile base pose ``(x, y, yaw, lift)`` from MuJoCo state."""
        dd = self.d if d is None else d
        x = float(dd.qpos[self.base_x_qadr])
        y = float(dd.qpos[self.base_y_qadr])
        yaw = float(dd.qpos[self.base_yaw_qadr])
        lift = float(dd.qpos[self.lift_qadr]) if self.lift_qadr is not None else 0.0
        return x, y, yaw, lift

    def tcp_pose(self, side_or_arm: str = "arm", d: mj.MjData | None = None) -> tuple[np.ndarray, np.ndarray]:
        dd = self.d if d is None else d
        cname = self._resolve_chain_name(side_or_arm)
        return tcp_kinematics(self.m, dd, self.chains[cname])

    def tcp_pos(self, side_or_arm: str = "arm", d: mj.MjData | None = None) -> np.ndarray:
        p, _ = self.tcp_pose(side_or_arm, d=d)
        return p

    def select_arm_for_point(self, target_pos: Sequence[float]) -> str:
        if not self.is_dual_arm:
            return "arm"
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

    def make_ctrl(
        self,
        *,
        base_xyyaw: Sequence[float] | None = None,
        lift: float | None = None,
        arm_q: Sequence[float] | None = None,
        grip: float | None = None,
        left_q: Sequence[float] | None = None,
        right_q: Sequence[float] | None = None,
        left_grip: float | None = None,
        right_grip: float | None = None,
    ) -> np.ndarray:
        """Build a full actuator control vector preserving unspecified axes from current ``d.ctrl``."""
        u = self.d.ctrl.copy()
        if base_xyyaw is not None:
            if len(base_xyyaw) != 3:
                raise ValueError(f"base_xyyaw must have length 3, got {len(base_xyyaw)}")
            u[self.base_x_aid] = float(np.clip(base_xyyaw[0], self.base_x_lim[0], self.base_x_lim[1]))
            u[self.base_y_aid] = float(np.clip(base_xyyaw[1], self.base_y_lim[0], self.base_y_lim[1]))
            u[self.base_yaw_aid] = float(np.clip(base_xyyaw[2], self.base_yaw_lim[0], self.base_yaw_lim[1]))

        if lift is not None and self.lift_aid is not None:
            u[self.lift_aid] = float(np.clip(lift, self.lift_lim[0], self.lift_lim[1]))

        def _apply_chain(cname: str, q_val: Sequence[float] | None, g_val: float | None) -> None:
            ch = self.chains[cname]
            if q_val is not None:
                q_arr = np.asarray(q_val, dtype=np.float64)
                if q_arr.shape != (len(ch.act_ids),):
                    raise ValueError(f"Chain {cname!r} expects {len(ch.act_ids)} joint values, got {q_arr.shape}")
                q_clipped = np.clip(q_arr, ch.q_min, ch.q_max)
                for idx, aid in enumerate(ch.act_ids):
                    u[aid] = float(q_clipped[idx])
            if g_val is not None and ch.gripper_act_ids:
                f = float(np.clip(g_val, 0.0, 1.0))
                vals = (1.0 - f) * ch.gripper_close_ctrl + f * ch.gripper_open_ctrl
                for idx, aid in enumerate(ch.gripper_act_ids):
                    u[aid] = float(vals[idx])

        if self.is_dual_arm:
            if arm_q is not None or grip is not None:
                raise ValueError("Dual-arm mobile robot requires left_q/right_q and left_grip/right_grip")
            _apply_chain("left", left_q, left_grip)
            _apply_chain("right", right_q, right_grip)
        else:
            if any(v is not None for v in (left_q, right_q, left_grip, right_grip)):
                raise ValueError("Single-arm mobile robot expects arm_q/grip rather than left_*/right_*")
            _apply_chain("arm", arm_q, grip)
        return u

    def move_to_ctrl(
        self,
        u_target: np.ndarray,
        duration_s: float,
        *,
        record: bool = True,
    ) -> list[np.ndarray]:
        """Interpolate smoothly from current ``d.ctrl`` to ``u_target`` via C2 smoothstep5."""
        u0 = self.d.ctrl.copy()
        u1 = np.asarray(u_target, dtype=np.float64).copy()
        n = max(1, int(round(float(duration_s) / self.dt)))
        seg: list[np.ndarray] = []
        for k in range(1, n + 1):
            s = smoothstep5(k / n)
            u = (1.0 - s) * u0 + s * u1
            if record:
                self.step_ctrl(u)
            else:
                self.d.ctrl[:] = u
                mj.mj_step(self.m, self.d)
            seg.append(u.copy())
        return seg

    def hold_ctrl(
        self,
        u: np.ndarray,
        duration_s: float,
        *,
        record: bool = True,
    ) -> list[np.ndarray]:
        u_arr = np.asarray(u, dtype=np.float64).copy()
        n = max(1, int(round(float(duration_s) / self.dt)))
        seg: list[np.ndarray] = []
        for _ in range(n):
            if record:
                self.step_ctrl(u_arr)
            else:
                self.d.ctrl[:] = u_arr
                mj.mj_step(self.m, self.d)
            seg.append(u_arr.copy())
        return seg

    def move_base_to(
        self,
        x: float,
        y: float,
        yaw: float,
        lift: float | None = None,
        duration_s: float = 2.0,
        record: bool = True,
        settle_s: float = 0.25,
    ) -> list[np.ndarray]:
        """Drive wheeled base to ``(x, y, yaw)`` (and optional ``lift``) via native actuators."""
        yaw_w = _wrap_angle(float(yaw))
        u_target = self.make_ctrl(base_xyyaw=(float(x), float(y), yaw_w), lift=lift)
        seg = self.move_to_ctrl(u_target, duration_s=duration_s, record=record)
        if settle_s > 0.0:
            seg.extend(self.hold_ctrl(u_target, duration_s=settle_s, record=record))
        return seg

    def solve_arm_ik(
        self,
        side_or_arm: str,
        target_pos: Sequence[float],
        approach_axis: Sequence[float] | None = None,
        R_des: np.ndarray | None = None,
        max_iters: int = 140,
        tol_pos: float = 0.0025,
        *,
        tol_ori: float = 0.08,
        ori_weight: float = 0.30,
        null_gain: float = 0.14,
        q_init: np.ndarray | None = None,
        multistart: bool = True,
    ) -> IKResult:
        """Solve arm IK at the current driven mobile-base and lift pose."""
        cname = self._resolve_chain_name(side_or_arm)
        ch = self.chains[cname]
        p_des = np.asarray(target_pos, dtype=np.float64)
        R_target = np.asarray(R_des, dtype=np.float64) if R_des is not None else None
        ax_des = np.asarray(approach_axis, dtype=np.float64) if approach_axis is not None else None
        loc_ax = self.local_approach_axes[cname]
        has_ori = (R_target is not None) or (ax_des is not None)

        dk = mj.MjData(self.m)
        dk.qpos[:] = self.d.qpos
        dk.qvel[:] = 0.0
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)

        def _eval_fk(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            for idx, qa in enumerate(ch.qpos_adrs):
                dk.qpos[qa] = q_vec[idx]
            mj.mj_kinematics(self.m, dk)
            mj.mj_comPos(self.m, dk)
            p_cur, R = tcp_kinematics(self.m, dk, ch)
            pe = float(np.linalg.norm(p_des - p_cur))
            if R_target is not None:
                oe = float(np.linalg.norm(rot_error_vec(R, R_target)))
            elif ax_des is not None:
                _, _, oe = approach_axis_2dof_task(R @ loc_ax, ax_des, np.zeros((3, 1)))
            else:
                oe = 0.0
            return p_cur, R, pe, oe

        def _run_seed(q_seed: np.ndarray) -> IKResult:
            q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), ch.q_min, ch.q_max)
            iters = 0
            for it in range(1, max_iters + 1):
                iters = it
                p_cur, R, pos_err, ori_err = _eval_fk(q)
                if pos_err <= tol_pos and ((not has_ori) or ori_err <= tol_ori):
                    break
                e_p = p_des - p_cur
                Jp, Jr = tcp_jacobian(self.m, dk, ch, jacp, jacr)
                if R_target is not None:
                    e_r = rot_error_vec(R, R_target)
                    J = np.vstack([Jp, ori_weight * Jr])
                    err = np.concatenate([e_p, ori_weight * e_r])
                elif ax_des is not None:
                    J_ax, e_ax, _ = approach_axis_2dof_task(R @ loc_ax, ax_des, Jr)
                    J = np.vstack([Jp, ori_weight * J_ax])
                    err = np.concatenate([e_p, ori_weight * e_ax])
                else:
                    J = Jp
                    err = e_p

                q = dls_nullspace_step(
                    J,
                    err,
                    q,
                    ch.q_comfort,
                    ch.q_min,
                    ch.q_max,
                    damping=0.02,
                    null_gain=null_gain,
                    max_step=0.22,
                )

            _, _, final_pe, final_oe = _eval_fk(q)
            ok_pos = final_pe <= max(tol_pos * 2.0, 0.005)
            ok_ori = (not has_ori) or (final_oe <= max(tol_ori * 1.5, 0.12))
            return IKResult(
                converged=bool(ok_pos and ok_ori),
                q_sol=q.copy(),
                pos_err_m=final_pe,
                ori_err_rad=final_oe,
                iters=iters,
                chain_name=cname,
            )

        q_cur = np.array([self.d.qpos[a] for a in ch.qpos_adrs], dtype=np.float64)
        seeds: list[np.ndarray] = [q_cur if q_init is None else np.asarray(q_init, dtype=np.float64)]
        if multistart:
            seeds.append(ch.q_comfort.copy())
            n_dof = len(ch.qpos_adrs)
            delta1 = np.zeros(n_dof, dtype=np.float64)
            delta2 = np.zeros(n_dof, dtype=np.float64)
            if n_dof >= 4:
                delta1[1], delta1[2] = 0.35, -0.35
                delta2[1], delta2[2] = -0.35, 0.35
                if n_dof >= 6:
                    delta1[4] = 0.50
                    delta2[4] = -0.50
            seeds.append(np.clip(ch.q_comfort + delta1, ch.q_min, ch.q_max))
            seeds.append(np.clip(ch.q_comfort + delta2, ch.q_min, ch.q_max))

        best: IKResult | None = None
        for seed in seeds:
            res = _run_seed(seed)
            if best is None or (res.pos_err_m + 0.1 * res.ori_err_rad) < (best.pos_err_m + 0.1 * best.ori_err_rad):
                best = res
            if res.converged and res.pos_err_m <= tol_pos:
                return res
        assert best is not None
        return best

    def _make_arm_ctrl(
        self,
        cname: str,
        q_arm: Sequence[float] | None = None,
        grip: float | None = None,
    ) -> np.ndarray:
        if self.is_dual_arm:
            if cname == "left":
                return self.make_ctrl(left_q=q_arm, left_grip=grip)
            return self.make_ctrl(right_q=q_arm, right_grip=grip)
        return self.make_ctrl(arm_q=q_arm, grip=grip)

    def drive_and_pick_place(
        self,
        pick_pos: Sequence[float],
        place_pos: Sequence[float],
        *,
        side_or_arm: str | None = None,
        pick_base_xyyaw: Sequence[float] | None = None,
        place_base_xyyaw: Sequence[float] | None = None,
        lift: float | None = None,
        approach_axis: Sequence[float] | None = (0.0, 0.0, -1.0),
        R_des: np.ndarray | None = None,
        hover_z_offset: float = 0.13,
        grasp_z_offset: float = 0.0,
        place_z_offset: float = 0.008,
        open_grip: float = 1.0,
        close_grip: float = 0.0,
        drive_duration_s: float = 1.6,
        arm_duration_s: float = 0.85,
        grip_duration_s: float = 0.40,
        retreat_home: bool = True,
    ) -> dict[str, Any]:
        """Drive wheeled base and execute a complete pure-contact pick, lift, place, release, and retreat."""
        p_pick = np.asarray(pick_pos, dtype=np.float64)
        p_place = np.asarray(place_pos, dtype=np.float64)

        # 1. Drive wheeled base into pick stance
        if pick_base_xyyaw is not None:
            self.move_base_to(
                float(pick_base_xyyaw[0]),
                float(pick_base_xyyaw[1]),
                float(pick_base_xyyaw[2]),
                lift=lift,
                duration_s=drive_duration_s,
            )
        elif lift is not None:
            bx, by, byaw, _ = self.base_state()
            self.move_base_to(bx, by, byaw, lift=lift, duration_s=0.8)

        cname = self._resolve_chain_name(side_or_arm) if side_or_arm is not None else self.select_arm_for_point(p_pick)
        ch = self.chains[cname]

        # Ensure gripper is open before approach
        u_open = self._make_arm_ctrl(cname, grip=open_grip)
        self.move_to_ctrl(u_open, duration_s=0.25)

        # 2. Pre-pick hover
        p_pre_pick = p_pick + np.array([0.0, 0.0, hover_z_offset], dtype=np.float64)
        ik_pre = self.solve_arm_ik(cname, p_pre_pick, approach_axis=approach_axis, R_des=R_des)
        if not ik_pre.converged:
            raise RuntimeError(f"Pre-pick IK failed for {cname}: {ik_pre}")
        self.move_to_ctrl(self._make_arm_ctrl(cname, q_arm=ik_pre.q_sol, grip=open_grip), duration_s=arm_duration_s)

        # 3. Descend straight onto grasp point (seeded from pre-pick)
        p_grasp = p_pick + np.array([0.0, 0.0, grasp_z_offset], dtype=np.float64)
        ik_grasp = self.solve_arm_ik(
            cname, p_grasp, approach_axis=approach_axis, R_des=R_des, q_init=ik_pre.q_sol, multistart=False
        )
        if not ik_grasp.converged:
            ik_grasp = self.solve_arm_ik(cname, p_grasp, approach_axis=approach_axis, R_des=R_des, q_init=ik_pre.q_sol)
        if not ik_grasp.converged:
            raise RuntimeError(f"Grasp IK failed for {cname}: {ik_grasp}")
        self.move_to_ctrl(self._make_arm_ctrl(cname, q_arm=ik_grasp.q_sol, grip=open_grip), duration_s=arm_duration_s)

        # 4. Close pure-contact jaws and settle friction grasp
        u_close = self._make_arm_ctrl(cname, q_arm=ik_grasp.q_sol, grip=close_grip)
        self.move_to_ctrl(u_close, duration_s=grip_duration_s)
        self.hold_ctrl(u_close, duration_s=0.25)

        # 5. Lift object cleanly above table
        u_lift = self._make_arm_ctrl(cname, q_arm=ik_pre.q_sol, grip=close_grip)
        self.move_to_ctrl(u_lift, duration_s=arm_duration_s)
        lifted_tcp_z = float(self.tcp_pos(cname)[2])

        # 6. Optional base reposition while carrying grasped object
        if place_base_xyyaw is not None:
            self.move_base_to(
                float(place_base_xyyaw[0]),
                float(place_base_xyyaw[1]),
                float(place_base_xyyaw[2]),
                lift=lift,
                duration_s=drive_duration_s,
            )

        # 7. Move above place target
        p_pre_place = p_place + np.array([0.0, 0.0, hover_z_offset], dtype=np.float64)
        ik_pre_place = self.solve_arm_ik(cname, p_pre_place, approach_axis=approach_axis, R_des=R_des)
        if not ik_pre_place.converged:
            raise RuntimeError(f"Pre-place IK failed for {cname}: {ik_pre_place}")
        self.move_to_ctrl(
            self._make_arm_ctrl(cname, q_arm=ik_pre_place.q_sol, grip=close_grip),
            duration_s=arm_duration_s,
        )

        # 8. Lower smoothly to place target
        p_drop = p_place + np.array([0.0, 0.0, place_z_offset], dtype=np.float64)
        ik_place = self.solve_arm_ik(
            cname, p_drop, approach_axis=approach_axis, R_des=R_des, q_init=ik_pre_place.q_sol, multistart=False
        )
        if not ik_place.converged:
            ik_place = self.solve_arm_ik(
                cname, p_drop, approach_axis=approach_axis, R_des=R_des, q_init=ik_pre_place.q_sol
            )
        if not ik_place.converged:
            raise RuntimeError(f"Place IK failed for {cname}: {ik_place}")
        self.move_to_ctrl(
            self._make_arm_ctrl(cname, q_arm=ik_place.q_sol, grip=close_grip),
            duration_s=arm_duration_s,
        )
        self.hold_ctrl(self._make_arm_ctrl(cname, q_arm=ik_place.q_sol, grip=close_grip), duration_s=0.15)

        # 9. Open jaws smoothly and let object settle on tabletop
        u_release = self._make_arm_ctrl(cname, q_arm=ik_place.q_sol, grip=open_grip)
        self.move_to_ctrl(u_release, duration_s=grip_duration_s)
        self.hold_ctrl(u_release, duration_s=0.25)

        # 10. Retreat straight up, then return arm to comfort pose (zero residual robot contact!)
        self.move_to_ctrl(
            self._make_arm_ctrl(cname, q_arm=ik_pre_place.q_sol, grip=open_grip),
            duration_s=arm_duration_s,
        )
        if retreat_home:
            u_home = self._make_arm_ctrl(cname, q_arm=ch.q_comfort, grip=open_grip)
            self.move_to_ctrl(u_home, duration_s=arm_duration_s)
            self.hold_ctrl(u_home, duration_s=0.35)

        return {
            "chain": cname,
            "base_final_xyyaw_lift": self.base_state(),
            "lifted_tcp_z": lifted_tcp_z,
            "ik_pre_pick_err_mm": round(ik_pre.pos_err_m * 1000.0, 3),
            "ik_grasp_err_mm": round(ik_grasp.pos_err_m * 1000.0, 3),
            "ik_pre_place_err_mm": round(ik_pre_place.pos_err_m * 1000.0, 3),
            "ik_place_err_mm": round(ik_place.pos_err_m * 1000.0, 3),
            "total_steps": len(self.ctrl_log),
        }
