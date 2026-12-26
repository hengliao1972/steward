"""General True-Contact Franka Emika Panda Executor (MjSpec + CoACD, ZERO kinematic teleport).

Combines:
- AR2S official Franka Panda MJCF (assets/robot/franka_emika_panda/panda.xml)
- MjSpec procedural attachment + elliptic cone + condim=4 + noslip contact physics
- Real2Gym reusable 6-DOF top-down pick-and-place skill (DLS Jacobian IK with orientation control)
- Zero qpos cheating: objects are lifted purely by finger-pad friction & contact forces.
"""
from __future__ import annotations

import math
import os
import pathlib
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PANDA_XML = pathlib.Path(
    os.environ["R2S_WORKSPACE"]
) / (
    "agentic_real2sim/assets/robot/franka_emika_panda/panda.xml"
)


def _rot_err_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Axis-angle rotation error vector in world frame taking R_cur -> R_des."""
    R_err = R_des @ R_cur.T
    return Rotation.from_matrix(R_err).as_rotvec()


def build_franka_scene_spec(
    objects: list[dict[str, Any]],
    *,
    support_z: float = 0.70,
    environment_boxes: list[dict[str, Any]] | None = None,
    robot_base_pos: list[float] | None = None,
    robot_base_yaw_deg: float = -135.0,
) -> tuple[mujoco.MjModel, dict[str, str]]:
    """Build a MuJoCo MjModel attaching Franka Panda + CoACD objects + support surface.

    Each item in `objects`:
      - name: str
      - visual_obj: str
      - collision_objs: list[str]
      - pos: [x, y, z]
      - quat: [w, x, y, z]
      - mass: float
      - friction: float
      - rgba: [r, g, b, a]
      - root_type: "free" | "fixed" (default "free")
    """
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 5
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 540

    # Place Franka base at upper-right of workspace facing the workspace center (like DROID!)
    r_pos = robot_base_pos if robot_base_pos is not None else [0.56, 0.36, support_z - 0.02]
    rad = math.radians(robot_base_yaw_deg)
    r_quat = [math.cos(rad / 2.0), 0.0, 0.0, math.sin(rad / 2.0)]
    link0 = spec.body("link0")
    if link0 is not None:
        link0.pos = r_pos
        link0.quat = r_quat

    # Upgrade Panda finger pad geoms to high-friction condim=4 for genuine contact grasping
    for bname in ("left_finger", "right_finger"):
        fb = spec.body(bname)
        if fb is not None:
            for g in fb.geoms:
                if g.contype != 0 or g.conaffinity != 0:
                    g.condim = 4
                    g.friction = [1.5, 0.03, 0.005]
                    g.solref = [0.004, 1.0]
                    g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # Add clean lighting
    spec.worldbody.add_light(
        name="key_light",
        pos=[0.0, -0.5, support_z + 1.8],
        dir=[0.1, 0.25, -1.0],
        diffuse=[0.75, 0.75, 0.72],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-0.8, 0.5, support_z + 1.4],
        dir=[0.4, -0.2, -1.0],
        diffuse=[0.35, 0.37, 0.40],
        castshadow=False,
    )

    # Support table / floor + optional environment geometry (sink walls, dish rack, etc.)
    if environment_boxes:
        for i, eb in enumerate(environment_boxes):
            spec.worldbody.add_geom(
                name=eb.get("name", f"env_{i}"),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=eb["pos"],
                size=[s / 2.0 for s in eb["size"]],
                rgba=eb.get("rgba", [0.85, 0.85, 0.85, 1.0]),
                condim=4,
                friction=[0.8, 0.01, 0.001],
            )
    else:
        spec.worldbody.add_geom(
            name="support_surface",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, support_z - 0.025],
            size=[0.9, 0.7, 0.025],
            rgba=[0.86, 0.85, 0.82, 1.0],
            condim=4,
            friction=[0.8, 0.01, 0.001],
        )

    # Attach all reconstructed CoACD objects
    obj_body_map: dict[str, str] = {}
    for obj in objects:
        nm = obj["name"]
        b = spec.worldbody.add_body(name=f"obj_{nm}", pos=obj["pos"], quat=obj.get("quat", [1, 0, 0, 0]))
        if obj.get("root_type", "free") == "free":
            b.add_freejoint(name=f"fj_{nm}")

        # Visual mesh (non-colliding, group 1)
        vis_mname = f"mvis_{nm}"
        spec.add_mesh(name=vis_mname, file=str(obj["visual_obj"]))
        b.add_geom(
            name=f"gvis_{nm}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=vis_mname,
            contype=0,
            conaffinity=0,
            group=1,
            rgba=obj.get("rgba", [0.7, 0.7, 0.7, 1.0]),
        )

        # CoACD collision meshes (high-fidelity contact, group 3)
        c_objs = obj.get("collision_objs") or [obj["visual_obj"]]
        mass_total = float(obj.get("mass", 0.15))
        fric = float(obj.get("friction", 0.7))
        per_mass = mass_total / max(len(c_objs), 1)
        for ci, cp in enumerate(c_objs):
            cmname = f"mcol_{nm}_{ci}"
            spec.add_mesh(name=cmname, file=str(cp))
            b.add_geom(
                name=f"gcol_{nm}_{ci}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=cmname,
                mass=per_mass,
                condim=4,
                friction=[max(fric, 0.7), 0.02, 0.005],
                solref=[0.005, 1.0],
                solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
                group=3,
                rgba=[0.6, 0.6, 0.6, 0.0],
            )
        obj_body_map[nm] = f"obj_{nm}"

    model = spec.compile()
    return model, obj_body_map


def execute_true_contact_pick_place(
    objects: list[dict[str, Any]],
    *,
    pickup_name: str,
    place_target_xyz: list[float],
    support_z: float = 0.70,
    environment_boxes: list[dict[str, Any]] | None = None,
    robot_base_pos: list[float] | None = None,
    robot_base_yaw_deg: float = -135.0,
    grasp_yaw_deg: float | None = None,
    grasp_z_offset: float = 0.012,
    render_mp4_path: str | None = None,
    render_grasp_png_path: str | None = None,
    camera_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a 100% genuine contact-friction Franka Panda pick-and-place task."""
    model, obj_body_map = build_franka_scene_spec(
        objects,
        support_z=support_z,
        environment_boxes=environment_boxes,
        robot_base_pos=robot_base_pos,
        robot_base_yaw_deg=robot_base_yaw_deg,
    )
    data = mujoco.MjData(model)

    # Neutral ready posture for Franka 7-DOF arm
    q_home = np.array([0.0, -0.45, 0.0, -2.15, 0.0, 1.75, 0.78], dtype=np.float64)
    for i in range(7):
        data.qpos[i] = q_home[i]
        data.ctrl[i] = q_home[i]
    data.qpos[7] = 0.04
    data.qpos[8] = 0.04
    data.ctrl[7] = 255.0  # open gripper
    mujoco.mj_forward(model, data)

    # Settle objects under gravity
    for _ in range(250):
        mujoco.mj_step(model, data)

    hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_body_map[pickup_name])
    arm_dofs = list(range(7))

    # Panda fingertip TCP is +0.103 m along hand local +Z axis
    tcp_local = np.array([0.0, 0.0, 0.103], dtype=np.float64)

    def tcp_pos_and_rot() -> tuple[np.ndarray, np.ndarray]:
        R = data.xmat[hand_bid].reshape(3, 3)
        p = data.xpos[hand_bid] + R @ tcp_local
        return p, R

    obj_start = data.xpos[obj_bid].copy()

    # Desired top-down hand orientation (hand +Z points straight down [0,0,-1])
    # Rotate around world Z by grasp_yaw_deg so fingers clamp across the narrowest dimension
    gyaw = math.radians(grasp_yaw_deg if grasp_yaw_deg is not None else 0.0)
    R_down = Rotation.from_euler("xyz", [math.pi, 0.0, gyaw]).as_matrix()

    place_p = np.asarray(place_target_xyz, dtype=np.float64)
    waypoints = [
        (obj_start + np.array([0.0, 0.0, 0.18]), 255.0, 22, "1. Approach"),
        (obj_start + np.array([0.0, 0.0, grasp_z_offset]), 255.0, 22, "2. Descend"),
        (obj_start + np.array([0.0, 0.0, grasp_z_offset]), 0.0,   14, "3. Contact Grasp"),
        (obj_start + np.array([0.0, 0.0, 0.24]), 0.0,   20, "4. Lift"),
        (place_p   + np.array([0.0, 0.0, 0.18]), 0.0,   26, "5. Transport"),
        (place_p   + np.array([0.0, 0.0, 0.04]), 0.0,   16, "6. Lower"),
        (place_p   + np.array([0.0, 0.0, 0.04]), 255.0, 10, "7. Release"),
        (place_p   + np.array([0.0, 0.0, 0.20]), 255.0, 14, "8. Retreat & Settle"),
    ]

    # Solve exact 6-DOF kinematic IK on a scratch MjData, then drive real MuJoCo position actuators smoothly!
    d_ik = mujoco.MjData(model)
    d_ik.qpos[:] = data.qpos[:]
    mujoco.mj_forward(model, d_ik)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    def solve_ik(tgt_pos: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        d_ik.qpos[:7] = q_seed.copy()
        mujoco.mj_forward(model, d_ik)
        for _ in range(100):
            R = d_ik.xmat[hand_bid].reshape(3, 3)
            p = d_ik.xpos[hand_bid] + R @ tcp_local
            e_pos = tgt_pos - p
            e_rot = _rot_err_vec(R, R_down)
            if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_jac(model, d_ik, jacp, jacr, p, hand_bid)
            J = np.vstack([jacp[:, arm_dofs], jacr[:, arm_dofs]])
            e = np.concatenate([e_pos, 0.5 * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 * np.eye(6), e)
            d_ik.qpos[:7] = np.clip(d_ik.qpos[:7] + 0.5 * dq, model.jnt_range[:7, 0], model.jnt_range[:7, 1])
            mujoco.mj_forward(model, d_ik)
        return d_ik.qpos[:7].copy()

    recorded: list[tuple[np.ndarray, str]] = []
    max_obj_z = float(obj_start[2])
    q_cur = data.qpos[:7].copy()
    cur_pos, _ = tcp_pos_and_rot()

    for wp_pos, grip_cmd, n_fr, lbl in waypoints:
        sp = cur_pos.copy()
        for fi in range(n_fr):
            alpha = (fi + 1) / float(n_fr)
            tgt = (1.0 - alpha) * sp + alpha * wp_pos
            q_des = solve_ik(tgt, q_cur)
            q_cur = q_des
            data.ctrl[:7] = q_des
            data.ctrl[7] = grip_cmd
            for _ in range(18):
                mujoco.mj_step(model, data)
                max_obj_z = max(max_obj_z, float(data.xpos[obj_bid][2]))
            recorded.append((data.qpos.copy(), lbl))
        cur_pos = wp_pos.copy()

    # Final settle check
    for _ in range(150):
        mujoco.mj_step(model, data)

    obj_end = data.xpos[obj_bid].copy()
    lift_gain = max_obj_z - float(obj_start[2])
    dist_to_target = float(np.linalg.norm(obj_end[:2] - place_p[:2]))
    grasp_success = (lift_gain > 0.08) and (dist_to_target < 0.16)

    if render_mp4_path:
        renderer = mujoco.Renderer(model, height=360, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cc = camera_cfg or {}
        cam.lookat[:] = cc.get("lookat", [0.12, 0.04, support_z + 0.08])
        cam.distance = float(cc.get("distance", 0.98))
        cam.azimuth = float(cc.get("azimuth", -138.0))
        cam.elevation = float(cc.get("elevation", -26.0))

        w = cv2.VideoWriter(str(render_mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 360))
        for idx, (qp, lbl) in enumerate(recorded):
            data.qpos[:] = qp
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            txt = f"Franka True-Contact + NPU AR2S | {lbl}"
            cv2.putText(bgr, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(bgr, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
            w.write(bgr)
            if render_grasp_png_path and idx == int(len(recorded) * 0.45):
                cv2.imwrite(str(render_grasp_png_path), bgr)
        w.release()
        renderer.close()

    return {
        "pickup_name": pickup_name,
        "pure_contact_grasp_success": bool(grasp_success),
        "lift_gain_m": round(lift_gain, 4),
        "start_pos": [round(float(x), 4) for x in obj_start],
        "end_pos": [round(float(x), 4) for x in obj_end],
        "dist_to_target_xy_m": round(dist_to_target, 4),
        "frames": len(recorded),
        "render_mp4_path": render_mp4_path,
    }


def execute_with_auto_friction_calibration(
    objects: list[dict[str, Any]],
    *,
    pickup_name: str,
    place_target_xyz: list[float],
    support_z: float = 0.70,
    environment_boxes: list[dict[str, Any]] | None = None,
    robot_base_pos: list[float] | None = None,
    robot_base_yaw_deg: float = -130.0,
    grasp_yaw_deg: float | None = None,
    grasp_z_offset: float = 0.012,
    friction_schedule: tuple[float, ...] = (0.35, 0.55, 0.85, 1.15, 1.40),
    render_mp4_path: str | None = None,
    camera_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """AR2S sysid / RoboSimStudio GaP-style automatic contact-friction calibration.

    Starts from the object's physical_prior friction. If pure-contact grasp slips,
    steps friction upward along friction_schedule until genuine contact grasp succeeds,
    then (optionally) renders only the calibrated run.
    """
    import copy
    base_fric = next((float(o.get("friction", 0.5)) for o in objects if o["name"] == pickup_name), 0.5)
    candidates = [base_fric] + [f for f in friction_schedule if f > base_fric + 0.05]
    history = []
    chosen_fric = base_fric
    last_res = None
    for fric in candidates:
        cand_objs = copy.deepcopy(objects)
        for o in cand_objs:
            if o["name"] == pickup_name:
                o["friction"] = fric
        res = execute_true_contact_pick_place(
            cand_objs,
            pickup_name=pickup_name,
            place_target_xyz=place_target_xyz,
            support_z=support_z,
            environment_boxes=environment_boxes,
            robot_base_pos=robot_base_pos,
            robot_base_yaw_deg=robot_base_yaw_deg,
            grasp_yaw_deg=grasp_yaw_deg,
            grasp_z_offset=grasp_z_offset,
            render_mp4_path=None,
        )
        history.append({"friction": fric, "success": res["pure_contact_grasp_success"], "lift_gain_m": res["lift_gain_m"]})
        last_res = res
        chosen_fric = fric
        if res["pure_contact_grasp_success"]:
            break

    if render_mp4_path and last_res is not None:
        cand_objs = copy.deepcopy(objects)
        for o in cand_objs:
            if o["name"] == pickup_name:
                o["friction"] = chosen_fric
        last_res = execute_true_contact_pick_place(
            cand_objs,
            pickup_name=pickup_name,
            place_target_xyz=place_target_xyz,
            support_z=support_z,
            environment_boxes=environment_boxes,
            robot_base_pos=robot_base_pos,
            robot_base_yaw_deg=robot_base_yaw_deg,
            grasp_yaw_deg=grasp_yaw_deg,
            grasp_z_offset=grasp_z_offset,
            render_mp4_path=render_mp4_path,
            camera_cfg=camera_cfg,
        )
    assert last_res is not None
    last_res["initial_prior_friction"] = base_fric
    last_res["calibrated_friction"] = chosen_fric
    last_res["calibration_history"] = history
    return last_res
