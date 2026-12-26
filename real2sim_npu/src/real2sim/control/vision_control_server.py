import base64, json, math, os, pathlib, threading, time
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import cv2
import mujoco
import numpy as np
import requests
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

import tempfile
BASE = pathlib.Path(os.environ.get("REAL2SIM_RUNS_ROOT", str(pathlib.Path(tempfile.gettempdir()) / "real2sim_runs")))
SAM3_URL = os.environ.get("REAL2SIM_SAM3_URL", "http://127.0.0.1:18461/api/segment")

SCENES = {
    "ep091_v2": {
        "xml": str(BASE / "v2_ep091_1213_210654/model.xml"),
        "robot": "franka",
        "task": "Pick up the yellow block from the wooden table and drop it inside the hollow blue cup.",
        "table_z": 0.70,
        "obj": "yellow_block",
        "goal_body": "blue_cup",
        "cup_rim_z": 0.778,
        "tol_xy": 0.045,
        "perturb_xy": 0.020,
        "success_type": "inside_cup",
        "workspace_bounds": {"x": [-0.05, 0.55], "y": [-0.35, 0.35], "z": [0.705, 1.15]},
    },
    "ep052_v2": {
        "xml": str(BASE / "v2_ep052_v2_1214_013320/model.xml"),
        "robot": "franka",
        "task": "Pick up the purple cup from inside the recessed kitchen sink and place it upright on the right countertop near (x=0.30, y=-0.40, z=0.905).",
        "table_z": 0.635,
        "obj": "cup_purple",
        "goal_xyz": [0.30, -0.40, 0.905],
        "min_z": 0.86,
        "tol_xy": 0.10,
        "perturb_xy": 0.018,
        "success_type": "place_counter",
        "workspace_bounds": {"x": [0.0, 0.55], "y": [-0.50, 0.15], "z": [0.63, 1.25]},
    },
    "ep089_v2": {
        "xml": str(BASE / "v2_ep089_v2_1213_224909/model.xml"),
        "robot": "franka",
        "task": "Pick up a white cylindrical adapter from the white table and place it onto the purple mat.",
        "table_z": 0.70,
        "obj": "white_adapter_1",
        "goal_body": "purple_mat",
        "tol_xy": 0.11,
        "perturb_xy": 0.018,
        "success_type": "place_xy",
        "workspace_bounds": {"x": [-0.15, 0.45], "y": [0.85, 1.35], "z": [0.70, 1.15]},
    },
    "mustard_v2": {
        "xml": str(BASE / "v2_mustard_1213_210645/model.xml"),
        "robot": "franka",
        "task": "Pick up the yellow mustard bottle from the white table and place it upright on the right side of the table near (x=0.145, y=0.26, z=0.75).",
        "table_z": 0.75,
        "obj": "mustard_bottle",
        "goal_xyz": [0.145, 0.26, 0.75],
        "tol_xy": 0.08,
        "perturb_xy": 0.020,
        "success_type": "place_xy",
        "workspace_bounds": {"x": [-0.30, 0.35], "y": [-0.35, 0.40], "z": [0.75, 1.25]},
    },
    "piper_pink_v2": {
        "xml": str(BASE / "v2_piper_pink_v2_1214_012125/model.xml"),
        "robot": "piper_left",
        "task": "Pick up a pink block from the purple plate on the left and place it on the grid table next to the orange (around 6 cm left/behind the orange).",
        "table_z": 0.72,
        "obj": "pink_block_1",
        "goal_xyz": [-0.07, -0.27, 0.72],
        "tol_xy": 0.085,
        "perturb_xy": 0.012,
        "success_type": "place_xy",
        "workspace_bounds": {"x": [-0.38, 0.05], "y": [-0.45, -0.15], "z": [0.72, 1.05]},
    },
    "piper_orange_v2": {
        "xml": str(BASE / "v2_piper_orange_v2_1214_012124/model.xml"),
        "robot": "piper_right",
        "task": "Pick up the orange from the grid table and place it inside the black pan on the right.",
        "table_z": 0.72,
        "obj": "orange",
        "goal_body": "black_pan",
        "tol_xy": 0.115,
        "perturb_xy": 0.015,
        "success_type": "place_xy",
        "workspace_bounds": {"x": [-0.05, 0.45], "y": [-0.20, 0.25], "z": [0.72, 1.05]},
    },
}


class VisionSession:
    def __init__(self, scene_name: str, out_dir: str, seed: int = 3):
        self.scene_name = scene_name
        self.spec = SCENES[scene_name]
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.model = mujoco.MjModel.from_xml_path(self.spec["xml"])
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.wrist_renderer = mujoco.Renderer(self.model, height=320, width=320)
        self.robot = self.spec["robot"]
        self._setup_robot()
        self.frames = []
        self.step_count = 0
        self.max_obj_z = 0.0
        self.obj_init_z = 0.0
        self.obstacle_contacts = 0
        self.gripper_state = "open"
        self.action_log = []
        self._reset_sim()

    def _setup_robot(self):
        m = self.model
        if self.robot == "franka":
            self.arm_acts = list(range(7))
            self.grip_acts = [7]
            self.grip_open = [float(m.actuator_ctrlrange[7, 1])]
            self.grip_close = [float(m.actuator_ctrlrange[7, 0])]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
            self.tcp_local = np.array([0.0, 0.0, 0.103])
            self.q_bent = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.78])
            self.rot_w = 0.30
            self.robot_body_ids = set(
                i for i in range(m.nbody)
                if any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").lower()
                       for k in ["link", "hand", "finger", "panda"])
            )
        elif self.robot == "piper_left":
            self.arm_acts = list(range(6))
            self.grip_acts = [6, 7]
            self.grip_open = [float(m.actuator_ctrlrange[a, 1]) * 0.95 for a in self.grip_acts]
            self.grip_close = [float(m.actuator_ctrlrange[a, 0]) for a in self.grip_acts]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_link6")
            self.tcp_local = np.array([0.0, 0.0, 0.135])
            self.q_bent = np.array([0.4, 1.3, -1.1, 0.0, 0.8, 0.0])
            self.rot_w = 0.10
            self.robot_body_ids = set(
                i for i in range(m.nbody)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(("L_", "R_"))
            )
        elif self.robot == "piper_right":
            self.arm_acts = list(range(8, 14))
            self.grip_acts = [14, 15]
            self.grip_open = [float(m.actuator_ctrlrange[a, 1]) * 0.95 for a in self.grip_acts]
            self.grip_close = [float(m.actuator_ctrlrange[a, 0]) for a in self.grip_acts]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_link6")
            self.tcp_local = np.array([0.0, 0.0, 0.135])
            self.q_bent = np.array([-0.4, 1.3, -1.1, 0.0, 0.8, 0.0])
            self.rot_w = 0.10
            self.robot_body_ids = set(
                i for i in range(m.nbody)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(("L_", "R_"))
            )
        self.arm_qpos_idx = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.arm_acts]
        self.arm_dof_idx = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.arm_acts]
        self.obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.spec["obj"])
        self.obj_jnt = m.body_jntadr[self.obj_bid]
        self.obj_qpos = m.jnt_qposadr[self.obj_jnt]
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "main_cam")
        if self.cam_id < 0:
            self.cam_id = 0

    def _reset_sim(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
            for k, a in enumerate(self.arm_acts):
                d.ctrl[a] = d.qpos[self.arm_qpos_idx[k]]
        else:
            for k, (a, qi) in enumerate(zip(self.arm_acts, self.arm_qpos_idx)):
                d.qpos[qi] = self.q_bent[k]
                d.ctrl[a] = self.q_bent[k]
        for ga, gv in zip(self.grip_acts, self.grip_open):
            d.ctrl[ga] = gv
        if self.seed > 0:
            rng = np.random.default_rng(2026 + self.seed * 53)
            r = self.spec["perturb_xy"]
            dx, dy = rng.uniform(-r, r, size=2)
            yaw = rng.uniform(-0.30, 0.30)
            d.qpos[self.obj_qpos + 0] += dx
            d.qpos[self.obj_qpos + 1] += dy
            q_orig = d.qpos[self.obj_qpos + 3 : self.obj_qpos + 7].copy()
            q_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            q_new = np.zeros(4)
            mujoco.mju_mulQuat(q_new, q_yaw, q_orig)
            d.qpos[self.obj_qpos + 3 : self.obj_qpos + 7] = q_new
        mujoco.mj_forward(m, d)
        for _ in range(150):
            mujoco.mj_step(m, d)
        self.obj_init_z = float(d.xpos[self.obj_bid][2])
        self.max_obj_z = self.obj_init_z
        self._capture_video_frame("reset")

    def tcp_world(self):
        p = self.data.xpos[self.ee_body]
        R = self.data.xmat[self.ee_body].reshape(3, 3)
        return p + R @ self.tcp_local, R

    def _render_wrist(self):
        tcp, _ = self.tcp_world()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [tcp[0], tcp[1], self.spec["table_z"]]
        cam.distance = max(0.14, float(tcp[2] - self.spec["table_z"]) + 0.09)
        cam.elevation = -89.5
        cam.azimuth = 90.0
        self.wrist_renderer.update_scene(self.data, camera=cam)
        rgb = self.wrist_renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.line(bgr, (145, 160), (175, 160), (0, 255, 0), 1)
        cv2.line(bgr, (160, 145), (160, 175), (0, 255, 0), 1)
        cv2.circle(bgr, (160, 160), 4, (0, 255, 0), 1)
        fov_rad = math.radians(45.0)
        span_m = 2.0 * cam.distance * math.tan(fov_rad / 2.0)
        m_per_px = span_m / 320.0
        return bgr, {"wrist_center_xyz": [round(float(x), 4) for x in tcp], "m_per_px_at_table": round(m_per_px, 6), "axis_note": "image +u (right) = +X_world, image -v (up) = +Y_world, center=(160,160) is exact TCP XY"}

    def _render_main(self):
        self.renderer.update_scene(self.data, camera=self.cam_id)
        rgb = self.renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _capture_video_frame(self, label: str):
        main_bgr = self._render_main()
        wrist_bgr, _ = self._render_wrist()
        pip = cv2.resize(wrist_bgr, (180, 180))
        main_bgr[10:190, 450:630] = pip
        cv2.rectangle(main_bgr, (450, 10), (630, 190), (88, 212, 198), 2)
        cv2.putText(main_bgr, "WRIST CAM", (456, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (88, 212, 198), 1, cv2.LINE_AA)
        cv2.rectangle(main_bgr, (0, 444), (640, 480), (15, 20, 28), -1)
        tcp, _ = self.tcp_world()
        hud = f"DSH VISION-ONLY | {self.scene_name} | step={self.step_count} | {label} | grip={self.gripper_state}"
        cv2.putText(main_bgr, hud, (10, 467), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 245), 1, cv2.LINE_AA)
        self.frames.append(main_bgr)

    def observe(self, tag="obs"):
        main_bgr = self._render_main()
        wrist_bgr, wrist_meta = self._render_wrist()
        main_path = str(self.out_dir / f"{tag}_main.png")
        wrist_path = str(self.out_dir / f"{tag}_wrist.png")
        cv2.imwrite(main_path, main_bgr)
        cv2.imwrite(wrist_path, wrist_bgr)
        tcp, _ = self.tcp_world()
        m, d = self.model, self.data
        cam_pos = d.cam_xpos[self.cam_id].tolist()
        cam_xmat = d.cam_xmat[self.cam_id].reshape(3, 3).tolist()
        fovy = float(m.cam_fovy[self.cam_id])
        return {
            "ok": True,
            "scene": self.scene_name,
            "task": self.spec["task"],
            "step": self.step_count,
            "main_cam_path": main_path,
            "wrist_cam_path": wrist_path,
            "robot_tcp_xyz": [round(float(x), 4) for x in tcp],
            "gripper_state": self.gripper_state,
            "obstacle_contacts_so_far": int(self.obstacle_contacts),
            "workspace_bounds": self.spec["workspace_bounds"],
            "camera_calib": {
                "width": 640,
                "height": 480,
                "fovy_deg": round(fovy, 3),
                "cam_pos": [round(float(x), 5) for x in cam_pos],
                "cam_xmat": [[round(float(v), 5) for v in row] for row in cam_xmat],
                "table_z": self.spec["table_z"],
                "projection_note": "MuJoCo camera looks along -Z_cam, +X_cam is right, +Y_cam is up. Ray in cam frame: [(u-cx)/f, -(v-cy)/f, -1], f = (H/2)/tan(fovy/2). Ray in world: cam_xmat @ ray_cam.",
            },
            "wrist_calib": wrist_meta,
        }

    def _ik_from_q(self, target_pos, q_init, max_iter=200):
        m = self.model
        d_ik = mujoco.MjData(m)
        d_ik.qpos[:] = self.data.qpos[:]
        for k, qi in enumerate(self.arm_qpos_idx):
            d_ik.qpos[qi] = q_init[k]
        mujoco.mj_forward(m, d_ik)
        target_z_axis = np.array([0.0, 0.0, -1.0])
        for _ in range(max_iter):
            p = d_ik.xpos[self.ee_body]
            R = d_ik.xmat[self.ee_body].reshape(3, 3)
            tcp = p + R @ self.tcp_local
            err_p = target_pos - tcp
            cur_z = R[:, 2]
            err_r = np.cross(cur_z, target_z_axis)
            if np.linalg.norm(err_p) < 0.002 and np.linalg.norm(err_r) < 0.04:
                break
            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d_ik, jacp, jacr, tcp, self.ee_body)
            J = np.vstack([jacp[:, self.arm_dof_idx], self.rot_w * jacr[:, self.arm_dof_idx]])
            err = np.concatenate([err_p, self.rot_w * err_r])
            lam = 0.025
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), err)
            dq = np.clip(dq, -0.18, 0.18)
            for k, qi in enumerate(self.arm_qpos_idx):
                d_ik.qpos[qi] += dq[k]
                jnt = m.actuator_trnid[self.arm_acts[k], 0]
                if m.jnt_limited[jnt]:
                    lo, hi = m.jnt_range[jnt]
                    d_ik.qpos[qi] = np.clip(d_ik.qpos[qi], lo, hi)
            mujoco.mj_forward(m, d_ik)
        p = d_ik.xpos[self.ee_body]
        R = d_ik.xmat[self.ee_body].reshape(3, 3)
        final_err = float(np.linalg.norm(target_pos - (p + R @ self.tcp_local)))
        return np.array([d_ik.qpos[qi] for qi in self.arm_qpos_idx]), final_err

    def _solve_ik(self, target_pos):
        q_cur = np.array([self.data.qpos[qi] for qi in self.arm_qpos_idx])
        q1, e1 = self._ik_from_q(target_pos, q_cur)
        if e1 <= 0.005:
            return q1, e1
        q2, e2 = self._ik_from_q(target_pos, self.q_bent)
        return (q2, e2) if e2 < e1 else (q1, e1)

    def _check_obstacle_contacts(self):
        m, d = self.model, self.data
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.dist > -0.0015:
                continue
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            if (b1 in self.robot_body_ids) ^ (b2 in self.robot_body_ids):
                other = b2 if b1 in self.robot_body_ids else b1
                if other != self.obj_bid:
                    self.obstacle_contacts += 1
                    break

    def move_tcp(self, xyz, steps=200):
        target = np.array(xyz, dtype=float)
        q_target, ik_err = self._solve_ik(target)
        q_start = np.array([self.data.qpos[qi] for qi in self.arm_qpos_idx])
        grip_vals = self.grip_open if self.gripper_state == "open" else self.grip_close
        self.step_count += 1
        self.action_log.append({"step": self.step_count, "action": "move_tcp", "target": [round(float(x), 4) for x in target], "ik_err": round(ik_err, 4)})
        for s in range(steps):
            alpha = min(1.0, (s + 1) / max(1, int(steps * 0.8)))
            q_cmd = (1 - alpha) * q_start + alpha * q_target
            for k, a in enumerate(self.arm_acts):
                self.data.ctrl[a] = q_cmd[k]
            for ga, gv in zip(self.grip_acts, grip_vals):
                self.data.ctrl[ga] = gv
            mujoco.mj_step(self.model, self.data)
            z = float(self.data.xpos[self.obj_bid][2])
            if z > self.max_obj_z:
                self.max_obj_z = z
            if s % 10 == 0:
                self._check_obstacle_contacts()
            if s % 16 == 0:
                self._capture_video_frame(f"move({target[0]:.2f},{target[1]:.2f},{target[2]:.2f})")
        obs = self.observe(tag=f"step_{self.step_count:02d}")
        obs["ik_err_m"] = round(ik_err, 4)
        return obs

    def set_gripper(self, state: str, steps=180):
        self.gripper_state = "close" if state.lower().startswith("c") else "open"
        grip_vals = self.grip_close if self.gripper_state == "close" else self.grip_open
        self.step_count += 1
        self.action_log.append({"step": self.step_count, "action": "set_gripper", "state": self.gripper_state})
        for s in range(steps):
            for ga, gv in zip(self.grip_acts, grip_vals):
                self.data.ctrl[ga] = gv
            mujoco.mj_step(self.model, self.data)
            z = float(self.data.xpos[self.obj_bid][2])
            if z > self.max_obj_z:
                self.max_obj_z = z
            if s % 16 == 0:
                self._capture_video_frame(f"grip={self.gripper_state}")
        return self.observe(tag=f"step_{self.step_count:02d}")

    def evaluate(self):
        for s in range(250):
            mujoco.mj_step(self.model, self.data)
            if s % 20 == 0:
                self._capture_video_frame("settle")
        vid_path = str(self.out_dir / "vision_closed_loop.mp4")
        if self.frames:
            h, w = self.frames[0].shape[:2]
            vw = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
            for f in self.frames:
                vw.write(f)
            vw.release()
        obj_end = self.data.xpos[self.obj_bid].copy()
        lift = float(self.max_obj_z - self.obj_init_z)
        if "goal_body" in self.spec:
            gbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.spec["goal_body"])
            g_ref = self.data.xpos[gbid].copy()
        else:
            g_ref = np.array(self.spec["goal_xyz"], dtype=float)
        xy_err = float(np.linalg.norm(obj_end[:2] - g_ref[:2]))
        stype = self.spec["success_type"]
        if stype == "inside_cup":
            ok = (xy_err < self.spec["tol_xy"]) and (obj_end[2] < self.spec["cup_rim_z"] - 0.015) and (lift >= 0.05)
        elif stype == "place_counter":
            ok = (xy_err < self.spec["tol_xy"]) and (obj_end[2] > self.spec["min_z"]) and (lift >= 0.18)
        else:
            ok = (xy_err < self.spec["tol_xy"]) and (lift >= 0.05)
        res = {
            "ok": True,
            "scene": self.scene_name,
            "seed": self.seed,
            "pass": bool(ok),
            "vision_only_no_xpos_leaked": True,
            "total_actions": self.step_count,
            "lift_m": round(lift, 4),
            "xy_err_m": round(xy_err, 4),
            "obj_end_xyz": [round(float(x), 4) for x in obj_end],
            "obstacle_contact_events": int(self.obstacle_contacts),
            "video_path": vid_path,
            "video_frames": len(self.frames),
            "action_log": self.action_log,
        }
        (self.out_dir / "vision_eval_result.json").write_text(json.dumps(res, indent=2))
        return res


app = FastAPI()
LOCK = threading.Lock()
SESSIONS = {}

class ResetReq(BaseModel):
    session_id: str
    scene: str
    out_dir: str
    seed: int = 3

class MoveReq(BaseModel):
    session_id: str
    xyz: list[float]
    steps: int = 200

class GripReq(BaseModel):
    session_id: str
    state: str
    steps: int = 180

class EvalReq(BaseModel):
    session_id: str

class Sam3Req(BaseModel):
    image_path: str
    prompts: list[str]

@app.get("/health")
def health():
    return {"ok": True, "service": "vision_only_sim_control", "scenes": list(SCENES.keys()), "active_sessions": list(SESSIONS.keys())}

def build_sam3_options_payload(prompts: list[str], threshold: float = 0.4) -> dict:
    """Build the JSON `options` payload expected by bundled `sam3_api_srv.py` (`/api/segment`)."""
    clean_prompts = [{"text": str(p)} for p in prompts if str(p).strip()]
    return {"prompts": clean_prompts, "threshold": float(threshold)}


def parse_sam3_response(js: dict, prompts: list[str]) -> list[dict]:
    """Parse bundled `sam3_api_srv.py` `results[]` payload (with legacy flat `boxes` fallback)."""
    results = js.get("results")
    if isinstance(results, list):
        by_prompt: dict[str, dict] = {}
        for idx, item in enumerate(results):
            if not isinstance(item, dict):
                continue
            p_field = item.get("prompt")
            p_text = p_field.get("text") if isinstance(p_field, dict) else (str(p_field) if p_field is not None else "")
            if not p_text and idx < len(prompts):
                p_text = prompts[idx]
            by_prompt[p_text] = item
        out = []
        for prompt in prompts:
            item = by_prompt.get(prompt)
            if not item:
                out.append({"prompt": prompt, "found": False})
                continue
            boxes = item.get("boxes") or []
            scores = item.get("scores") or item.get("out_probs") or []
            best = None
            if isinstance(boxes, list) and boxes:
                best_idx = 0
                if isinstance(scores, list) and len(scores) == len(boxes):
                    best_idx = max(range(len(scores)), key=lambda i: float(scores[i]))
                bb = boxes[best_idx]
                sc = scores[best_idx] if isinstance(scores, list) and best_idx < len(scores) else 1.0
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    cx = 0.5 * (float(bb[0]) + float(bb[2]))
                    cy = 0.5 * (float(bb[1]) + float(bb[3]))
                    best = {
                        "prompt": prompt,
                        "found": True,
                        "centroid_uv": [round(cx, 2), round(cy, 2)],
                        "bbox": [round(float(v), 1) for v in bb],
                        "score": round(float(sc), 3),
                    }
            out.append(best or {"prompt": prompt, "found": False})
        return out

    # Legacy single-prompt flat schema fallback
    boxes = js.get("boxes") or js.get("detections") or []
    scores = js.get("scores") or []
    out = []
    for prompt in prompts:
        best = None
        if isinstance(boxes, list) and boxes:
            b = boxes[0]
            if isinstance(b, dict):
                bb = b.get("box") or b.get("bbox")
                sc = b.get("score", 1.0)
            else:
                bb = b
                sc = scores[0] if scores else 1.0
            if bb and len(bb) == 4:
                cx = 0.5 * (float(bb[0]) + float(bb[2]))
                cy = 0.5 * (float(bb[1]) + float(bb[3]))
                best = {
                    "prompt": prompt,
                    "found": True,
                    "centroid_uv": [round(cx, 2), round(cy, 2)],
                    "bbox": [round(float(v), 1) for v in bb],
                    "score": round(float(sc), 3),
                }
        out.append(best or {"prompt": prompt, "found": False, "raw_keys": list(js.keys())})
    return out


@app.post("/segment_sam3")
def api_sam3(req: Sam3Req):
    img_p = pathlib.Path(req.image_path)
    if not req.prompts:
        return {"ok": True, "npu_backend": SAM3_URL, "detections": []}
    payload = build_sam3_options_payload(req.prompts, threshold=0.4)
    try:
        with open(img_p, "rb") as f:
            r = requests.post(
                SAM3_URL,
                files={"file": (img_p.name, f, "image/png")},
                data={"options": json.dumps(payload)},
                timeout=30,
            )
        if r.status_code == 200:
            detections = parse_sam3_response(r.json(), req.prompts)
        else:
            detections = [{"prompt": p, "found": False, "status": r.status_code} for p in req.prompts]
    except Exception as e:
        detections = [{"prompt": p, "found": False, "err": str(e)[:120]} for p in req.prompts]
    return {"ok": True, "npu_backend": SAM3_URL, "detections": detections}

@app.post("/reset")
async def api_reset(req: ResetReq):
    with LOCK:
        sess = VisionSession(req.scene, req.out_dir, req.seed)
        SESSIONS[req.session_id] = sess
        return sess.observe(tag="step_00_init")

@app.post("/move_tcp")
async def api_move(req: MoveReq):
    with LOCK:
        sess = SESSIONS[req.session_id]
        return sess.move_tcp(req.xyz, steps=req.steps)

@app.post("/set_gripper")
async def api_grip(req: GripReq):
    with LOCK:
        sess = SESSIONS[req.session_id]
        return sess.set_gripper(req.state, steps=req.steps)

@app.post("/evaluate")
async def api_eval(req: EvalReq):
    with LOCK:
        sess = SESSIONS[req.session_id]
        return sess.evaluate()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SIM_CTRL_PORT", "7460")))
