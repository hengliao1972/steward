"""AR2S-style Video-Guided MuJoCo Physics SysID (zero CUDA).

Optimizes MuJoCo physics parameters (friction, contactTime/solref, mass_scale)
against a real video-tracked 3D object trajectory using simulator-in-the-loop
Nelder-Mead optimization.
"""
from __future__ import annotations

import copy
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import minimize

try:
    from steward.scene.mjcf import build_mjcf
except Exception:
    build_mjcf = None
from steward.scene.schema import SceneState


def _patch_entity_physics(
    scene_dict: dict[str, Any],
    entity_id: str,
    *,
    friction: float,
    contact_time: float,
    mass_scale: float,
) -> dict[str, Any]:
    s = copy.deepcopy(scene_dict)
    for ent in s.get("entities", []):
        if ent.get("id") == entity_id:
            link = ent["body"]["links"][0]
            mat = link.setdefault("material", {"value": {}})["value"]
            mat["friction"] = float(friction)
            mat["contactTime"] = float(contact_time)
            iner = link.get("inertial", {}).get("value")
            if iner and "mass" in iner:
                iner["mass"] = max(0.005, float(iner["mass"]) * float(mass_scale))
                if "diagonal" in iner:
                    iner["diagonal"] = [max(1e-7, float(d) * float(mass_scale)) for d in iner["diagonal"]]
            break
    return s


def _rollout_trajectory(
    scene_dict: dict[str, Any],
    entity_id: str,
    sample_times_s: list[float],
    initial_linvel: list[float],
    external_force: list[float] | None = None,
) -> np.ndarray:
    scene = SceneState.from_dict(scene_dict)
    built = build_mjcf(scene, timestep=0.002)
    model = built.compile()
    data = mujoco.MjData(model)
    built.apply_initial(model, data)

    bname = next(iter(built.names[entity_id].bodies.values()))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
    # Find freejoint qvel address
    jname = built.names[entity_id].root_joints[0]
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    dof_adr = int(model.jnt_dofadr[jid])
    data.qvel[dof_adr : dof_adr + 3] = np.asarray(initial_linvel, dtype=np.float64)

    t0 = sample_times_s[0]
    preds = []
    cur_t = 0.0
    dt = float(model.opt.timestep)
    for ts in sample_times_s:
        target_dt = max(0.0, ts - t0)
        while cur_t + 1e-9 < target_dt:
            if external_force is not None:
                data.xfrc_applied[bid, :3] = external_force
            mujoco.mj_step(model, data)
            cur_t += dt
        preds.append(data.xpos[bid].copy())
    return np.asarray(preds, dtype=np.float64)


def run_video_sysid(
    scene_state: dict[str, Any],
    entity_id: str,
    observed_trajectory: list[dict[str, Any]],
    *,
    max_iter: int = 24,
) -> dict[str, Any]:
    """Tune (friction, contactTime, mass_scale) so MuJoCo rollout matches observed_trajectory.

    observed_trajectory: [{"t_s": 0.0, "pos": [x, y, z]}, ...] (>= 2 points).
    """
    if len(observed_trajectory) < 2:
        raise ValueError("observed_trajectory requires at least 2 timestamped 3D points")

    times = [float(p["t_s"]) for p in observed_trajectory]
    obs_pts = np.asarray([p["pos"] for p in observed_trajectory], dtype=np.float64)

    # Estimate initial velocity from first two frames
    dt0 = max(times[1] - times[0], 1e-3)
    v0 = ((obs_pts[1] - obs_pts[0]) / dt0).tolist()

    # Align entity initial XY to observed start point while keeping z_anchor
    base_scene = copy.deepcopy(scene_state)
    base_friction = 0.5
    base_contact_time = 0.01
    for ent in base_scene.get("entities", []):
        if ent.get("id") == entity_id:
            ent["pose"]["value"]["p"][0] = float(obs_pts[0][0])
            ent["pose"]["value"]["p"][1] = float(obs_pts[0][1])
            mat = ent["body"]["links"][0].get("material", {}).get("value", {})
            base_friction = float(mat.get("friction", 0.5))
            base_contact_time = float(mat.get("contactTime", 0.01))
            break

    # Baseline rollout error
    pred0 = _rollout_trajectory(base_scene, entity_id, times, v0)
    before_rmse = float(np.sqrt(np.mean(np.sum((pred0 - obs_pts) ** 2, axis=1))))

    eval_count = 0
    best = {"loss": before_rmse, "params": [base_friction, base_contact_time, 1.0]}

    def objective(x: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        fric = float(np.clip(x[0], 0.05, 1.8))
        ctime = float(np.clip(x[1], 0.004, 0.05))
        mscale = float(np.clip(x[2], 0.25, 4.0))
        patched = _patch_entity_physics(base_scene, entity_id, friction=fric, contact_time=ctime, mass_scale=mscale)
        try:
            pred = _rollout_trajectory(patched, entity_id, times, v0)
            rmse = float(np.sqrt(np.mean(np.sum((pred - obs_pts) ** 2, axis=1))))
        except Exception:
            return 10.0
        if rmse < best["loss"]:
            best["loss"] = rmse
            best["params"] = [fric, ctime, mscale]
        return rmse

    x0 = np.array([base_friction, base_contact_time, 1.0], dtype=np.float64)
    minimize(objective, x0, method="Nelder-Mead", options={"maxiter": int(max_iter), "xatol": 1e-3, "fatol": 1e-4})

    bf, bc, bm = best["params"]
    tuned_scene = _patch_entity_physics(base_scene, entity_id, friction=bf, contact_time=bc, mass_scale=bm)
    after_rmse = best["loss"]
    improv = ((before_rmse - after_rmse) / max(before_rmse, 1e-9)) * 100.0
    return {
        "entity_id": entity_id,
        "evals": eval_count,
        "initial_linvel_m_s": [round(v, 4) for v in v0],
        "before_rmse_m": round(before_rmse, 5),
        "after_rmse_m": round(after_rmse, 5),
        "improvement_pct": round(improv, 2),
        "initial_params": {"friction": round(base_friction, 4), "contactTime": round(base_contact_time, 4), "mass_scale": 1.0},
        "tuned_params": {"friction": round(bf, 4), "contactTime": round(bc, 4), "mass_scale": round(bm, 4)},
        "tuned_scene_state": tuned_scene,
    }
