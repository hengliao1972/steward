"""Unified cross-machine RoboTwin 2.0 (SAPIEN 3 / PhysX 5) simulation & rendering benchmark.

Runs identically on NVIDIA GPU (Vulkan Raster / Ray Tracing) and Ascend NPU
(CPU Lavapipe / NPU T2 ``npu_tex`` / NPU T3 ``tex_lit``), reporting a 7-stage
latency breakdown, multi-process throughput scaling, and deterministic visual +
physics parity snapshots.

For paired runs use native (raster), t2, t3 (pre-fusion) or t4 (strict Ascend C).
These four modes disable shadows. The legacy tex_lit mode still auto-selects its shader.

Usage:
    python steward/npu/benchmarks/robotwin_bench.py \\
        --robotwin-root /path/to/RoboTwin \\
        --renderer native_raster \\
        --tasks place_empty_cup handover_block blocks_ranking_rgb \\
        --warmup 5 --steps 30 --out /tmp/bench_gpu_raster.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

# Ensure sibling Steward robot_ports and benchmark helpers are importable without mutating installed packages.
_BENCH_DIR = Path(__file__).resolve().parent
_REPO_STEWARD = Path(__file__).resolve().parents[2]
_ROBOT_PORTS = _REPO_STEWARD / "benchmarks" / "robot_ports"
for _p in (_BENCH_DIR, _ROBOT_PORTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _concurrency import (  # noqa: E402
    DEFAULT_BARRIER_TIMEOUT_S,
    DEFAULT_ERROR_GRACE_S,
    DEFAULT_WORKER_TIMEOUT_S,
    _is_broken_barrier_error,
    run_concurrent_workers as _run_concurrent_workers_impl,
    run_worker_entry,
)


def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(float(x) for x in samples_ms)
    n = len(ordered)
    p90_idx = min(n - 1, int(math.ceil(0.90 * n)) - 1)
    return {
        "count": n,
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p90_ms": round(ordered[p90_idx], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _configure_sapien_shader(renderer: str, cpu_shadows: bool = True) -> str:
    """Configure SAPIEN 3 shader mode before scene creation (idempotent across tasks)."""
    import sapien

    if renderer == "native_rt":
        return "native_rt"
    if renderer in ("native_raster", "npu_tex", "tex_lit", "t3_pre93", "t4"):
        if not getattr(sapien.render, "_bench_shader_patched", False):
            sapien.render.set_camera_shader_dir("default")
            if hasattr(sapien.render, "set_viewer_shader_dir"):
                sapien.render.set_viewer_shader_dir("default")
            for fn_name in (
                "set_camera_shader_dir",
                "set_viewer_shader_dir",
                "set_ray_tracing_samples_per_pixel",
                "set_ray_tracing_path_depth",
                "set_ray_tracing_denoiser",
            ):
                if hasattr(sapien.render, fn_name):
                    setattr(sapien.render, fn_name, lambda *_a, **_k: None)
            setattr(sapien.render, "_bench_shader_patched", True)
        if renderer == "native_raster" and not cpu_shadows and not getattr(sapien.Scene, "_bench_noshadow_patched", False):
            for lname in ("add_directional_light", "add_point_light"):
                orig = getattr(sapien.Scene, lname)

                def _no_shadow(self, *a, _orig=orig, **k):
                    k["shadow"] = False
                    return _orig(self, *a, **k)

                setattr(sapien.Scene, lname, _no_shadow)
            setattr(sapien.Scene, "_bench_noshadow_patched", True)
            return "native_raster(default,no_shadow)"
        return "native_raster(default)" if renderer == "native_raster" else f"{renderer}(host_default_shader)"
    raise ValueError(f"Unsupported renderer mode: {renderer!r}")


def _depth_to_meters(depth: np.ndarray, *, renderer: str | None = None, unit: str | None = None) -> np.ndarray:
    """Normalize depth array to meters using explicit backend/unit (never scene-depth heuristics)."""
    arr = np.asarray(depth, dtype=np.float32)
    if arr.size == 0:
        return arr
    if unit is None:
        if renderer is None:
            raise ValueError("Specify explicit depth unit ('m' or 'mm') or renderer name")
        unit = "mm" if str(renderer).startswith("native_") else "m"
    if unit == "mm":
        return (arr * np.float32(0.001)).astype(np.float32, copy=False)
    if unit == "m":
        return arr
    raise ValueError(f"Unsupported depth unit: {unit!r}")


def _deterministic_action(base_qpos: np.ndarray, step_idx: int) -> np.ndarray:
    """Small smooth sinusoidal delta around initial joint state for deterministic cross-machine comparison."""
    q = np.array(base_qpos, dtype=np.float64, copy=True)
    phase = 2.0 * math.pi * (step_idx + 1) / 40.0
    # Left arm (0..5), left gripper (6), right arm (7..12), right gripper (13)
    if q.size >= 14:
        q[0] += 0.08 * math.sin(phase)
        q[1] += 0.05 * math.sin(phase)
        q[7] -= 0.08 * math.sin(phase)
        q[8] += 0.05 * math.sin(phase)
    return q


def _capture_host_state(env) -> dict[str, Any]:
    r = env.robot
    left_q = [float(x) for x in r.get_left_arm_real_jointState()]
    right_q = [float(x) for x in r.get_right_arm_real_jointState()]
    endpose = {
        "left": [float(x) for x in env.get_arm_pose("left")],
        "right": [float(x) for x in env.get_arm_pose("right")],
    }
    actors = {}
    for ent in env.scene.entities:
        p = ent.pose
        key = f"{int(ent.per_scene_id)}:{ent.name}"
        actors[key] = [float(v) for v in p.p] + [float(v) for v in p.q]
    return {"left_q": left_q, "right_q": right_q, "endpose": endpose, "actor_count": len(actors), "actors": actors}


def _collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "npu_device": os.environ.get("NPU_DEVICE"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import sapien
        info["sapien_version"] = getattr(sapien, "__version__", "unknown")
    except Exception:
        pass
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def run_single_task(
    *,
    robotwin_root: str,
    task_name: str,
    renderer: str,
    seed: int = 100000,
    task_config: str = "demo_clean",
    cameras: tuple[str, ...] = ("head_camera", "left_camera", "right_camera"),
    warmup: int = 5,
    steps: int = 30,
    physics_steps: int = 50,
    action_steps: int = 10,
    cpu_shadows: bool = True,
    skip_update_render: bool = False,
    snapshot_dir: Path | str | None = None,
    workdir: str | None = None,
    camera_type: str | None = None,
    barrier: Any = None,
    barrier_timeout_s: float = DEFAULT_BARRIER_TIMEOUT_S,
) -> dict[str, Any]:
    import robotwin_port as rtp

    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    if physics_steps < 0:
        raise ValueError(f"physics_steps must be >= 0, got {physics_steps}")
    if action_steps < 0:
        raise ValueError(f"action_steps must be >= 0, got {action_steps}")

    # Resolve all user paths BEFORE chdir(robotwin_root)
    robotwin_root_abs = str(Path(robotwin_root).resolve())
    snapshot_dir_abs = Path(snapshot_dir).resolve() if snapshot_dir is not None else None
    workdir_abs = str(Path(workdir).resolve()) if workdir else None

    shader_note = _configure_sapien_shader(renderer, cpu_shadows=cpu_shadows)
    planner_note = rtp._install_expert_planner_stub(robotwin_root_abs)

    cwd = os.getcwd()
    os.chdir(robotwin_root_abs)
    cam_backend = None
    env = None
    try:
        args = rtp._load_task_args(task_name, task_config)
        if camera_type:
            import yaml
            from envs import CONFIGS_PATH
            with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
                cam_cfg = yaml.safe_load(f)
            if camera_type not in cam_cfg:
                raise ValueError(f"Unknown camera_type {camera_type!r}; choices={sorted(cam_cfg)}")
            args["camera"]["head_camera_type"] = camera_type
            args["camera"]["wrist_camera_type"] = camera_type
            args["head_camera_h"] = cam_cfg[camera_type]["h"]
            args["head_camera_w"] = cam_cfg[camera_type]["w"]

        t_setup0 = time.perf_counter()
        env = rtp._new_task(task_name)
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        setup_scene_s = time.perf_counter() - t_setup0

        # Ensure workdir exists for sidecar exports
        run_work = Path(workdir_abs or os.environ.get("SAPIEN3_NPU_RENDER_WORK") or "/tmp") / f"rtbench_{task_name}_{renderer}_{os.getpid()}"
        run_work.mkdir(parents=True, exist_ok=True)

        # Initialize camera backend
        t_ren0 = time.perf_counter()
        if renderer in ("native_rt", "native_raster"):
            cam_backend = rtp.OfficialCameras(env, list(cameras))
            # Warm one capture inside init timing to include shader compilation
            _ = cam_backend.capture()
        elif renderer in ("npu_tex", "tex_lit", "t3_pre93", "t4"):
            cam_backend = rtp.Sapien3Cameras(env, list(cameras), task_name, f"s{seed}", str(run_work), mode=renderer)
            if renderer in ("tex_lit", "t4"):
                cam_backend._r.shadows = cpu_shadows
        else:
            raise ValueError(f"Unsupported renderer: {renderer}")
        renderer_init_s = time.perf_counter() - t_ren0

        # Record initial pose/state & camera specs
        cam_specs = {
            cid: {"width": int(s["width"]), "height": int(s["height"])}
            for cid, s in cam_backend.specs.items()
        }
        base_qpos = np.array(
            env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(),
            dtype=np.float64,
        )
        init_state = _capture_host_state(env)

        # Snapshot frame 0 (before physics stepping) for strict pixel-level visual parity across machines
        def _capture_timed() -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float, float]:
            t0 = time.perf_counter()
            if not skip_update_render:
                env._update_render()
            t1 = time.perf_counter()
            if renderer in ("native_rt", "native_raster"):
                env.cameras.update_picture()
                rgb = env.cameras.get_rgb()
                depth = env.cameras.get_depth()
                frames = {
                    cid: (
                        np.ascontiguousarray(rgb[cid]["rgb"], dtype=np.uint8),
                        _depth_to_meters(depth[cid]["depth"], renderer=renderer),
                    )
                    for cid in cameras
                }
            else:
                views = {}
                for cid in cameras:
                    s = cam_backend.specs[cid]
                    K = s["K"]
                    views[cid] = {
                        "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
                        "Twc": cam_backend.pose_cv(cid),
                        "H": s["height"],
                        "W": s["width"],
                        "near": float(getattr(cam_backend.comps[cid], "near", 0.01)),
                    }
                res = cam_backend._r.render_views(views)
                frames = {
                    cid: (
                        np.ascontiguousarray(res[cid][0], dtype=np.uint8),
                        _depth_to_meters(res[cid][1], renderer=renderer),
                    )
                    for cid in cameras
                }
            t2 = time.perf_counter()
            return frames, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        # Warmup captures (respect --warmup 0 while still capturing frame0 when snapshots are requested)
        snap0 = None
        for w_i in range(warmup):
            fr, _, _ = _capture_timed()
            if w_i == 0:
                snap0 = fr
        if snap0 is None and snapshot_dir_abs is not None:
            snap0, _, _ = _capture_timed()

        if barrier is not None:
            barrier.wait(timeout=float(barrier_timeout_s))

        # Stage A: Pure physics step timing (env.scene.step())
        phys_ms: list[float] = []
        for _ in range(physics_steps):
            t0 = time.perf_counter()
            env.scene.step()
            phys_ms.append((time.perf_counter() - t0) * 1000.0)

        if barrier is not None:
            barrier.wait(timeout=float(barrier_timeout_s))

        # Stage B: Pure rendering + update_render timing across measured frames (with 1 physics step between frames)
        upd_ms: list[float] = []
        cap_ms: list[float] = []
        obs_ms: list[float] = []
        snap_last = None
        stage_b_start_s = time.perf_counter()
        for s_i in range(steps):
            env.scene.step()
            fr, u_ms, c_ms = _capture_timed()
            upd_ms.append(u_ms)
            cap_ms.append(c_ms)
            obs_ms.append(u_ms + c_ms)
            if s_i == steps - 1:
                snap_last = fr
        stage_b_end_s = time.perf_counter()
        stage_b_wall_s = stage_b_end_s - stage_b_start_s

        # Stage C: Deterministic take_action (mplib TOPP + physics substeps) timing
        act_ms: list[float] = []
        act_substeps: list[int] = []
        orig_step = env.scene.step
        step_counter = [0]

        def _counted_step():
            step_counter[0] += 1
            orig_step()

        env.scene.step = _counted_step
        for a_i in range(action_steps):
            target_q = _deterministic_action(base_qpos, a_i)
            before_steps = step_counter[0]
            t0 = time.perf_counter()
            env.take_action(target_q, action_type="qpos")
            act_ms.append((time.perf_counter() - t0) * 1000.0)
            act_substeps.append(step_counter[0] - before_steps)
        env.scene.step = orig_step
        final_state = _capture_host_state(env)
        # Capture post-action moving-robot snapshot so frame_last verifies dynamic visual/depth parity!
        if snapshot_dir_abs is not None and action_steps > 0:
            snap_last, _, _ = _capture_timed()

        # Save deterministic snapshots if requested
        saved_snap_path = None
        if snapshot_dir_abs is not None and snap0 is not None:
            t_dir = snapshot_dir_abs / task_name / renderer
            t_dir.mkdir(parents=True, exist_ok=True)
            for tag, fr in (("frame0", snap0), ("frame_last", snap_last)):
                if fr is None:
                    continue
                for cid, (rgb_u8, dep_m) in fr.items():
                    np.save(t_dir / f"{tag}_{cid}_rgb.npy", rgb_u8)
                    np.save(t_dir / f"{tag}_{cid}_depth_m.npy", dep_m)
            (t_dir / "physics_state.json").write_text(
                json.dumps(
                    {
                        "init": init_state,
                        "final": final_state,
                        "task": task_name,
                        "task_config": task_config,
                        "seed": seed,
                        "cameras": cam_specs,
                        "camera_type": camera_type,
                        "physics_steps": physics_steps,
                        "steps": steps,
                        "action_steps": action_steps,
                        "depth_unit": "m",
                        "source_depth_unit": "mm" if renderer.startswith("native_") else "m",
                        "invalid_depth_encoding": "<= 0.01 or non-finite",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            saved_snap_path = str(t_dir)

        obs_summary = summarize_ms(obs_ms)
        cap_summary = summarize_ms(cap_ms)
        fps_obs = round(1000.0 / obs_summary["median_ms"], 2) if obs_summary["median_ms"] > 0 else 0.0
        fps_cap = round(1000.0 / cap_summary["median_ms"], 2) if cap_summary["median_ms"] > 0 else 0.0

        runtime_info = cam_backend.info.get("runtime") if isinstance(cam_backend.info, dict) else None
        runtime_dict = runtime_info if isinstance(runtime_info, dict) else {}
        using_ascendc = runtime_dict.get("using_ascendc") if renderer in ("npu_tex", "tex_lit", "t3_pre93", "t4") else False
        shadows_requested = bool(cpu_shadows)
        if renderer == "native_rt":
            shadows_active = True
        elif renderer == "native_raster":
            shadows_active = shadows_requested
        elif renderer == "npu_tex":
            shadows_active = False
        elif "shadows_active" in runtime_dict:
            shadows_active = bool(runtime_dict["shadows_active"])
        else:
            shadows_active = bool(getattr(getattr(cam_backend, "_r", None), "shadows", False))

        return {
            "task": task_name,
            "seed": seed,
            "renderer": renderer,
            "shader_note": shader_note,
            "planner_note": planner_note,
            "skip_update_render": skip_update_render,
            "shadows_requested": shadows_requested,
            "shadows_active": shadows_active,
            "using_ascendc": using_ascendc,
            "runtime": runtime_dict,
            "cameras": cam_specs,
            "scene_info": {
                "entities": cam_backend.info.get("entities") if isinstance(cam_backend.info, dict) else None,
                "tris": cam_backend.info.get("tris") if isinstance(cam_backend.info, dict) else None,
                "textures": cam_backend.info.get("textures") if isinstance(cam_backend.info, dict) else None,
                "timestep_s": float(env.scene.get_timestep()),
            },
            "setup_scene_s": round(setup_scene_s, 3),
            "renderer_init_s": round(renderer_init_s, 3),
            "physics_step": summarize_ms(phys_ms),
            "update_render": summarize_ms(upd_ms),
            "render_capture": cap_summary,
            "total_obs": obs_summary,
            "obs_ms": [round(float(x), 4) for x in obs_ms],
            "stage_b_start_s": stage_b_start_s,
            "stage_b_end_s": stage_b_end_s,
            "stage_b_wall_s": round(stage_b_wall_s, 4),
            "take_action": {
                **summarize_ms(act_ms),
                "mean_sim_substeps": round(statistics.fmean(act_substeps), 1) if act_substeps else 0.0,
            },
            "obs_fps_median": fps_obs,
            "render_fps_median": fps_cap,
            "snapshot_dir": saved_snap_path,
        }
    finally:
        if cam_backend is not None:
            try:
                cam_backend.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close_env()
            except Exception:
                pass
        os.chdir(cwd)


def _worker_concurrency_entry(kwargs: dict[str, Any]) -> dict[str, Any]:
    if kwargs.get("card") is not None:
        os.environ["NPU_DEVICE"] = str(kwargs["card"])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(kwargs["card"])
    kwargs_clean = {k: v for k, v in kwargs.items() if k != "card"}
    return run_single_task(**kwargs_clean)


def _proc_target(idx: int, job_kw: dict[str, Any], bar: Any, q: Any) -> None:
    run_worker_entry(idx, job_kw, bar, q, _worker_concurrency_entry)


def run_concurrent_workers(
    jobs: list[dict[str, Any]],
    *,
    barrier_timeout_s: float = DEFAULT_BARRIER_TIMEOUT_S,
    worker_timeout_s: float = DEFAULT_WORKER_TIMEOUT_S,
    error_grace_s: float = DEFAULT_ERROR_GRACE_S,
    target_fn: Callable[[int, dict[str, Any], Any, Any], None] = _proc_target,
) -> list[dict[str, Any]]:
    return _run_concurrent_workers_impl(
        jobs,
        barrier_timeout_s=barrier_timeout_s,
        worker_timeout_s=worker_timeout_s,
        error_grace_s=error_grace_s,
        target_fn=target_fn,
    )


def summarize_concurrency(
    results: list[dict[str, Any]],
    *,
    task: str,
    cards: list[Any] | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    """Compute true per-frame lockstep p90 FPS and shared-interval aggregate throughput."""
    if not results:
        raise ValueError("Cannot summarize empty worker results")
    worker_frame_ms = np.asarray([r["obs_ms"] for r in results], dtype=np.float64)
    if worker_frame_ms.ndim != 2 or worker_frame_ms.shape[1] == 0:
        raise ValueError(f"Expected (concurrency, steps) obs_ms, got {worker_frame_ms.shape}")

    n_workers = len(results)
    frame_max_ms = np.max(worker_frame_ms, axis=0)
    lockstep_p90_ms = float(np.percentile(frame_max_ms, 90, method="inverted_cdf"))
    lockstep_fps_p90 = (n_workers * 1000.0 / lockstep_p90_ms) if lockstep_p90_ms > 0 else 0.0

    if all("stage_b_start_s" in r and "stage_b_end_s" in r for r in results):
        common_wall_s = max(float(r["stage_b_end_s"]) for r in results) - min(
            float(r["stage_b_start_s"]) for r in results
        )
    else:
        common_wall_s = max((float(r.get("stage_b_wall_s", 0.0)) for r in results), default=0.0)
    completed_frames = int(worker_frame_ms.size)
    agg_fps_wall = (completed_frames / common_wall_s) if common_wall_s > 0 else 0.0
    agg_fps_indep_mean = sum(
        1000.0 / r["total_obs"]["mean_ms"] for r in results if r["total_obs"]["mean_ms"] > 0
    )
    med_obs = statistics.median(r["total_obs"]["median_ms"] for r in results)
    mean_obs = statistics.fmean(r["total_obs"]["mean_ms"] for r in results)
    max_indep_p90 = max((r["total_obs"]["p90_ms"] for r in results), default=0.0)
    return {
        "task": task,
        "concurrency": n_workers,
        "cards": list(cards) if cards is not None else [None],
        "wall_s": round(wall_s, 2),
        "common_stage_b_wall_s": round(common_wall_s, 4),
        "completed_frames": completed_frames,
        "per_stream_obs_median_ms": round(med_obs, 3),
        "per_stream_obs_mean_ms": round(mean_obs, 3),
        "per_stream_obs_max_p90_ms": round(max_indep_p90, 3),
        "lockstep_frame_max_p90_ms": round(lockstep_p90_ms, 3),
        "aggregate_obs_fps": round(agg_fps_wall, 2),
        "aggregate_fps_wall": round(agg_fps_wall, 2),
        "aggregate_fps_independent_mean": round(agg_fps_indep_mean, 2),
        "aggregate_obs_fps_mean": round(agg_fps_indep_mean, 2),
        "lockstep_obs_fps_p90": round(lockstep_fps_p90, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-machine RoboTwin 2.0 simulation & rendering benchmark")
    parser.add_argument("--robotwin-root", required=True, help="Path to RoboTwin 2.0 checkout")
    parser.add_argument("--renderer", required=True, choices=["native", "t2", "t3", "t4", "native_rt", "native_raster", "npu_tex", "tex_lit"])
    parser.add_argument("--tasks", nargs="+", default=["place_empty_cup", "handover_block", "blocks_ranking_rgb"])
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--camera-type", default=None, help="Optional override (e.g. D435, Large_D435)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--physics-steps", type=int, default=50)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--no-shadows", action="store_true", help="Disable shadows for native_raster and tex_lit")
    parser.add_argument("--skip-update-render", action="store_true")
    parser.add_argument("--save-snapshot", default=None, help="Directory to store RGB/depth/physics parity snapshots")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of concurrent workers for throughput test")
    parser.add_argument("--cards", default=None, help="Comma-separated device indices for multi-worker concurrency")
    parser.add_argument("--barrier-timeout", type=float, default=DEFAULT_BARRIER_TIMEOUT_S)
    parser.add_argument("--worker-timeout", type=float, default=DEFAULT_WORKER_TIMEOUT_S)
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--out", required=True, help="Output JSON report path")
    args = parser.parse_args()
    requested = args.renderer
    args.renderer = {"native": "native_raster", "t2": "npu_tex", "t3": "t3_pre93"}.get(requested, requested)
    if requested in ("native", "t2", "t3", "t4"):
        args.no_shadows = True

    # Resolve user paths BEFORE any chdir(robotwin_root)
    out_p = Path(args.out).resolve()
    robotwin_root_abs = str(Path(args.robotwin_root).resolve())
    snapshot_dir_abs = Path(args.save_snapshot).resolve() if args.save_snapshot else None
    workdir_abs = str(Path(args.workdir).resolve()) if args.workdir else None

    hw = _collect_hardware_info()
    results = []
    concurrency_summary = None

    if args.concurrency <= 1:
        effective_tasks = list(args.tasks)
        effective_action_steps = int(args.action_steps)
        effective_save_snapshot = str(snapshot_dir_abs) if snapshot_dir_abs else None
        for task in args.tasks:
            t0 = time.perf_counter()
            res = run_single_task(
                robotwin_root=robotwin_root_abs,
                task_name=task,
                renderer=args.renderer,
                seed=args.seed,
                task_config=args.task_config,
                warmup=args.warmup,
                steps=args.steps,
                physics_steps=args.physics_steps,
                action_steps=args.action_steps,
                cpu_shadows=not args.no_shadows,
                skip_update_render=args.skip_update_render,
                snapshot_dir=snapshot_dir_abs,
                workdir=workdir_abs,
                camera_type=args.camera_type,
            )
            res["wall_s"] = round(time.perf_counter() - t0, 2)
            results.append(res)
            print(
                f"[{args.renderer}] {task}: setup={res['setup_scene_s']}s init={res['renderer_init_s']}s "
                f"phys={res['physics_step']['median_ms']}ms upd={res['update_render']['median_ms']}ms "
                f"cap={res['render_capture']['median_ms']}ms obs={res['total_obs']['median_ms']}ms "
                f"({res['obs_fps_median']} FPS) act={res['take_action']['median_ms']}ms",
                flush=True,
            )
    else:
        cards = [c.strip() for c in args.cards.split(",") if c.strip()] if args.cards else [None]
        task = args.tasks[0]
        effective_tasks = [task]
        effective_action_steps = 0
        effective_save_snapshot = None
        jobs = [
            {
                "robotwin_root": robotwin_root_abs,
                "task_name": task,
                "renderer": args.renderer,
                "seed": args.seed,
                "task_config": args.task_config,
                "warmup": args.warmup,
                "steps": args.steps,
                "physics_steps": args.physics_steps,
                "action_steps": 0,
                "cpu_shadows": not args.no_shadows,
                "skip_update_render": args.skip_update_render,
                "snapshot_dir": None,
                "workdir": workdir_abs,
                "camera_type": args.camera_type,
                "card": cards[i % len(cards)],
            }
            for i in range(args.concurrency)
        ]
        t0 = time.perf_counter()
        results = run_concurrent_workers(
            jobs,
            barrier_timeout_s=args.barrier_timeout,
            worker_timeout_s=args.worker_timeout,
        )
        wall = time.perf_counter() - t0
        concurrency_summary = summarize_concurrency(results, task=task, cards=cards, wall_s=wall)
        print(
            f"[{args.renderer}] concurrency={args.concurrency} task={task}: "
            f"per_stream_med={concurrency_summary['per_stream_obs_median_ms']:.2f}ms "
            f"mean={concurrency_summary['per_stream_obs_mean_ms']:.2f}ms "
            f"lockstep_max_p90={concurrency_summary['lockstep_frame_max_p90_ms']:.2f}ms "
            f"agg_wall_fps={concurrency_summary['aggregate_fps_wall']:.2f} "
            f"(indep_mean={concurrency_summary['aggregate_fps_independent_mean']:.2f}, "
            f"lockstep_p90={concurrency_summary['lockstep_obs_fps_p90']:.2f})",
            flush=True,
        )

    payload = {
        "benchmark": "robotwin_2.0",
        "requested_renderer": requested,
        "renderer": args.renderer,
        "hardware": hw,
        "config": {
            "tasks": args.tasks,
            "effective_tasks": effective_tasks,
            "seed": args.seed,
            "task_config": args.task_config,
            "camera_type": args.camera_type or "default(D435)",
            "warmup": args.warmup,
            "steps": args.steps,
            "physics_steps": args.physics_steps,
            "action_steps": args.action_steps,
            "effective_action_steps": effective_action_steps,
            "effective_save_snapshot": effective_save_snapshot,
            "shadows_requested": not args.no_shadows,
            "concurrency": args.concurrency,
            "skip_update_render": args.skip_update_render,
        },
        "results": results,
        "concurrency_summary": concurrency_summary,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
