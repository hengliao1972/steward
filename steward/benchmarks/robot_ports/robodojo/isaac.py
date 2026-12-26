"""Native RoboDojo environment driver. Imported only by the single-scene Isaac process."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def configuration(source, task, seed):
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_randomization, process_config

    folder = source / "env_cfg"
    settings = load_yaml(folder / "arx_x5.yml")
    settings.update(task_name=task, num_envs=1, device_id=0, eval_batch=False, policy_name="Steward",
                    additional_info="", seed=seed, physx_monitor_enabled=False, eval_num=1)
    parts = {k: load_yaml(folder / k / (settings["config"][k]+".yml"))
             for k in ("sim", "camera", "scene", "robot")}
    task_cfg = load_yaml(source / "task/RoboDojo/config" / (task+".yml"))
    cfg = OmegaConf.create(dict(parts, task_env=task_cfg, eval_cfg=settings,
                                deploy_cfg=dict(policy_name="Steward", port=0, host="localhost")))
    cfg.sim.scene.num_envs = 1
    cfg, _ = process_config(process_randomization(cfg), task_name=task)
    cfg.sim.seed = [0]
    cfg.camera.default_frequency = cfg.eval_cfg.observation.collect_freq
    cfg.eval_cfg.observation.vision.update(depth=True, intrinsic_matrix=True, extrinsic_matrix=True)
    for params in cfg.camera.annotator.values():
        params.distance_to_image_plane_capture = dict(type="distance_to_image_plane", device="cpu")
    return cfg


class LocalPolicy:
    """The HTTP port supplies the actions. Only the upstream reset notification is expected."""
    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise RuntimeError(f"Unexpected policy request {func_name}")


class Isaac:
    renderer = "isaac-rtx"
    official = True

    def __init__(self, source, task, seed, layout, out):
        if not source:
            raise ValueError("Register a complete RoboDojo checkout with install.py --source")
        source = source.resolve(strict=True)
        if not (source / "task/RoboDojo/tasks" / (task+".py")).is_file():
            raise ValueError(f"Unknown RoboDojo task {task}")
        sys.path[:0] = [str(source), str(source / "XPolicyLab")]
        os.chdir(out)
        from isaaclab.app import AppLauncher
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args(["--headless", "--enable_cameras"])
        args.video = True
        add_zero_delay_kit_args(args)
        self.app = AppLauncher(args).app
        self.env = None
        try:
            from src.eval_client import eval_env
            cfg = configuration(source, task, seed)
            with patch.object(eval_env, "WsModelClient", LocalPolicy):
                self.env = env = eval_env.create_eval_env(cfg, self.app)
            slots = [k for k, v in env.seed_manager.seed_info.items()
                     if Path(v["scene_layout"]).resolve() == layout]
            if len(slots) != 1:
                raise ValueError("Expected the registered layout under the checkout's Assets directory")
            env.reset(seed=slots)
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
            if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
                env.query_support_arm_traj(env_idx=0)
            self.limit = int(env.step_lim)
            self.refresh()
        except Exception:
            self.close()
            raise

    def refresh(self):
        env = self.env
        if env.unstable_envs:
            raise RuntimeError("Unstable RoboDojo scene, discard episode")
        env.obs_manager.render_for_capture()
        obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
        self.instruction = obs["instruction"]
        self.views = obs["vision"]
        self.joints = {}
        manager = env.robot_manager
        for robot in manager.robot_list:
            if robot.type != "target":
                continue
            side = {"left_arm": "L", "right_arm": "R"}[robot.arm_name]
            arm = obs["state"][robot.arm_name+"_joint_state"]
            fingers = manager.get_end_effector_real_val(robot)[0]
            values = np.concatenate([arm, fingers])
            if len(arm) != 6 or values.shape != (8,) or not np.isfinite(values).all():
                raise ValueError("Invalid X5 encoders")
            self.joints.update({f"{side}_joint{i}": float(q) for i, q in enumerate(values, 1)})
        if len(self.joints) != 16:
            raise ValueError("Expected two X5 arms")
        self.steps = int(env.take_action_cnt[0])
        self.done = bool(env.end_flag[0])
        # Upstream initializes success to True before the first terminal reward check.
        self.success = bool(self.done and self.steps and env.success[0])

    def state(self):
        return self.joints.copy()

    def camera(self, name):
        return np.asarray(self.views[name]["extrinsic_matrix"]) @ np.diag([1, -1, -1, 1])

    def capture(self, name, spec):
        view = self.views[name]
        color = np.asarray(view["color"])
        depth = np.asarray(view["depth"])
        if (depth.shape != (spec["height"], spec["width"]) or color.shape != (*depth.shape, 3)
                or color.dtype != np.uint8 or not np.allclose(spec["K"], view["intrinsic_matrix"])):
            raise ValueError(f"Unexpected camera dimensions or calibration for {name}")
        valid = np.isfinite(depth) & (depth > 0) & (depth < 65.535)
        return color, np.rint(np.where(valid, depth, 0.) * 1000).astype(np.uint16)

    def step(self, action):
        self.env.take_action(action)
        self.refresh()

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        finally:
            self.app.close()
