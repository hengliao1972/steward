# Steward on SimplerEnv

English | [中文](README.zh.md)

`simplerenv_port.py` translates Steward HTTP requests into official SimplerEnv observations and actions for one episode. The task key selects Google Robot or WidowX. The table below describes Google Robot.

SimplerEnv uses SAPIEN 2 and retains its own overlay path. The port rejects `STEWARD_BENCH_RENDERER=t4` because its renderer does not implement the fused T4 shader.

| Port endpoint | Benchmark side |
|---|---|
| `/identity` | the real robot: generated profile `simplerenv-google-robot` |
| `/sensors`, `/sensors/rgbd`, `/camera/rgb` | the official observation (`obs_mode="rgbd"`): `overhead_camera` RGB with SimplerEnv's real-image overlay, and its depth; no camera is added |
| `/sensors/kinematics` | joint encoders; reference camera `overhead_camera` (the profile's first and only camera) |
| `/command` | the official action of the evaluator's control mode (end-effector delta pose + gripper delta target), one `env.step` per control period (3 Hz); a base command that only turns the heading turns the plane of the planar-arm targets (the root stays fixed); a base translation and anything else get HTTP 400; a gripper command returns when the fingers have stopped (at most 6 control steps, counted) |
| `/clock/wait` | whole `env.step` calls; HTTP 409 after `max_episode_steps` (80). `SX_STEP_COUNT=motion` (default `all`) counts only the steps in which the robot is commanded to move; results under it are marked `official_comparable: false` |
| evaluator channel | The last step's `info["success"]`. The CI profile stops on the first successful step. |

`../ADAPTER_AUDIT.md` lists each translation and the Steward-side gaps.

## What is official and what is the adapter

| Part | Source (SimplerEnv tree: SimplerEnv main, ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`) |
|---|---|
| Env build and reset | `simpler_env/evaluation/maniskill2_evaluator.py` (`build_maniskill2_env(..., obs_mode="rgbd", camera_cfgs={"add_segmentation": True}, rgb_overlay_path)`, `env.reset(options=...)`) |
| Control mode, frequencies | `simpler_env/utils/env/env_builder.py` `get_robot_control_mode`; `--control-freq 3 --sim-freq 513 --max-episode-steps 80` |
| `coke_h` / `coke_v` / `coke_s` | `scripts/rt1_pick_coke_can_visual_matching.sh`: `GraspSingleOpenedCokeCanInScene-v0`, scene `google_pick_coke_can_1_v4`, overlay `google_coke_can_real_eval_1.png`, robot 0.35 / 0.20, yaw 0, object x -0.35..-0.12 (5) x y -0.02..0.42 (5), `lr_switch` / `laid_vertically` / `upright`, 4 urdf versions: 100 episodes each |
| `move_near` | `scripts/rt1_move_near_visual_matching.sh`: `MoveNearGoogleBakedTexInScene-v0`, overlay `google_move_near_real_eval_1.png`, robot 0.35 / 0.21, yaw -0.09, episodes 0..59, 4 urdf versions: 240 episodes |
| Success | The reference evaluator checks the last `env.step` at policy termination or truncation. CI uses the first successful control step instead. |
| Body numbers | `steward/embodiments/generated/simplerenv-google-robot.yaml` |
| Action | the evaluator's control mode `arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner` |

WidowX uses the `simplerenv-widowx` profile and `3rd_view_camera` at 5 Hz. The spoon, carrot and cube tasks allow 60 steps each. The eggplant task allows 120. Each task accepts `--idx` from 0 through 23. Drawer tasks require a ray-traced shader and remain unsupported.

For both arms, `/sensors/proprioception` returns the measured tool center point in the robot base frame as a 4×4 matrix in `tcp` and a position and quaternion in `tcpInBase`. The `tcp` field of `/command` accepts an absolute pose matrix or a `move_tcp_delta` command in that frame. An invalid matrix returns HTTP 400 and leaves the previous target unchanged.

The robot port returns robot-side data only. Success goes to `$STEWARD_EVAL_FD` when set. Otherwise the port writes it to `<out>/eval.json` only at the configured endpoint or on SIGTERM.

## Run

```sh
python simplerenv_port.py --key coke_h --idx 12 --port 20961 --out runs/coke_h_12
python simplerenv_port.py --key widowx_stack_cube --idx 0 --port 20962 --out runs/widowx_stack_cube_0
```

| Variable | Default | Meaning |
|---|---|---|
| `STEWARD_BODY` | inferred from task | profile id |
| `STEWARD_PROFILE_DIR` | found above this file | directory with `<id>.yaml` |
| `STEWARD_EVAL_FD` | unset | evaluator pipe |
| `SIMPLER_OVERLAY_DIR` | `<ManiSkill2_real2sim ASSET_DIR>/real_inpainting` | official overlay images |
| `SX_FRAME_DT` | `0.25` | sim seconds between evaluation frames; `0` off |
| `SX_STOP_ON_SUCCESS` | `0` | Set to `1` for the Google Robot CI rule with `SX_STEP_COUNT=all`. The first successful step from 1 through 80 ends the episode, including during a multi-step wait. These runs set `official_comparable=false`. |
| `VK_ICD_FILENAMES` | system | Vulkan driver: NVIDIA ICD (GPU) or Mesa lavapipe ICD (CPU, NPU host) |

## Backends

| Host | Renderer |
|---|---|
| NVIDIA GPU | native SAPIEN 2, NVIDIA Vulkan ICD |
| CPU only, NPU host (x86_64, aarch64) | native SAPIEN 2, Mesa lavapipe |
| NPU host, `STEWARD_BENCH_RENDERER=npu_tex` | the repository's NPU renderer on the live scene (`npu_renderer/`) |
| Google Robot, explicit T3 (`tex_lit`) | Textured NPU rendering with lighting. Native Vulkan is still required at scene setup. |

`npu_tex` draws the same official cameras, unlit, so scores taken with it are reported separately from
native-renderer scores.

For a pinned Google Robot T3 run, set `STEWARD_BENCH_RENDERER=tex_lit`, `STEWARD_RENDER_PIPELINE=t3`, `STEWARD_RENDER_REQUESTED=t3` and the physical `NPU_DEVICE` in `DriverConfig.port_env`. The port checks every camera worker and reports the 640×512 overhead view in `renderer_runtime`. Its `captures` count includes observations served from the scene cache. T3 scores have `official_comparable=false` under either stopping rule.

See `MEASURED.md` for native and unlit connection checks and `setup.md` for installation.
