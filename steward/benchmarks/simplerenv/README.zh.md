# 在 SimplerEnv 上运行 Steward

[English](README.md) | 中文

在一次回合中，`simplerenv_port.py` 将 Steward 的 HTTP 请求转换为 SimplerEnv 的官方观测与动作。任务键决定使用 Google Robot 还是 WidowX。下表列出 Google Robot 的设置。

SimplerEnv 使用 SAPIEN 2，保留自己的图像叠加流程。由于渲染器没有实现 T4 融合着色器，端口拒绝 `STEWARD_BENCH_RENDERER=t4`。

| 端口接口 | 基准环境中的对应项 |
|---|---|
| `/identity` | 真实机器人的生成配置 `simplerenv-google-robot` |
| `/sensors`、`/sensors/rgbd`、`/camera/rgb` | 官方观测（`obs_mode="rgbd"`），包括叠加了 SimplerEnv 实景图像的 `overhead_camera` RGB 图和对应的深度图。无需额外相机 |
| `/sensors/kinematics` | 关节编码器，参考相机为 `overhead_camera`（配置中的第一台，也是唯一一台相机） |
| `/command` | 评测器控制模式下的官方动作（末端执行器位姿增量和夹爪目标增量）。每个控制周期调用一次 `env.step`（3 Hz）。仅改变朝向的底座命令会旋转平面机械臂目标所在的平面，根节点保持固定。底座平移和其他不支持的命令返回 HTTP 400。夹爪命令在夹指停止后返回，最多等待 6 个控制步，计入总步数 |
| `/clock/wait` | 只执行完整的 `env.step`，达到 `max_episode_steps`（80）后返回 HTTP 409。`SX_STEP_COUNT=motion`（默认为 `all`）只统计收到运动指令的步数，结果标为 `official_comparable: false` |
| 评测通道 | 最后一步的 `info["success"]`。CI 配置在首次成功时结束回合。 |

`../ADAPTER_AUDIT.md` 列出了每项转换和 Steward 端尚未支持的功能。

## 官方实现与适配器的分工

| 项目 | 来源（SimplerEnv 主分支，ManiSkill2_real2sim 版本 `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`） |
|---|---|
| 创建和重置环境 | `simpler_env/evaluation/maniskill2_evaluator.py`（`build_maniskill2_env(..., obs_mode="rgbd", camera_cfgs={"add_segmentation": True}, rgb_overlay_path)`、`env.reset(options=...)`） |
| 控制模式和频率 | `simpler_env/utils/env/env_builder.py` 中的 `get_robot_control_mode`，参数为 `--control-freq 3 --sim-freq 513 --max-episode-steps 80` |
| `coke_h` / `coke_v` / `coke_s` | `scripts/rt1_pick_coke_can_visual_matching.sh` 使用 `GraspSingleOpenedCokeCanInScene-v0`，场景为 `google_pick_coke_can_1_v4`，叠加图为 `google_coke_can_real_eval_1.png`。机器人位置为 0.35 / 0.20，偏航角为 0。物体位置在 x 轴 −0.35 至 −0.12 和 y 轴 −0.02 至 0.42 各取 5 个值并组合。三种姿态依次为 `lr_switch` / `laid_vertically` / `upright`，每种使用 4 个 URDF 版本，各运行 100 局 |
| `move_near` | `scripts/rt1_move_near_visual_matching.sh` 使用 `MoveNearGoogleBakedTexInScene-v0`，叠加图为 `google_move_near_real_eval_1.png`。机器人位置为 0.35 / 0.21，偏航角为 −0.09。回合编号为 0 至 59，使用 4 个 URDF 版本，共 240 局 |
| 成功判定 | 参考评测器在策略终止或回合被截断时检查最后一次 `env.step` 的结果。CI 采用首次成功的控制步。 |
| 机器人本体参数 | `steward/embodiments/generated/simplerenv-google-robot.yaml` |
| 动作 | 评测器的控制模式 `arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner` |

WidowX 使用 `simplerenv-widowx` 本体和 `3rd_view_camera`，控制频率为 5 Hz。勺子、胡萝卜和叠方块任务各限 60 步，茄子任务限 120 步。每个任务的 `--idx` 取 0 到 23。抽屉任务需要光线追踪着色器，当前未接入。

两种机械臂均通过 `/sensors/proprioception` 返回基座坐标系下的工具中心点位姿，`tcp` 为 4×4 矩阵，`tcpInBase` 为位置和四元数。`/command` 的 `tcp` 字段接受同一坐标系下的绝对位姿矩阵或 `move_tcp_delta` 指令。无效矩阵返回 HTTP 400，原目标保持不变。

机器人端口只返回机器人侧的数据。设置了 `$STEWARD_EVAL_FD` 时，端口向该文件描述符发送成功判定。未设置时，端口只在达到配置的终止条件或收到 SIGTERM 时把判定写入 `<out>/eval.json`。

## 运行

```sh
python simplerenv_port.py --key coke_h --idx 12 --port 20961 --out runs/coke_h_12
python simplerenv_port.py --key widowx_stack_cube --idx 0 --port 20962 --out runs/widowx_stack_cube_0
```

| 变量 | 默认值 | 含义 |
|---|---|---|
| `STEWARD_BODY` | 根据任务选择 | 配置标识 |
| `STEWARD_PROFILE_DIR` | 从此文件所在位置向上查找 | 包含 `<id>.yaml` 的目录 |
| `STEWARD_EVAL_FD` | 未设置 | 评测器管道 |
| `SIMPLER_OVERLAY_DIR` | `<ManiSkill2_real2sim ASSET_DIR>/real_inpainting` | 官方叠加图像 |
| `SX_FRAME_DT` | `0.25` | 评测帧之间的仿真秒数，设为 `0` 时关闭 |
| `SX_STOP_ON_SUCCESS` | `0` | 设为 `1` 并配合 `SX_STEP_COUNT=all` 即启用 Google Robot 的 CI 规则。在第 1 至 80 步内首次成功即结束回合，多步等待期间也适用。此类运行标为 `official_comparable=false`。 |
| `VK_ICD_FILENAMES` | 系统设置 | Vulkan 驱动，可用 NVIDIA ICD（GPU）或 Mesa lavapipe ICD（CPU、NPU 主机） |

## 渲染后端

| 主机 | 渲染器 |
|---|---|
| NVIDIA GPU | 原生 SAPIEN 2，NVIDIA Vulkan ICD |
| 纯 CPU 或 NPU 主机（x86_64、aarch64） | 原生 SAPIEN 2，Mesa lavapipe |
| NPU 主机，`STEWARD_BENCH_RENDERER=npu_tex` | 使用仓库中的 NPU 渲染器（`npu_renderer/`）渲染实时场景 |
| Google Robot，显式指定 T3（`tex_lit`） | 使用带光照和纹理的 NPU 渲染。场景初始化仍需要原生 Vulkan。 |

`npu_tex` 使用相同的官方相机，不计算光照，因此其成绩与原生渲染器的成绩分别报告。

要为 Google Robot 固定使用 T3，请在 `DriverConfig.port_env` 中设置 `STEWARD_BENCH_RENDERER=tex_lit`、`STEWARD_RENDER_PIPELINE=t3`、`STEWARD_RENDER_REQUESTED=t3`，并将 `NPU_DEVICE` 设为物理设备号。端口检查每台相机的渲染进程，并在 `renderer_runtime` 中报告 640×512 的俯视画面。`captures` 计数包含从场景缓存获取的观测。无论采用哪种终止规则，T3 成绩均标为 `official_comparable=false`。

原生渲染和无光照渲染的连接检查见 `MEASURED.md`，安装方法见 `setup.md`。
