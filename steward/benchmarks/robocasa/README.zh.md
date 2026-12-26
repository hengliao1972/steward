# 在 RoboCasa 中使用 Steward

[English](README.md) | 中文

`robocasa_port.py` 在单个 RoboCasa 官方回合中提供 Steward 的 HTTP 机器人端口，负责转换机器人指令和观测。场景、机器人、物理模拟、控制器、相机、任务、种子和成功判定均由 RoboCasa 提供。

| 端口接口 | 对应的基准功能 |
|---|---|
| `/identity` | 返回根据 RoboCasa 的 PandaOmron 生成的机体配置 `robocasa-panda-omron` |
| `/sensors`、`/sensors/rgbd`、`/camera/rgb` | 使用官方相机 `robot0_agentview_left`、`robot0_agentview_right`、`robot0_eye_in_hand`。通过 `create_env(..., camera_depths=True)` 启用深度图，保留默认的 128×128 分辨率和 RGB 图像 |
| `/sensors/kinematics` | 关节编码器读数，以及官方相机相对于配置中第一台相机 `robot0_agentview_left` 的位姿，使用 OpenCV 坐标轴 |
| `/command` | 转换成 RoboCasa 的 12 维动作，包括 OSC 位姿增量、夹爪、底盘速度、躯干和底盘模式。每个控制周期执行一次 `env.step`，频率为 20 Hz。无法转换的指令返回 HTTP 400 |
| `/clock/wait` | 按完整的 `env.step` 步进。到达 `get_task_horizon(task)` 规定的步数或首次成功时，按 `robocasa/utils/eval_utils.py` 的规则结束回合并返回 HTTP 409 |
| 评测通道 | 每步后调用 `env._check_success()`。在步数上限内成功一次即算整回合成功。结果写入 `$STEWARD_EVAL_FD`，未设置时写入 `<out>/eval.json`。机器人端口不提供评测结果 |

`../ADAPTER_AUDIT.md` 列出各项转换和 Steward 侧的功能缺口。

## 回合

部分 PandaOmron 任务在 `reset()` 中完成设施摆放后没有返回观测。此时端口从当前仿真状态刷新传感器以获取首帧，无需再次重置或执行动作。

在 RSI v11 的所有 PandaOmron 基准任务中，首次判定成功后，`eval.json` 的 `steps`、`success_step` 和 `sim_t` 保留判定时的数值。端口保持夹爪指令，将机械臂和底盘的控制增量置零，继续仿真 0.25 至 2 秒。连续三个控制周期内，每个物体在每个周期的位移均不超过 1 毫米、转角均不超过 0.5 度时结束等待。此过程不调用模型，也不依赖具体任务的状态字段。达到时限仍有运动时，设置 `settling_complete=false` 并保留原判定。测量出错时终止导出。

保存回合时，`metadata.json` 中的 `evaluator_steps` 为评测步数，`settling_steps` 为续录步数，`steps` 为两者之和。`trajectory.npz` 中的 `settling` 标记续录帧，`settling_motion` 每行记录一个续录周期内最大的位移和转角，单位分别为米和弧度。可用 `action[:evaluator_steps]` 提取计入评测的控制动作。

正式评测使用 `--split target`，共 50 项任务。任务列表见 `robocasa/utils/dataset_registry.py` 的 `TARGET_TASKS`，包括 atomic_seen、composite_seen、composite_unseen。RoboCasa 每项任务采样 50 个场景，不指定固定种子，可依次使用 `--seed 0..49`。

不同进程用相同的 `--seed` 仍可能得到不同的物体位置，详见 `MEASURED.md`。严格对照时，每个回合只生成一次，然后用 `--replay <run dir>` 恢复。每次运行都会按 RoboCasa 数据集格式保存 `ep_meta.json`、`model.xml` 和 `state0.npy`。`--replay` 使用 RoboCasa 的 `playback_dataset.reset_to` 流程恢复回合。在 aarch64 上录制后，用 x86_64 回放可以逐位恢复初态。

### 给 RoboCasa 的上游修复建议

`robocasa/models/fixtures/counter.py:813` 通过 `valid_geoms = list(set(valid_geoms))` 对台面几何体去重。元素类型为 `xml.etree.ElementTree.Element`，按对象标识即内存地址计算哈希。因此即便固定 `seed` 和 `PYTHONHASHSEED`，列表顺序和物体采样所用的台面区域仍可能随进程变化。保留原始顺序即可解决这个问题。

```python
valid_geoms = list(dict.fromkeys(valid_geoms))
```

在模块副本中应用此修改并加载副本后，aarch64 和 x86_64 上的 12 个进程使用种子 0 运行 `PickPlaceCounterToSink` 时摆放结果全部相同。修改前有 4 个进程的结果不同。

## 运行

```sh
MUJOCO_GL=egl python robocasa_port.py --task PickPlaceCounterToCabinet --split target --seed 0 --port 20941 --out runs/pp0
```

启动 Steward，选择机体 `robocasa-panda-omron`，连接 `http://127.0.0.1:20941`。并行运行时可传入 `--port 0`，使用启动日志里打印的实际地址。

| 变量 | 默认值 | 含义 |
|---|---|---|
| `STEWARD_BODY` | `robocasa-panda-omron` | 机体配置 ID |
| `STEWARD_PROFILE_DIR` | 从当前文件向上查找 | 包含 `<id>.yaml` 的目录 |
| `STEWARD_BENCH_RENDERER` | `native` | 可选 `native` 或 `npu_tex` |
| `STEWARD_EVAL_FD` | 未设置 | 评测管道，未设置时写入 `<out>/eval.json` |
| `RC_FRAME_DT` | `0.25` | `<out>/frames` 中官方相机评测帧之间的仿真秒数，设为 `0` 关闭 |
| `RC_STEP_COUNT` | `all` | `all` 和 RoboCasa 一样计入每次 `env.step`。`motion` 仅统计机器人受令运动的步数，排除模型思考期间的仿真步，此时结果标记为 `official_comparable: false` |
| `RC_CAMERA_SIZE` | 未设置（128） | 传给 `create_env` 的方形图像边长，决定 `camera_widths`、`camera_heights`，同时写入记录 |
| `MUJOCO_GL` | `run_smoke.sh` 使用 `egl` | `egl` 用于 GPU，`osmesa` 用于 CPU 或 NPU 主机 |

## 渲染后端

| 主机 | 渲染器 |
|---|---|
| NVIDIA GPU | 原生 MuJoCo，EGL |
| 纯 CPU（x86_64、aarch64） | 原生 MuJoCo，OSMesa |
| NPU 主机 | 主机 CPU 上的原生 MuJoCo，或在 NPU 上使用 `STEWARD_BENCH_RENDERER=npu_tex` |

`npu_tex` 只改变渲染结果。仓库的 NPU 渲染器 `steward_npu.renderer_tex` 可替代 `mujoco.Renderer`，直接从当前 `MjModel` 和 `MjData` 渲染模型自带的官方相机，输出无光照的纹理图像和深度。此时不会创建 robosuite 离屏渲染器。图像与原生结果有差异，成绩无法与官方结果直接比较。渲染器项目实测单张 NPU 在新进程中回放整个 RoboCasa 固定动作回合耗时 84.47 秒。端口使用的接口见 `RENDERER_INTERFACE.md`。

## 冒烟测试

运行 `./run_smoke.sh` 启动端口，检查 `/identity`，读取每台官方相机的 RGB 和深度。脚本通过官方动作分别发送手臂、腕部俯仰和底盘指令并确认移动，空手闭合夹爪后检查 `holding` 为假，最后检查无法转换的指令返回 HTTP 400。安装方法见 `setup.md`。
