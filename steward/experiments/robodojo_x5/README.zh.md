# RoboDojo X5 抓取与穿挂联合规划

[English](README.md) | 中文

本仿真实验通过 XR-Harness 的 RoboDojo 适配器接入 Steward Ego。System 1 生成杯口抓姿，预检抬升和穿挂路径，估计相机视野，并为剩余杯子匹配不同的空闲挂杆。DeepSeek Flash 使用 low 推理档位，自主选择顺序、手臂、抓姿和挂杆。实验使用 RGB-D 观测和关节反馈。终局只由 RoboDojo 评分。

## 离线检查

使用 Python 3.12 和 XR-Harness 版本 `6865484c`。在当前目录执行以下命令。离线检查无需密钥或运行中的仿真器。

```sh
export XR_HARNESS_ROOT=/absolute/path/to/xr-harness
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHON="$PWD/.venv/bin/python"
./x5.sh test
X5_ARCHIVES=/absolute/path/to/steward-ds ./x5.sh test
```

设置 `X5_ARCHIVES` 的第二条测试命令会启用回放测试，读取 `ds08-random` 和 `spatial-01` 至 `spatial-08` 目录。这些外部存档包括相机画面、标定、规划凭证和动作日志。未提供存档时，unittest 会将回放用例标记为跳过。

## 仿真运行

安装工作区依赖并构建 Steward DSH，初始化 robot-1 的 Ego 配置，在终端中设置 `DEEPSEEK_API_KEY`。启动器使用 XR-Harness 的 `var/site.json`、本机回环端口 50059 上的专用 `spark-robodojo` 仿真器，以及上限 800 步的 `hang_mugs_random` 任务。启动器不负责启动仿真器。请选择尚未开始或已经结束的空闲回合。命令会重置该回合、开始录像并发送仿真动作。

```sh
./x5.sh run --episode "$CURRENT_EPISODE_ID" --step 0 --group 1 --seed 13 --output runs/example
```

填写当前回合 ID、步数和评测组。种子用于选择已配置组中的新布局。每次运行需要新的输出目录，保存控制器快照、校验值、决策日志和传感器数据。XR 录像留在仿真器主机。示例的终局结果保存在 `layout-13/evaluation.json`。请勿公开运行目录。

## 指令流程

启动器为子进程启用 `STEWARD_SYSTEM1_TOOLS=1`。从 `ego_state.pickOptions` 选取一项，用其 `pickTarget` 和 `arm` 调用 `s1_pick`，再用 `skill_run` 执行一次就绪凭证。重新读取状态。调用 `s1_hang` 时使用 `selected.mug`、`selected.arm` 和 `selected.hook`。控制器按实测关节复查入口，用新深度观测更新接近路径。松爪记录夹爪动作。杯子能否保持悬挂由仿真器判定。

搜索有时间和候选数量限制。预估可见的相机视角可能没有被跟踪器采纳。孔心横向偏差小也无法保证角度对齐。碰撞检查采用采样几何模型，仅适用于仿真。
