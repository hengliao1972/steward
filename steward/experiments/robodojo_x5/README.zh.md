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

## 分阶段动作指令

在运行命令中追加 `--staged` 即可使用 X5 的六条指令。修改指令目录后需重新构建 Steward DSH。默认命令沿用组合指令 `s1_hang`。两种模式使用相同的相机数据、XR 动作下发接口和 RoboDojo 终局评分。

先从已公布的方案中选择一项，调用 `s1_pick`。之后每次刷新 `ego_state`，按照 `nextOp` 复制当前 `stageArgs`，完成预测并执行一次就绪凭证。参数绑定目标、手臂、挂杆、抓取标识和阶段序号。即使观察期间没有移动，旧凭证也会失效。`nextOp` 为空时停止。

| 指令 | 作用 |
| --- | --- |
| `s1_observe` | 在不移动的情况下测量手中杯柄的开口。 |
| `s1_align` | 接近挂杆尖。选择 `coaxial` 时转腕上限为 0–8°，选择 `center_on_axis` 时上限为零。外侧对齐距离为 25–35 毫米。 |
| `s1_move` | 保持 `preserveGrasp=true`。向内穿入至杆尖内 18–25 毫米，或向外退出 12–24 毫米后重新对齐。向外退出限一次。 |
| `s1_release` | 只有阶段为 `through` 且 `releasePermitted=true` 时才补充 `allowRelease=true`。 |
| `s1_retreat` | 撤回已松开的夹爪并归位。 |

向内移动通常只下发一个连续穿入目标。可选的 `constraints` 支持 `maintain="coaxial"`、`maxLateralErrorMM`（0.5–5，默认 3）、`allowBackoff`、`allowRotation` 和 `maxRetries`（0–2）。控制器用已跟踪的孔心和实测末端位姿检查行程起止点的横偏，途中不连续测量。确认推进不足时，仅在已授权回退、还有重试次数、穿入较浅、跟踪新鲜、抓握稳定、路径间隙和剩余步数都足够时，才可重新观测、沿轴回退并重新规划。恢复期间转腕还需授权旋转、对齐转角上限大于零，且有已确认的平面观测。省略约束时不允许自动回退或转腕。向外退出时省略约束。行程完成只记录运动结果，松爪需要单独凭证。

设置 `X5_ARCHIVES` 后，分阶段回放测试会使用已存在的 `isa-02-fix/layout-05`、`isa-02/layout-21` 和 `isa-02-repeat/layout-09`。测试固定存档中的抓取方案，逐条核对指令后才读取对应的反馈，并独立保留失败动作的回执及终局得分。
