# Bridge 与 Universal Lite 在线 Python 和三插件

[English](README.md) | 中文

本目录提供Bridge 与 Universal Lite 两种控制方式。它们使用同一批公开 Robot Port 的传感器、独立评分器和在线 Python 沙箱。常规 Steward 保留原来的默认引擎。实验脚本 `boot.sh` 默认选择 `bridge`。

| 实验 | 选择方式 | 动作与感知 |
| --- | --- | --- |
| [Bridge](hooks/bridge.py) | `STEWARD_EGO_ENGINE=bridge` | Agent 从 RGB-D 和 SAM 3 编写估计程序，通过显式路点或本轮的 `program_id` 规划。使用独立的 HTTP Bridge。 |
| [Universal Lite](../../src/steward/ego/universal_lite.py) | `STEWARD_EGO_ENGINE=universal_lite` | 保留原生感知，默认仅用显式路点、末端微调、夹爪和底盘控制。设置 `STEWARD_LITE_LEGACY_SKILLS=1` 可恢复旧版技能和提示。 |

使用同步双臂端口时，Bridge 和 Lite 每个路点只发送一条命令，请省略 `ticks`。端口自行推进仿真，Lite 跳过 RSI 计时规则，两种引擎都不会额外请求推进时钟。

## 运行一个验证任务

训练和验证仍使用固定的 v2 任务划分。经核对，v2 和 v2.1 两版场景目录中这三个基准的任务标签与训练、验证索引一致。

使用独立 Linux 副本。先按 [工具安装](TOOLS.md) 构建 DSH 并执行一次 `install_dsh.py`。按 [NPU 与 SAM](NPU.md) 准备镜像、模型、数据、虚拟环境、`profile/` 和仅本机使用的 `agentic.local.sh`。通过受信任的环境提供 `DEEPSEEK_API_KEY`。重建 DSH 后要重新运行工具安装器。

以下示例在本目录执行，假设已分配设备 0，37220 和 37221 端口可用。验证任务使用 PR #96 的 [18 个 v2 选择器](validation_cases.py)。请勿在本机配置中固定引擎变量，以免覆盖单次命令的选择。

```bash
bash boot.sh port96.py check
bash sam/serve.sh start 0
bash sam/serve.sh probe 0
STEWARD_EGO_ENGINE=bridge bash boot.sh trial.py libero 1 0 37220 bridge-lb1
STEWARD_EGO_ENGINE=universal_lite bash boot.sh trial.py libero 1 0 37220 lite-lb1
bash sam/serve.sh stop 0
```

[统一入口](trial.py) 的五个参数依次是基准名称、分集内索引、物理卡号、起始端口和本局唯一标签。单局模型时间上限为 1,800 秒，并受端口物理步数限制。每局创建独立目录。

## 运行三角色 RSI 迭代

Explorer 执行任务并在线编写 Python。Evolver 分析失败原因，提出修改。Verifier 检查修改能否解决原问题、能否迁移到其他任务。[控制器](campaign96.py) 将候选版本与固定基线配对比较，核验证据后决定是否晋升。

为控制器单独建立状态目录。两个 [工作进程](lane.py) 分别使用同一版源码的独立 Linux 副本，一个负责 `robotwin`，另一个负责 `kitchen`。以下设置只用于本批实验，不影响 Steward 的默认引擎。

| 模式 | 控制器和两个工作进程的配置 | Evolver 可修改的内容 |
| --- | --- | --- |
| Bridge | `STEWARD_EGO_ENGINE=bridge` | 任务指导、共享 Python 函数和插件组件 |
| 双向演化 Lite | 设置 `STEWARD_EGO_ENGINE=universal_lite` 和 `RSI_LITE_BIDIRECTIONAL=1`，关闭旧版技能 | Evolver 先检查能否删去某种行为或缩小其适用范围。设置 `RSI_NATIVE_CORE=1` 可纳入原生估计、规划和执行规则。 |
| Lite 研究 | 在双向演化 Lite 的基础上开启 `RSI_NATIVE_CORE=1` 和 `RSI_RESEARCH=1` | Evolver 可重放公开 RGB-D 记录、运行诊断、修改允许编辑的 Steward 源码，并在同一轮继续修改退回的草稿。 |

按 [RSI 部署与晋升说明](RSI.md) 配置工作进程和 SSH。使用 Lite 时先应用上表设置，再初始化工作进程。隔离、断点和恢复方法见 [研究模式说明](RESEARCH.md)。两个工作进程就绪后，在控制器的本目录运行 `python -B campaign96.py`。要使用公开历史记录演练，可运行 [离线研究入口](offline_lab.py)，不会派发新任务或晋升候选。

## 验收与复核

* 每局结果见 `runs/<tag>/result.json`。`official_success` 来自独立仿真端口。`success` 还要求存在有效运行证据、一次成功的带 SAM 的 Python 调用，以及 `on_estimate`、`on_plan` 和 `on_motion` 的调用记录。进程正常退出并不代表任务成功。使用自定义 NPU 渲染的实验不作为官方榜单结果。
* [在线程序](../../src/steward/ego/perception_python.py) 只能处理提供给沙箱的数据。[三插件](../../src/steward/ego/plus_bench_hooks.py) 在估计、规划和运动边界参与决策。Bridge 与 Lite 每次复用程序前撤销上一次路点和相应回执。即使新程序报错或没有给出路点，也不能继续执行旧结果。
* Bridge 和 Lite 共用 [运动实现](../../src/steward/ego/lite_port_motion.py)。`policy.json` 的 `sources` 记录该文件的 SHA-256 摘要。

## 离线检查

从仓库内的 `steward/` 子目录执行，使用已安装 Steward、RSI 与测试依赖的 Python 3.11 以上环境。测试使用模拟端口和合成记录，不启动训练、SAM 或 NPU 服务。

```bash
export STEWARD_SOURCE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
python -B -m pytest -q experiments/agentic
```

Git 只跟踪代码、提示、验证清单。请保持模型权重、数据集、登录信息、设备配置、运行日志在本地。
