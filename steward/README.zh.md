# Steward

[English](README.md) | 中文

`steward-bot` 的 `place` 在设置 `flip: true` 时，会先翻转持物，再释放到支撑面或地面。默认腕部转角上限允许半圈翻转，并与机器人模型声明的关节限位取交集；显式配置的更小上限仍然有效。地面旋转会从实测关节状态检查伸臂、转腕及下降路径；不可达时在执行前拒绝，不会忽略 `flip` 后仍返回放置成功。

机器人 Ego Harness 可选用 `rgbd_video_gen` 和 `NovelAnything` 两个 skill 调用远程新视角生成服务。`scripts/setup-dsh-profiles.sh`（Linux/macOS）和 `scripts/setup-dsh-profiles.ps1`（Windows）会在机器人 profile 中安装两者；Windows 上也可用 `scripts/setup-rgbd-video-gen.ps1`、`scripts/setup-novelanything.ps1` 加到已有 profile。使用方法见 [rgbd_video_gen](dsh/packages/dsh-bundle-rgbd-video-gen/README.zh.md) 和 [NovelAnything](dsh/packages/dsh-bundle-novelanything/README.zh.md)。

模型证据沿用原有 `head_camera`；连续录制按仿真时钟采样并保存机器人里程计和编码器，手爪目标由机器人自身运动学计算。快照工具使用现有头部／广角相机各自的标定，不改变两者的布局、视场或感知分工。此次集成不包含 SLARM 或新增三目相机。

可直接使用的机器人提示词、相机约定和包职责见[感知基模skill说明](docs/novel-view-generation/README.zh.md)。

Steward 是基于 DeepSeek Harness 的具身智能机器人系统。设计见仓库根目录的 [steward.md](../steward.md)，当前实现进度与运行命令见其中的「13. Implementation Progress」；Phase 1 感知如何从 RGB-D 得到几何与类别、以及泛化路线见 [13.7](../steward.md#137-phase-1-感知方法与泛化)。

Cobot 按物理夹爪分别跟踪持物。显式 `arm` 选择工作手，不会释放另一只手；`self.holdingByGripper` 列出两手的附着物，`self.holding` 表示工作手的持物。打开一个夹爪只释放该手的负载及其携带的内容物。抽屉把手跟踪仍限于一只工作手，换臂前需要释放已持有的把手。

持刀执行 `drive_screw` 时，规划使用抓取坐标系中的刀尖端点，并与 Piper IK 共用工具旋转。搜索范围由 `EsimConfig.drive_yaw_offsets`、`drive_roll_candidates` 和 `drive_max_tilt` 指定；从物理编码器检查接近、下压和逆向回撤，再沿已检查的路点执行并保留螺丝刀。可行收据表示运动学连续性通过，任务是否成功仍需独立观察螺丝。

## 快速开始

用[机器人测试场景](docs/robot-test-scenarios/README.zh.md)在仿真中分别评估感知、操作和导航。

[Steward 默认行为与可选设置](docs/opt-in-flags.md)介绍了感知与操作逻辑、螺丝板评分规则以及影响结果可比性的仿真设置。

World 通过 `GET /wca/goal` 报告下列七项任务的评分。优先采用 SFS 的目标。已知家务任务缺少目标时，Steward 在内存中补齐检查项。Merom 住宅的旧记录缺少指令和目标时，一并补齐两者。最终状态须持续 0.25 秒仿真时间。编辑世界会使本局失效。

| 场景 | 成功条件 |
| --- | --- |
| `phase0-kitchen` | 松开杯子，让它直立在桌面上。 |
| `phase0-shuttle` | 先将碗从柜顶搬到餐边柜，再交替搬杯和碗，每次放到下一处空位。第六次搬运后，杯回到餐桌，碗回到柜顶。 |
| `phase0-chores` | 按占地面积沿餐桌长轴将五件餐具排成一行，最小件可在任一端。将碗叠放到餐边柜台面上，两只杯子也直立放在台面上。对调两只抽屉中的全部物品并关好抽屉。 |
| `cobot-table` | 每次只用一个夹爪，把碗放到盘子上，用过的机械臂都回到停放姿态。 |
| `cobot-kitchen` | 将三个碗在桌上从大到小叠放，两只杯子留在桌上。 |
| `cobot-errand` | 持碗行驶到台面前，再升起升降柱，将碗直立放到台面上并松开。 |
| `merom-house` | 沿备餐桌左侧的过道直行约 1.2 米，在棕色长沙发前停稳。 |

大小顺序按物理包围盒的水平面积确定，面积相差 1% 以内的物品允许互换次序。`cobot-table` 和 `cobot-errand` 中的机械臂及升降柱检查依赖 `cobot-magic`。切换到其他机体时，这两项任务不判分。

共享的机器人 Harness 会话归属于场景中的第一个机器人；思考预览与全文读取使用该机器人的实际 ID，其他机器人不会继承此会话。

可选的[分割辅助 CPU 定位实验](docs/localization/README.zh.md)使用 RGB-D、语义掩膜和 EKF。给 `steward up` 或支持的 pytest 动作用例添加 `--localization-experiment`，可同时启用累计里程计漂移和融合定位反馈。用 `--odom-drift` 或 `--apply-localization` 可分别启用，两项默认关闭。

在本目录运行 `python -m pytest tests/test_localization_loop.py -q -s` 可执行独立的定位对照测试。三个固定种子驱动底盘沿带家具厨房的通道绕行并返回，对比零漂移与 `PerceptionConfig(odom_scale_error=0.01, odom_yaw_drift_per_m=0.005)`（平移尺度偏大 1%，每米累计 0.005 rad 航向偏差）。两组均保留默认瞬时噪声。漂移在每个仿真步按真实运动累积，本体传感器与 RGB-D 帧头共用结果，随 Episode 重置；两个漂移参数默认均为零。传感器报告的 sigma 仅涵盖瞬时噪声，不包含累计标定偏差。各 pytest 临时目录保存 `report.json` 和 `trajectory.csv`，记录误差、实际行驶距离和闭合距离。脚本化执行器路线读取里程计，同一组航点的实际行驶距离可能不同；本测试不代表自主导航、视觉配准或 SLAM，真实状态不会修正 Ego 位姿。

图案匹配在一个已记录的世界时刻复制机器人观测，再释放输入调度锁和世界时钟暂停，随后计算相关性。计算期间状态查询可以继续；关闭 HTTP 连接会在拼片或四分之一转之间取消计算，观测快照的获取仍会完成。结果保留快照时刻及当时的参考物姿态，物体移动后应重新观察。`/ego/inputs` 记录快照获取，包括之后被取消的请求，不是计算完成日志。

诊断运行中 Ego API 的拼图匹配：先摊开拼图片，让机器人观察拼图片和盒盖，停止其他模型和工具请求，然后在仓库根目录运行 `python3 steward/scripts/diagnose_match.py --api http://127.0.0.1:7420 --output /tmp/match-diagnosis.json`。脚本只用 Python 标准库，自动发现 `puzzle_piece` 和唯一的 `lid`，测量三次状态查询基线，再分别测试 15 秒匹配超时和 2 秒后主动断开。`--px 32` 提高匹配分辨率；`--reference ID` 和 `--entities ID ...` 可覆盖自动发现。脚本不移动机器人。JSON 保存响应、并发及断开后的状态查询耗时和输入应用计数；恢复失败、断开后无法确认计算已停止或匹配返回无有效候选时退出码为 2，并停止后续匹配。未观察到问题不代表已修复，HTTP 证据也不能证明 CPU 持续计算。API 地址必须是没有路径前缀的直接 HTTP 地址；每个恢复查询最多等待 `--recovery-timeout` 秒（默认 120），脚本总耗时可能超过该值。

```sh
uv sync
.venv/bin/steward demo          # 构建厨房并运行「把杯子放到桌上」，按 World State 判定成败
.venv/bin/steward up --scenario phase0-shuttle --no-dispatch-task   # 常驻运行世界与机器人，搬运交给下面的 shuttle
open http://127.0.0.1:7400/console   # 浏览器控制台：斜视主视图、相机、地图、指标、控制
.venv/bin/steward shuttle --api http://127.0.0.1:7420 --steps 6
./scripts/check.sh              # Python 测试、DSH 插件编译与测试、组合配置快照比对
.venv/bin/steward build-kitchen # 机器人模型改动后（如头部加装的广角相机）重建默认场景
```

在 **World State** 旁的 **包围盒** 列表选择物体，即可显示随物体转动的虚线包围盒。使用 **碰撞体** 可以用青色线框查看所选物体当前生效的 MuJoCo 碰撞几何。

脚本 `steward shuttle` 默认搬运六次后退出。指定 `--steps 0` 时持续搬运，按 Ctrl+C 停止。`shuttle` 任务在每次搬运前检查哪些台面已被占用。若抽屉的估计范围与柜顶物体重叠，且物体中心位于柜子或餐边柜的顶面上方、水平投影落在顶面内，任务会将该物体计入柜顶。

`chores` 任务在抽屉突出柜体大于 2 厘米且小于 5 厘米时短推一次。推后复查滑轨开度是否在 2 厘米内，使用 Phase 0 检测结果时扣除把手突出的 3.5 厘米。叠碗时，若跟踪到的物体类别和颜色同时变化，任务会重新观察原定位置，核对尺寸、类别和颜色后再抓取。

点击任一预览面板或用 Tab 聚焦：WASD 水平移动共用视角，Shift 加速，拖动原地转头，滚轮缩放。松开按键、焦点离开预览或按 Escape 停止移动，预设视角可回到场景中心。这些操作不移动机器人或其传感器相机。

在控制台对话框的**模型**下选择 **Sys-2**，即可将当前对话、工具结果和图像发送到 `https://linxlab-research.com/3dvlm/generate`，无需 API 密钥。可用 `STEWARD_SYS2_BASE_URL` 指定其他服务根地址。浏览器分别记住世界、robot-1 和 RSI 的选择。HTTP 客户端可向 `POST /console/chat` 传入 `"model": "sys-2"`。Sys-2 关闭思考模式。实验性工具调用会将单个 JSON 决策转换为工具请求，交给当前 profile 校验。回复不完整或工具不可用时，适配器会在执行前拒绝该请求。可尝试更短的英文指令或切换模型。HTTP 请求失败时，控制台会显示状态码，并在有可用信息时附上服务端返回的简短原因。上下文超限时，请新建会话或切换模型。

robot-1 控制台的“当前思考”为每个分块标明模型步骤，用分隔线区分正文和后续工具调用，并突出最近一步。突出显示表示最近记录的步骤，不代表模型仍在生成。每段不超过2000字符时原样显示，超出时保留末尾2000字符、标明已截断，并提供展开／收起入口。全文通过 `GET /console/thinking?robot=<id>&entry=<id>` 按需读取；同一记录的展开状态在轮询刷新时保留，离开可见记录窗口后清除。读取失败保留预览并提供重试；场景重置后，旧会话也不能通过全文接口读取。

聊天回合预算包含向 Harness 进程发送提示词的时间。操作员取消机器人回合时，Steward 会先请求停止动作，再交还机器人控制权。

机器人头部有两台 RGB-D 相机：`head_camera` 看前方，`wide_camera` 是短焦广角相机，看身前台面与夹爪；两台都进入感知，见 [steward.md 13.8](../steward.md#138-机器人本体的双相机)。

在 `phase1-sam` 下，控制台的「SAM 分割结果」面板显示每台相机最近完成的感知关键帧，叠加彩色实例掩码、类别分数和采集时的仿真时间。结果取自合并和裁剪后的 SAM 输出，不含深度补充和剥离；实例编号仅属于本帧，不是持久轨迹编号。读取预览不会调用 SAM。分割失败时保留最近完成的图像并显示错误；切换感知模式或重置 Episode 时清空。`GET /ego/segmentation?camera=head_camera` 提供预览，由 `/console/segmentation?robot=w:robot-1&camera=head_camera` 转发；`after=<frame-id>` 省略未变化的图像像素。

`cobot-magic` 的 `ego_predict` 接受 `arm: "L"` 或 `arm: "R"`：预测使用对应臂的几何，执行收据时选择同一物理臂及夹爪。省略 `arm` 会沿用工作臂，初始为 L。预测不会切换正在执行的技能。每个夹爪独立保留持物；换臂前需要释放抽屉把手。单臂本体拒绝显式选臂。

在 Phase 0 中，Cobot Magic 和 AgileX USD 使用实测尺寸区分盒盖和小件、抓取盒沿外缘并为倾倒预留空间。夹爪跨在盒沿上时，只有夹取点位于盒内小件正上方且夹爪触及小件顶部时才能抓走它。如果盒盖边缘比机械臂的最小伸距更近，底盘会先后退。精确抓取盒沿时，机械臂使用跟踪到的盒子位置，在闭合前核对伸距和手腕倾角。倾倒时，机械臂根据盒子侧边和远端的下降量抬升，避免盒子碰到桌面。规划器在碰撞检查中计入位置不确定性。机器人可以调整转身位置，已经正对抽屉且全程无障碍时可以直接靠近。

Cobot 头部相机光心位于底盘中心前方 0.33 m，超出升降机构碰撞盒前沿；相机标定固定于底盘，升降机构经过相机高度时仍可检测桌面物体。已有 Cobot 场景需重新生成以采用此安装位置；历史相机证据沿用其已记录标定。

在 `phase1-sam` 中，Cobot 任一夹爪的开合、持物或持把手状态变化都可以触发近景相机关键帧。两次分割帧之间，机器人自身状态更新保留双夹爪反馈，持物随夹持它的机械臂移动。

`cobot-magic` 左右臂 joint1～joint6 初始角度均为 0 弧度，夹爪初始张开。`cobot-magic` 夹爪使用简化的掌体、导轨、滑块与手指几何。手指沿工具轴延伸，对称张开时内侧开口最大为 100 mm；抓取点位于两侧指垫之间、指尖后方 5 mm。这些显示几何不代表厂家 CAD，也不提供接触式抓取。

`cobot-magic` 双臂和升降机构的几何采用厂家 `robot.usd` 数据；[本体配置说明](embodiments/cobot-magic.yaml)记录坐标映射、单位假设和保留的仿真近似。运行时资产由 `src/steward/assets/cobot.py` 生成，说明性 YAML 不直接驱动资产。已有场景及原始升降指令的调整见[迁移说明](../docs/upgrade-guide/v0.2.2-alpha.2/cobot-lift-coordinates/guide.zh.md)。

AgileX 在停靠成功前保持机械臂姿态。放置规划检查目标腕姿及从实测关节状态出发的 IK 连续性，但不代替完整碰撞或动力学规划。操作成功且双手空闲时，双臂各六个关节归零后任务才完成，升降轴和夹爪开度保持不变。任一手持物或抓着把手时不归位；失败和停止也不启动归位。归位失败与已完成的动作分别报告。

传入 `--misnames-config ''` 会禁用名称映射。缺少映射时切换到 `phase0-misnamed` 会被拒绝，当前世界和后续 Episode 保留原感知级别。

## World 相机与外观

新启动的 World 默认使用带贴图的 Mesh。控制台、机器人相机、预览和录像共用这套外观，RGB、深度和实例 ID 取自同一套几何体。用 `NPU_DEVICE` 分配昇腾物理卡后默认使用 [T4](npu/validation/T4-GL8.md)，未分配卡时使用 MuJoCo。可用 `--appearance flat` 选择平涂外观。运行中切换控制台外观只影响观察视角。拟合网格按源文件路径、内容和拟合参数缓存。

要复现共享图库，先运行 `export STEWARD_BENCH_ROOT=/mnt/sfs_steward/steward-benchmarks`，或将其设为可信的安装目录。Steward 从该目录下的 `sources/steward/assets/visual/` 读取扫描资产，从 `sources/steward/data/` 读取场景。派生网格写入安装目录外的 `$XDG_CACHE_HOME/steward/meshes/` 或 `~/.cache/steward/meshes/`。在内层 `steward/` 目录运行 `PYTHONPATH=src:npu/src python scripts/render_world_gallery.py --root "$STEWARD_BENCH_ROOT/sources/steward/data" --out previews`，每个场景会输出一张 JPEG 和一份 JSON 记录。图库支持 `t4`、`npu_tex` 和 `mujoco`。如需使用 `STEWARD_RENDER_BACKEND=npu_hybrid` 等实验后端，请手动启动 World。

没有挂载盘时，在同一目录运行 `PYTHONPATH=src:npu/src python scripts/render_world_gallery.py --out previews`。图库共 41 项，包括 34 个内置场景、3 个独立开放物体任务（`open-cookware-stow`、`open-fruit-sort`、`open-table-declutter`）和 4 个固定厨房。旧脚本中的配对场景名请去掉 `-open` 后缀。指定场景名可以只下载所需场景。资产更新后请去掉 `--resume`，重新生成已有的图片。

## RSI 控制器

安装脚本为两个配置加载 `@steward/dsh-bundle-doro` 中的 RSI 控制器。两个配置共用 Ego Runtime 客户端、安全策略和决策录制器。使用 `--rsi-mode native` 启动 `rsi` 配置，每次模型请求选择一个原生决策工具。使用 `--rsi-mode ptc` 启动 `ego` 配置，由模型通过 `run_code` 组合机器人工具。控制器预设 `rsi` 和 `robot-1` 分别对应原生模式和程序化模式。未指定模式或控制器时，`steward up` 沿用程序化模式。切换模式需加载新回合。两个配置使用独立的会话和工作目录。

在内层 `steward/` 目录运行 `./scripts/setup-dsh-profiles.sh`（Windows 使用 `./scripts/setup-dsh-profiles.ps1`）。在服务器环境或 `steward/.env` 中配置所选模型的密钥。OpenAI 使用 `OPENAI_API_KEY`，DeepSeek 使用 `DEEPSEEK_API_KEY`，Google Gemini 使用 `GEMINI_API_KEY`。Gemini 也接受 `GOOGLE_API_KEY`，两个 Google 密钥同时存在时优先用后者。RSI 默认使用 `gpt-6.2-sol`，可用 `RSI_MODEL` 更改。四个 OpenAI 主力模型使用 Responses，其他 OpenAI 预设使用 Chat Completions。OpenAI 网关通过 `RSI_OPENAI_BASE_URL` 配置。Gemini 使用原生流式 GenerateContent 和函数调用。Gemini 网关通过 `RSI_GEMINI_BASE_URL` 配置，地址包含 API 版本，默认是 `https://generativelanguage.googleapis.com/v1beta`。服务器环境变量优先于文件。控制台对话优先使用 `var/runtime/bin` 中的 Node，未安装时使用服务的 `PATH`。启动器失败时，对话框会显示错误。

```sh
.venv/bin/steward up --rsi-mode native --scenario test-size-select --no-dispatch-task
```

打开终端输出的控制台地址，切到机器人对话并发送任务。启用自动派发时，加载场景会向当前控制器发送场景任务。在 **智能体** 中选择控制器并点击 **加载** 即可切换。切换会结束当前机器人回合并开启新仿真局。RSI 默认使用 `phase1-sam`，通过 `config/segmentation.toml` 配置的 SAM3 服务分割不带掩码的 RGB-D 快照。机器人执行动作或刷新相机前会复用快照。分割失败时快照失效，系统会报告原因。使用 `--phase phase1` 可改用内置仿真器的匿名实例掩码。它的配置、会话和工作区位于 `var/dsh/rsi/`。可用 `--rsi-harness` 指定其他 DSH 目录，用 `--rsi-policy <文件>` 试用已保存的纯文本策略。

RSI 控制台的“RSI 模型输出”按轮次和步骤展示当前会话的每次调用。每次返回后会追加完整正文、工具名和原始参数，并标记中断或未完成的调用。刷新页面可重读记录。控制台重启后，在开始新会话前可查看最近一次会话的输出。

每次任务在同一局仿真中运行。RSI 在启动时读取本体实例的传感器、关节限位、可用手臂和动作。每次模型调用只能选择 `Plan`、`Explore`、`Reflect`、`Observe`、`Execute` 或 `Exit` 中的一项。Plan 预检有序的 `actions` 数组。`navigate` 动作必须提供 `x` 和 `y`。省略 `yaw` 时，目标朝向默认为当前朝向。Execute 将数组提交给同一本体实例，并返回已完成动作数和执行到的动作序号（从 1 起）。结果附带本体当前可读取的编码器和夹爪反馈。失败或停止时，该动作可能已部分执行，继续前可用 Observe 读取编码器和夹爪状态。一次回复请求多个工具时，整组请求都会被拒绝。已有策略文件请改用这六个决策名。

Plan 可用 `verify` 指定对齐、靠近、持物、放置或表面接触。当 Execute 的动作及顺序与最近一次可行的 Plan 一致时，自动沿用该检查，返回计划步骤、剩余调用次数和证据判定（`met`、`not_met` 或 `unknown`）。移动臂报告底盘坐标系下实测关节对应的夹取点，工作块在操作夹爪后记录手部反馈。缺少接触信号、目标被遮挡或位置误差过大时返回 `unknown`。连续检查未成功且证据没有变化时，提示更换观测方法。放置检查省略 `toleranceM` 时，以观测到物体位于指定支撑面上为准；指定该值时，还要满足到支撑面中心的距离要求。把本工位交付和下一工位抓取分成两个动作块，松爪后可用 `Observe({"source":"state","verify":{"kind":"placed","target":"e:4","support":"e:9"}})` 根据 Ego 轨迹和夹爪反馈复核放置结果。将示例中的两个 ID 换成本次观测到的物体和支撑面。

模型可以在 Reflect 中用 `distill: {"name":"release-on-tray","when":"手中杯子已到可见托盘上方","steps":[6]}` 为本局技能命名。模型按复用顺序为每个阶段选一个已成功执行且有观测证据的 Execute 步骤。后续 Observe 的放置检查可以核实已记录的释放步骤。拼片落格可由 Reflect 复测盘面确认。保存成功返回 `taskSkill.stages`，无法保存时返回 `skillIssue`。单阶段技能可直接用名称调用 `Plan.skill`，多阶段用从 1 开始的 `stage` 选择，每次换阶段前核对反馈。按参数清单顺序在 `values` 中填入当前的数值和向量。自动搬运根据当前盘面计算动作。每个通过预检的计划由 Execute 执行一次。下一任务开始时清空本局技能。

RSI v8 在本轮内比较已核实的结果。放置检查确认物体及其支撑物，后续状态观测可以发现物体换了支撑物。配准结果提供独立的对齐检查。`progress` 中的 `gained` 表示首次确认，`missing` 表示当前测量无法判断，`lost` 表示测得已确认的结果受损，`restored` 表示修复。若同组没有新增确认，修复后的同一结果再次受损会触发 `cycles`。两次相同动作块的结果都未知时，即使中间执行过其他动作，也可能触发复查。

RSI 连接 RoboTwin（`robotwin-aloha-agilex`）后默认使用 v11，沿用仅用训练集迭代的第三轮 RSI 双臂策略和经验。设置 `RSI_VERSION=v9` 可复现此前的执行和反馈行为。可用 `--rsi-policy` 或 `--rsi-experience` 分别指定替代文件。Plan 和 Execute 共用校准后的双臂模型。RoboTwin 的 `head_camera` 和 LIBERO v10 的 `agentview` 在机器人基座坐标系中测量物体。识别出支撑面时返回 `surfaceZ`。仅通过几何检测到的区域标为 `maskId: null` 和 `unknown`。平面标记的类型为 `kind: "marking"`。

LIBERO 的 RSI v10 实验沿用 v9 的观测与执行反馈机制，单臂 Panda 只接受基座坐标下的 `move_tcp` 和 `gripper`。Plan 预检直接输入的动作，Execute 用 planStep 执行。动作失败后，Reflect 对照预期与实测，Observe 补充证据，Explore 提出可检验的改动。每回合最多 100 次模型调用，最后一次留给 Exit。在 `steward/` 下运行 `python rsi/experiments/libero_v10/batch.py var/libero-run train`，将末尾的 `train` 换成 `validation` 可运行验证集。该实验需要已安装的 LIBERO v2 资源和 RSI 配置。

RSI 在 RoboCasa 的 PandaOmron 机体上默认使用 v11（`robocasa-panda-omron`），沿用 v10 的 Plan 和 Execute 流程，默认预算为 100 次模型调用，包含 Exit。基准使用左右侧视相机、腕部相机和 12 类 SAM3 词表。每个动作块可单独使用一次 `contact` 按键、下压拨杆、推抽屉或关门。三台相机都以拍摄时的机器人基座为坐标系返回物体位置。RSI 可组合 `gripper` 和 `move_tcp` 接近实测表面。任务尚未结束时，用新观测核对结果。可通过 `RSI_VERSION=v11` 显式选择这个版本。未指定模型时使用低推理强度的 DeepSeek Flash。

运行 RoboTwin 和 RoboCasa 的 Agent 基准时，RSI v11 在动作执行期间读取本回合的独立评测结果。RoboTwin 在每条关节或夹爪指令结束后发布判定。判定成功时，即使机械臂尚未到达指令指定的位姿，也会立即结束动作块。RoboCasa 在首次判定成功后[等待场景稳定](benchmarks/robocasa/README.zh.md)。两者都会跳过剩余动作。Agent 交还控制权时，运行时停止执行器，不再发送运动指令。随后 `Execute` 返回 `state=succeeded` 和 `postcondition.taskCompleted=true`，保留当前动作序号和已完整执行的动作数。下一次请求只提供 `Exit(reason="completed")`，即使只剩最后一次调用也如此。Agent 用第一人称自行总结成功完成的具体任务。仅有动作执行完毕、步数耗尽或 HTTP 409 都不会触发这一流程。

其他机体默认使用 v8。用 v9 转移图案拼片时，给 World 进程设置 `RSI_VERSION=v9`，并传入 `--rsi-experience config/experience/图案拼片配准与转移/v9.txt`。两种运动接口共用图案测量和转移请求。本体支持精细导航、夹爪状态检查，同时具备直线关节或可选手臂的基座系位姿控制时，Plan 提供 transfer。位姿控制分别搜索抓取和释放站位，用手腕补偿底盘转向。运动配置指定候选距离、接近角和每个抓取点的完整预检次数上限。抓取前，Ego 预检整条路线和逆运动学解。Reflect 用新画面核对实际效果。暂放误夹的拼片后，Reflect 可提供新的试提计划。只有测到盒沿升起才允许倾倒。Memory 记录可用的控制和决策参数。

恢复流程要求 Explore 时，先取得新观测再说明如何改变操作，或用 Explore 实测、比较接近方案。只提交文字说明仍会限制运动。若反复受损时采用了相似的接近方式，Plan 和 Execute 会拒绝相似的重试，直到同组首次确认另一项结果。可改用其他接近方式或推进独立目标。对于可比较的抓取指令，RSI 配置中的 `retryPositionM` 指定指令坐标的距离容差，默认 0.02 米。仅改变放置位置不会改变抓取点。警告标出可能造成影响的步骤。遮挡和跟踪身份变化会使原因难以确定。

在内层 `steward/` 目录运行 `./scripts/launch-rsi-toy.sh 7407 17` 启动独立的玩具装配控制台。两个参数依次是端口和随机种子。每次启动都在 `var/rsi-toy-v7-*` 下新建世界和 RSI 历史，选用 `steward-bot`、v7 的策略与经验，并设置 `STEWARD_ASSEMBLY_PROFILE=toy`、`STEWARD_FASTEN_MODE=driver` 和 `STEWARD_NOSLIP=5`。脚本默认使用 `deepseek-flash`，可用 `RSI_MODEL` 更换模型。启动后在机器人聊天中发送任务。

手动启动时，使用相同的本体与环境配置，加上 `--rsi-policy config/experience/玩具逐件装配与紧固/policy.txt` 和 `--rsi-experience config/experience/玩具逐件装配与紧固/experience.txt`。使用快照相机时，指定相机的 Observe 在 `objects` 的每一项中提供装配特征，坐标在 Ego 地图中以米表示。在 `Plan.fit` 中使用最新的 `observationStep` 和 `regionIndex`。执行动作或再次指定相机观测后，旧引用失效。完整区域的 `upRims` 列出朝上的候选孔沿，`rimPair` 表示两个大小相近、近乎等高的孔沿。先核实零件身份和支撑再决定是否继续翻转。

v7 玩具经验先用 `Observe(source=sensors, camera=wide_camera)` 定位两桌。具备广角、头部和手部相机时，可通过 `Plan.work` 选择工序，例如用 `Plan(expected="检查汽车桌", work={kit:"car", operation:"visit"})` 预检一个动作块。核对动作后用 `Execute(planStep=…)` 执行。结果中的 `work` 来自新的头部相机画面。若返回 `readyPlan`，先检查下一块动作，再用它的步骤号单独调用 Execute。工序结束后，`work.consider` 只建议下一道工序。启用 `rsi-tools.config.work.offerFastening` 后，零件就位或工具放回时，`readyPlan.screwPickup` 可为同一零件上的空孔预检取螺丝动作。先核对孔位、上一枚螺帽和待取螺丝。每个动作块仍须单独用 Execute 批准。证据不足时刷新视图。RSI 在 `rsi-tools.config.work` 下配置通道净空、零件抬高判定高度和翻转接近角。

用目标套件的 `driver` 工序搬运共用电动刀。用 `turn` 和 `rollDeg` 翻面，`wheel` 一次安装一个车轮。选 `kit:"plane"` 时，用 `wing` 对准机翼，`brace` 将两块可移动参考板叠放作倒置支撑，翻到机腹朝上后用 `gear` 从侧面安装起落架。每孔单独执行一次 `fasten`，装好当前零件再装下一个。已有直立螺丝时会直接取刀。原螺帽仍然高出且刀尖可复测时，可再预检一次压刀。比较撤刀和放刀后的 `pressReview`，翻正后检查零件是否保留。仅凭相机证据无法确认物理连接。

玩具装配时，`baseYaw` 记录相机曝光时底盘的航向角，单位为弧度。在上次精停点附近抓轮时，可用这一读数和前后两帧相匹配的静止特征校正车轮落点。汽车桌外缘靠里的螺丝可从侧面接近。最后给汽车翻正时，`wheelsDownRollDeg` 根据上侧轮心和选定的抓取轴给出滚转方向。`visibleWheelEdgesAtTable` 仅统计画面中可见的贴桌轮缘，必要时换视角核实。插螺丝时可用同步拍到的夹持点和已完成的精停位置校正目标。螺帽被遮挡时，`inspect` 预检一次换视角动作。取刀后看不清螺帽时，`missingHead` 仅允许在有净空的位置放回工具。再取螺丝前应复查孔位。

机器人取刀时，螺丝可能滑到起落架外。若只剩一个空孔，同时看得见旁边的竖立螺丝和另一颗压低的螺帽，重新预检 `fasten`，核对 `work.recovery` 中的待取区域和空孔位置 `openRimM`。抓起后先看清两端。若细端朝上，`orient` 会预检抬臂状态下的半圈转腕，需单独批准。下一帧要能确认细端位于夹持点下方、原孔仍然可见，才可继续插入。手动单独转腕会使原抓取测量失效。预检中止时应重新检查零件。

每个 `Plan.fit` 阶段都预检基础动作。提起后，`mate` 根据中心和方向配准两对实测孔沿，`stack` 将薄板放到另一块板上。空爪时用 `lift` 提起平放零件、`roll` 翻转主体、`stand` 立起杆件。杆件横放时，`tipEnd` 填工作端从零开始的下标。执行一次通过预检的计划，再重拍检查夹持物和接收面。对于两端粗细不同的横卧短杆，`stand` 可请求 `turn_wrist.alignShaft`。预检使用规划腕角。执行时夹爪水平张开，闭爪前用 `entry_camera` 复测唯一的杆件，在 `shaftAlignments` 中报告目标偏航角。测量有歧义时停止动作块。`stand` 后用同步的头部和手部视图检查 `heldShaft`。尖端不清楚时先刷新或放回重抓，再入座或压刀。用 `seat` 对准孔沿（`rimIndex`）或圆形顶面，用 `park` 放回可见支撑点（`pointM`），用 `press` 接触直立的螺帽并撤刀。若能匹配螺帽与支撑，`pressReview` 会测量螺帽相对支撑的下降量。紧固结果仍需独立核验。直线关节可指定正数编码器容差 `toleranceM` 和到位后保持时间 `holdS`。RSI 在 `rsi-tools.config.fit` 配置净空、容差、释放间隙和接触保持时间。

用 `Explore.approachPair` 预检两个底盘站位。`Explore.sideRoll` 根据可见两端或水平投影长轴比较握法。`Explore.rollSetup` 计算抓取前的腕角或测量夹持的杆件倾角。`Plan.alignLandmark` 预检夹持点平移。`Explore.screwEntry` 测量尖端相对可见孔沿的横向偏差、高度和杆件倾角。

观察到松爪放下物体后，`Execute.releaseReview` 提示重新拍摄。若 `elapsedSinceSnapshotS` 为零，用 `refresh: true` 再拍。下次抓取前，在 `Observe` 中指定 `source: state`、最近的 `releaseStep` 和匹配的 `placed` 检查。撤臂后仍可引用该释放步骤。确认释放需要知道目标身份，并在后续画面中同时看到物体和接收面。

Steward-bot 操作带同尺度方形参考图的桌面拼图时，用 `Explore.printGrid` 指定每边片数和成品边长（米）。RSI 保存实拍盒盖，在四个方向比较拼片的 RGB-D 采样，报告可见印面、存在歧义的匹配和位置误差。得到桌面测量值后，`Plan.transfer.operation` 可选 `uncover`（开盖）、`decant`（倾倒）或 `next`（下一块）。Plan 逐项预检基础动作，`Execute.planStep` 执行一次已预检的工作块。抓空时在搬运前停下，松爪后由 `Reflect` 重新测量拼面。动作失败时先 Reflect，连续两个计划不可行时先 Explore，放置结果不确定时换视角复查。印面配准需要默认的 Phase 1 动作后相机快照。试提时先测量盒沿是否升高，确认后再倾倒；盒沿留在原位则先移开误夹的拼片。放置或翻面核验通过后，给 Reflect 传入 `prepareNext: true` 可预检下一块，将基础动作放入 `readyPlan`。用 `Execute(planStep=readyPlan.step)` 执行这次预检；实拍确认整盘对齐后，Reflect 建议 Exit。用 `--rsi-experience config/experience/图案拼片配准与转移/experience.txt` 加载这套经验。DeepSeek 返回的工具参数 JSON 无法解析时，控制器会在动作下发前重试，并计入本轮调用预算。

加载 RSI 场景会在新的仿真时钟上启动新的 Ego Runtime，即使机器人本体相同。RSI 在每局开始时，以及每次已执行的动作结束时，用每台常规相机各拍一帧 RGB-D。动作失败或中止也会拍摄，Execute 等待采样结束再返回。RoboCasa v11 在任务已成功时跳过最后一次拍摄。请求快照中尚未采集的按需视图时，系统会同时拍摄该视图和常规视图。只有常规视图参与房间内的物体追踪。Observe 和 Plan 复用最近的画面，里程计、关节和夹爪反馈持续更新。采样失败时，可用 `Observe(source=sensors)` 重试。需要连续采样时，启动 `steward up` 加上 `--rsi-continuous-cameras`。

RSI v11 一次 Observe 可读取多个视角。例如在 RoboTwin 上调用 `Observe({"source":"sensors","cameras":["head_camera","left_camera","right_camera"],"includeState":true})` 只占一次模型调用。请从当前本体提供的相机中选择，名称不能重复，`camera` 和 `cameras` 二选一。使用数组时，`views` 按请求顺序返回各视角的时间戳和局部物体 ID，视觉模型按相同顺序收到图片。RoboCasa 共享同一快照，每次请求最多刷新一次。RoboTwin 先读取所选画面，再一起分割。可选的 `state` 包含带独立时间戳的实时 `bodyFeedback`。需要核验结果时使用 `source="state"`。回放和训练导出按视角对应原图、深度图与掩码，并保留每次请求实际发送的图片。

用 `Observe({"source":"sensors","camera":"head_camera"})` 选择本体提供的相机，可核对同一曝光的图像和物体。每个 `objects` 条目关联 `category`、融合置信度 `confidence`、可选分割分数 `semantic`、`centerM`、`sizeM`、`yawDeg`、`topM` 和局部表面特征。使用坐标前检查 `frame`。每个 `id` 只在当前相机本次曝光中有效。非空 `maskId` 对应 `ego_mask` 中的实例。不指定相机时，按物体的 `camera` 从 `views` 读取时间和坐标系。支持图像的模型通过会话附件接收画面。检查依据目标轨迹的观测时间和配置项 `maxObservationAgeS` 判断视觉证据是否仍然有效。

RSI 原生模式的所有配置（包括 `STEWARD_ASSEMBLY_PROFILE=toy`）每轮任务默认最多调用模型 100 次。启动时可用 `--rsi-max-model-calls N` 或 `RSI_MAX_MODEL_CALLS` 设置默认值。在控制台发送任务前填写「本轮调用上限」，或在 `POST /console/chat` 中传入正整数 `maxModelCalls`，即可单独设置这一轮。任务受理时固定上限，Memory 显示已用次数和剩余次数。每次请求都计数，包括失败的尝试。玩具配置允许 DeepSeek 单次请求在总预算内最多重试八次。RSI 将最后一次调用留给 `Exit`，重试占用最后一次调用时也一样。上限为 1 时直接退出。除 RSI v11 已收到 RoboTwin 或 RoboCasa 成功判定的情况外，预算内最后一次请求只提供 `Exit`，要求填写 `reason=model_call_limit`，并用中文在 `summary` 中说明预算已达上限、已执行的操作、已核实的结果和未完成项。RSI 会拦截其他工具。若模型未返回有效总结，Memory 会记录预算耗尽和最近一次可用的工具反馈状态。请求错误仍会显示。用 `--rsi-experience FILE` 加载 Verifier 提炼的只读经验。任务轨迹（Memory）保存在 RSI 主目录的 `rsi-memory/` 下，Plan、Explore 和 Reflect 均可读取 Verifier 经验。Reflect 默认读取最近一次 Execute 的结果，也可用 `memoryStep` 指定 Execute 步骤，并将反思写入 Memory。批处理报告的 `rsiOutcome` 记录轨迹路径、调用次数和退出原因。提前调用 `Exit` 时仍可填写 `completed` 或 `gave_up`。World 独立评估任务结果。

在 RSI 模式下，使用 **Experience** 面板的「后续任务使用」下拉框选择并预览经验。「跟随最新迭代」在最高编号的发布版和已保存的候选经验中按保存时间选择，选项中显示实际采用的名称。启动时若指定了经验文件，控制台会先使用它，仍可切换为跟随迭代。也可固定使用某个发布版或具名候选。将候选经验文本文件放在 RSI 主目录的 `rsi-experience/candidates/` 下即可供选择。每轮任务使用受理时确定的经验正文。**Memory** 显示当前指令、本任务采用的经验，以及逐步写入的决策、观测、动作结果和反思。展开记录即可查看内容。开始新任务、新会话或新仿真局时，Memory 面板重置，旧轨迹继续保存在 `rsi-memory/`。

HTTP 客户端可向 `POST /wca/episode` 发送 `{"action":"load","scenario":"test-size-select","controller":"rsi"}` 切换到 RSI。用 `GET /console/state` 读取实际的 `controller` 和 `phase.level`。向 `POST /console/chat` 发送 `{"agent":"robot","controller":"rsi","message":"…"}` 可下达任务，向 `POST /console/chat/stop` 发送相同的 agent 和 controller 可停止任务。控制器已切换时，旧请求返回 HTTP 409。

在机器人对话框下方选择**模型**和该模型支持的**思考强度**。**DeepSeek** 分组提供能读取相机图像的 **DeepSeek-V4.1-Flash**（`deepseek-flash`）和使用文本观测的 **DeepSeek-V4-Pro**（`deepseek-v4-pro`）。两者均使用 DeepSeek Messages API，思考强度可选关闭、低、高（默认）和最高。使用兼容 Messages 的网关时可设置 `DEEPSEEK_BASE_URL`，默认地址为 `https://api.deepseek.com/anthropic`。**Google Gemini** 分组列出支持函数调用的型号，包括 Gemini 4 和 Robotics ER 2 Preview。模型的实际访问权限取决于 Google 项目。每条消息按界面上的设置继续当前对话，浏览器记住模型及其上次选择的强度。HTTP 客户端可随消息发送 `model` 和 `reasoningEffort`，并通过 `GET /console/chat` 的 `agents.robot.modelOptions` 查看选项。参见 [OpenAI 模型目录](https://developers.openai.com/api/docs/models)和 [Google Gemini 模型目录](https://ai.google.dev/gemini-api/docs/models)。

### 策略迭代

使用 `round --scenario NAME` 对照策略版本，使用 `review FILE.json` 从历史评分中提炼经验。省略场景时，`round` 运行配置中的批次。向 `review` 传入评分目录可分析各阶段的通过率。

在内层 `steward/` 目录用 Steward 的 Python 环境运行策略对照评测。

```sh
PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi round --scenario test-size-select --seeds 17 23
```

基线策略在新的 Phase 1 仿真局中运行。Verifier 读取任务要求、Memory 中的决策和反馈，以及 World 的评分结果，分别写出候选策略（`v1.txt`）和可迁移的经验（`v1.experience.txt`）。候选版本在每局中读取同一份策略和经验，单独记录新的 Memory。可用 `--policy FILE` 和 `--experience FILE` 在其他场景复用任一版本。两个角色均使用所选模型及其提供方的密钥。选择 Gemini 时，文本 Verifier 调用 Google 在 `<RSI_GEMINI_BASE_URL>/openai` 下提供的 Chat Completions 接口。评测需要有评分器的场景和大于零的每局墙钟时限 `--timeout-s`。

跨本体迭代时，在 `round --scenario test-size-select` 命令中加上 `--bodies steward-bot cobot-magic --max-model-calls 200`。基线和候选均使用 v9 Harness。Verifier 汇总各本体、各种子的基线结果，修订一份共享策略和经验，目标是提高通过率最低的本体的 World 通过率。`crossBody` 记录修订前后的最低通过率，并列出由通过变为失败的种子。所有局都在预算内通过后，候选经验才进入控制台。未通过的候选保留在迭代目录内。若 World 只判定终局排列，需另行核对指令要求的中间动作。

终端输出的 `comparison.json` 记录模型、策略哈希、逐种子判定及配对差值。每局目录单独保存世界评分 `episode.json`、控制台工具结果、Harness 会话和进程日志。运行被中断或失败时，部分结果保留在 `var/rsi-rounds/` 或 `--output` 指定的目录。若 Memory 只保留工具结果的截断预览，Verifier 会在 `omittedFeedbackSteps` 中列出缺失的动作或观测步骤，不采信其中的测量值。

在有评分器的场景中，控制台每完成一轮，就将 World 评分保存到 `rsi-verdicts/`，文件主名与本轮 Memory 相同。评分记录用户提交的指令（`task`）、场景预设指令（`scenarioTask`），以及本轮受理和结束时各项场景检查的结果。Verifier 在复盘时读取评分文件，机器人在执行时使用自身的传感器和工具反馈。批处理评分还会等待场景规定的稳定时间。控制台分别列出目标、里程碑和保护约束。可运行 `PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi review FILE [FILE ...]` 从已存档评估提炼候选经验，用 `--experience FILE` 指定要修订的旧经验。复盘或 `round` 完成后，新经验会作为具名候选保存到所选的 RSI 主目录（`--harness`，默认 `var/dsh/rsi`）。下一次迭代从最新经验开始，也可用 `--experience FILE` 指定起点。用 `review FILE --publish-home var/dsh/rsi` 可生成带编号的发布版。指定 `--rsi-experience FILE` 或 `RSI_EXPERIENCE_FILE` 可在评测中使用固定来源。

回放时，Verifier 根据最近一次通过的 Plan 或后续的 `readyPlan` 解析 `Execute.planStep`。`readyPlan` 可以来自 Reflect 或执行成功的 Execute。Verifier 只计入报告已完成的动作，统计无法解析的动作块并保留夹爪采样。对于 Execute 提出的后续方案，`progress.executionContinuations` 分别统计提议数和后续确认沿用且至少完成一个匹配动作的次数。后者包含失败前已完成的部分动作。玩具评测结果所在目录若包含 `world_initial.json`、`world_state.json` 和 `world/scenarios/toy-assembly.json`，Verifier 还会读取初末支撑与逐孔测量，分别报告 6 毫米对准、符合套件要求的螺丝连接和场景原始评分。对于相对位姿目标，`assemblySnapshots.poseGoal` 会给出实体总数和按约束关系划分的各组大小。若最大组小于实体总数，即使所有位姿检查都通过，场景仍无法判定完成。每套玩具还记录主体倾角、主体是否直接接触桌面，以及哪些已连接零件接触桌面。散放在桌上的零件不计入成品支撑。若记录的模型调用次数为正，`progress.assemblyEfficiency` 会按套件计算连接孔数净变化，并报告每 100 次调用的净增量，调用次数包含重试。对齐在 6 毫米内的连接另计。

用 `PYTHONPATH=rsi/src .venv/bin/python -m steward_rsi compare --baseline-steward OLD_STEWARD --experience FILE --model MODEL` 交叉对照两个已安装的 Harness 版本和两份 Experience，固定策略、模型、种子和调用上限。每套安装都需要独立的 RSI 工具包。默认场景包括同色碗大小选择、搬运马克杯、观察并报告碗的位置。报告任务按 World 坐标核对答案，容差为 0.10 米。`comparison.json` 逐局记录各项目标判定及观测确认的操作阶段。

## 外部 benchmark 场景

普通智能体场景默认使用 Universal，提供原生技能和在线 Python。可显式设置 `STEWARD_EGO_ENGINE=stock` 使用 Stock。预测或运动前须成功运行一次 `sam=true` 的 `ego_run_python`，并同时安装 `on_estimate`、`on_plan` 和 `on_motion`。通过 `GET /ego/body` 查看是否支持 `move_arms`。[迁移指南](../docs/upgrade-guide/v0.2.2-alpha.2/universal-ego/guide.zh.md)介绍了执行镜像、可用的引擎名称和控制权管理。

Universal Ego 为实时感知预留 10.5 秒。`/ego/observe` 或 `/ego/candidates` 返回的 `perceptionStatus` 为 `busy` 或 `budgetExceeded` 时，结果可能来自缓存或为空。运动期间，`/ego/summary`、`/ego/state` 和 `/skill/status` 可能返回带有 `snapshotBusy: true` 的上次结果。没有缓存时返回 HTTP 503。请重试并获取最新状态后再执行动作。

通过 `operator` 和 `anchors` 按 `between`、`beside`、`on` 或 `in` 关系对候选物体排序。`between` 需要两个实体 ID，其余关系需要一个。`POST /ego/candidates` 使用数组，`GET /ego/query` 使用逗号分隔的 ID。可通过 `spatialContext` 查看附近物体和相对高度。`requiresReobserve` 为真时，请先重新观测再选择目标。

向深容器放置物体时，`place` 可以估计容器内部高度。要放在表面，可指定 `into: false`。释放动作完成后，如果看不到物体，技能可能返回 `succeeded` 和 `verified: false`。若回撤中断，只有新观测确认放置成功时技能才会报告成功，否则返回 `failed`。重试前请先检查夹爪和物体位置。

`/console` 默认按 **Benchmark** 选择场景。依次选择集合、数据集划分和场景 ID。要加载未划分的本地场景，或自定义划分与已发布的任务不一致时，请使用此方式。

要跨集合选场景，切换到**按场景和任务**。表格按 6 类环境和 13 类主任务统计 4,054 个场景实例。切换到任务模板计数后，同一任务的光照、相机视角等变体合并统计，全表共有 674 个不同模板。点击环境与主任务交叉处的数字，再选择任务模板和场景实例。

两种方式共用加载和运行按钮，均保留各集合原有的分集和场景 ID。每个分集的 ID 从 0 开始。任务描述跟随选择变化，只有选中的场景与当前加载的 World 一致时才显示目标进度。**Steward（内置）** 将所选场景加载到当前 World。外部场景独立运行，点击**场景自检**可在不调用模型的情况下检查场景，点击**运行任务**并确认后用 robot-1 执行一次。

在 Linux 上，先在适配器的 Python 环境中安装 [CALVIN 依赖](benchmarks/robot_ports/setup.md)。使用自动下载的场景时，请安装到运行 Steward 的 Python 环境中。选择 **calvin**、数据集划分和场景 ID，点击**启动预览**即可查看工作台和夹爪的初始画面。预览停在第 0 步，不调用模型，也不计入评测。预览其他场景、自检或运行任务前，请先点击**停止预览**。

在 Linux 上选择 **maniskill3**（v1 目录也可选择 **maniskill2**）、数据集划分和场景 ID，点击**启动预览**。已发布的 Panda 场景使用所选环境和随机种子。ManiSkill 2 显示工作台和夹爪相机，ManiSkill 3 显示工作台相机。自动下载的场景在首次预览时渲染并缓存第 0 步的画面，不调用模型，也不执行评测。切换场景或自检前，请先停止预览。自动下载资源时，可将 `STEWARD_MANISKILL2_PYTHON` 和 `STEWARD_MANISKILL3_PYTHON` 分别设为两个支持 Vulkan 的独立 [SAPIEN 环境](benchmarks/robot_ports/setup.md)中 Python 解释器的绝对路径。未设置的版本默认使用运行 Steward 的 Python。本地安装使用场景清单中指定的解释器。

ManiSkill 2 和 3 都可以直接进入 **RUA 模式**或 **Agent 模式**，也可以从预览进入。仿真就绪后，RUA 模式支持选择目标步幅，点击按钮升降、伸缩、左右摆臂、转动手腕或开合夹爪。每次点动推进一个控制步，夹爪开合可能占用多步。实际位置和步数以面板读数为准。

**Agent 模式**打开 robot-1 对话框，需要配置 Ego。输入消息，或用**填入场景任务**和**观察场景**起草消息。只有点击**发送**或按 Enter 才会调用模型，Shift + Enter 换行。可以在同一会话继续追问，点击**停止**中断本轮，或在空闲时点击**新会话**清空对话。相机未提供实例掩码时，Ego 会在本地根据深度图划分物体区域。切回 **RUA 模式**会结束当前对话，等待 Agent 停止后即可从当前位置继续手动控制。两种模式共用同一场景和剩余步数，交互操作不计入独立评测。点击**结束场景**释放仿真器。

Windows 用户请参照[本机 benchmark 安装](#windows)。MetaWorld 预览支持四个视角，显示场景和夹爪图像以及 MuJoCo 匿名实例掩码。其他原生仿真器提供各自的相机列表。配置 robot-1 的 Ego profile 后，点击**运行任务**可以启动新任务或接管当前预览。控制台显示机器人只读对话、计划、事件和适配器评分。选择 Steward 可返回内置 World 控制台。

Steward 依次使用 `--bench-root`、`STEWARD_BENCH_ROOT` 和挂载目录 `/mnt/sfs_steward/steward-benchmarks`。适配器以当前用户权限运行，请只指定可信目录。对于已发布的 World，`steward up` 和 benchmark 从同一份 SFS 任务记录加载场景、指令和评分目标，已有的内置副本不会覆盖它。自定义任务请使用独立名称。Python 调用方可通过 `AuthoringService(root, use_published=True)` 或 `StewardHost(root, use_published=True)` 选择同一公开源。

未挂载时，Steward 从 `https://linxlab-research.com/steward_data/steward-benchmarks/` 读取选中的 World。每次启动都会刷新两份 JSON，结合 HTTP 元数据和本地 SHA-256 校验所引用的网格与纹理，复用未变化的资产。准备期间任一 JSON 发生变化，本次启动会停止，重试即可加载新版。首次连接失败时，Steward 会给出警告并仅使用已通过完整性校验的本地快照。缓存位于 `$XDG_CACHE_HOME/steward/benchmarks`，默认是 `~/.cache/steward/benchmarks`。

下载的适配器代码和外部 benchmark 资源包仍按随客户端发布的 SHA-256 校验。列举场景只加载目录信息。外部仿真器的共享资源可能有数 GB，在 Linux 上还需要 Bash 和原生依赖。下载中断后重新执行原命令即可继续。开放场景可按名称启动，不参与划分。

```sh
steward benchmark list
steward up --scenario bench:puzzle-cat --split train
steward up --scenario bench:open-fruit-sort
steward benchmark list --split validation --benchmark robotwin
steward benchmark list --split train --benchmark libero --split-version v1
steward up --scenario bench:robotwin --split validation --index 0
steward up --scenario bench:steward --split test --all
steward up --scenario bench:libero --bench-set task-id=2 --bench-set init=0
steward up --scenario bench:libero --bench-mode ego --api-port 0 --segmentation-config ''
```

轨迹保存默认关闭。Linux 下，所有已划分的 benchmark 均可录制，包括 Steward 内置任务。保存需要 FFmpeg，离线检查视频时使用 ffprobe。在控制台勾选**保存成功轨迹**并运行任务，或在指定 `--split` 的 `--bench-mode agent` 命令中加入 `--save-trajectory`。用 `--index` 选一项，用 `--all` 运行该划分中支持 agent 的任务。ManiSkill2 使用 `--split-version v1`。未划分场景、预览和自检不录制。

ALOHA 只提供机器人端口。勾选保存后点击**启动端口录制**，或使用 `--bench-mode serve`。将外部控制器连接到显示的本机地址。达到成功条件或步数上限后，录制自动结束。端口没有模型工具事件，`tool_calls.jsonl` 为空。

```sh
steward up --scenario bench:metaworld --split train --index 0 --bench-mode agent --save-trajectory
steward up --scenario bench:aloha --split test --index 0 --bench-mode serve --save-trajectory
```

若还需要失败轨迹，可再勾选**同时保存失败轨迹**，或在 `--save-trajectory` 后加上 `--save-failed-trajectory`。该选项默认关闭。只有经过官方评分、至少执行一个控制步且校验通过的回合才会入库。手动停止和运行异常的回合不入库。保存失败轨迹后，任务判定仍为 `incomplete`，命令返回非零退出码。索引与元信息均记录 `success=false`，元信息中 `success_step=null`。`result.json` 分别记录任务结果和 `trajectory` 保存状态。导出失败时命令也返回非零退出码。

默认写入仓库根目录下的 `trajectory_dataset/<benchmark>_<split>/<任务名>/YYYYMMDD-HHMM_<id>/`，用 `--trajectory-root PATH` 更改位置。时间为入库时的北京时间，精确到分钟。每个回合包含每台相机的独立 MP4、`trajectory.npz`、`metadata.json`、`annotations.json` 和 `tool_calls.jsonl`。元信息的 `annotation_method` 区分已确认的 RSI 动作序列和按实际指令推断的分段。用 `python -m steward.trajectory.dataset select --after 0` 读取索引，用 `python -m steward.trajectory.dataset verify` 校验数据集。

RSI 在每个回合的 `conversation.json` 中只保存 `messages` 和初始工具定义 `tools`。助手消息保留 DeepSeek 可见的 `text` 和 `tool_use` 块顺序。`input` 直接写入原始参数 JSON，保留空白、转义和数字写法。用 `tool_use_id` 将用户消息中的 `tool_result` 与调用关联。导出省略隐藏推理、私有运行信息、凭据和系统提示末尾的 Harness 通用说明。旧版函数调用记录仍使用划分目录下的 `tools.json`。

用于生成可见回复的图片在对应的工具返回中以 `type=image` 和相对于回合目录的 `path` 引用一次。后续请求可能复用或移除图片。还原单次请求时，读取 `observations/requests.jsonl` 中的 `inputs`，再根据可选的 `available_tools` 和 `tool_overrides` 调整初始工具定义。使用 `observation_id` 关联图像、深度和掩码。新回合省略文件校验和、附件 ID 和分割缓存键。

启用 `--save-trajectory` 后，RSI 在每个回合的 `observations/` 下保存相机工具观测。`index.jsonl` 按工具调用 ID 关联实际返回的 JPEG、同一曝光的毫米深度和实例掩码。LIBERO v10 也将相机原始帧送入同一套 SAM3 分割流程。SAM 掩码保留深度处理前的分割，Ego 掩码包含深度处理结果。SAM 并发写缓存时各用独立的临时文件，回合内保留掩码副本。空掩码有效。若从文件和工具反馈恢复观测时缺少缓存标志，`cache_status=unrecorded` 表示缓存状态未知。工具报错保留在 `tool_calls.jsonl`。`requests.jsonl` 逐次记录模型请求和重试。DeepSeek 图像列表取自序列化后的请求，无法证明服务端逐图解码。运行 `python -m steward.trajectory.dataset select --multimodal-sft`，可从具有上述记录的成功训练回合中按可训练的助手决策逐条导出。顶层 `observations` 列出各输入图及其原始 JPEG、深度、掩码相对于数据集根目录的路径。训练模板只读取 `messages` 和 `tools`，仅对 `target_message` 指向的最后一条消息计算损失。使用非官方评测流程的 RoboTwin v2 训练示范保留 `official_comparable=false`。

轨迹导出保留指令原文，与对话匹配时忽略首尾空白。Execute 缺少时间戳时，实时录制根据实际命令标注。DeepSeek 记录保留被拒绝的调用和末尾未收到反馈的调用，两者均不作为训练目标。

按批次日期保存的 RSI 数据使用 `MM_DD_rsiV<版本>_<benchmark>_<train|val>/<任务名>/<id>/`。日期取自本轮采集配置，跨天仍归入同一批。回合保留原有的 `saved_at`。实时保存复用已有图像引用，仅在模型输入重新编码时另存文件。保存时更新清单，不遍历历史回合、回读视频或计算文件散列。离线 `verify` 仍可检查旧记录已有的散列。LIBERO 的 `masks_from_depth` 从深度图生成匿名掩码，`sam_used=false`。若 MuJoCo 报告数值异常且时钟回退，`sim_time_s` 保留原始时钟，`time_s` 按控制步计时。元数据记录 `simulator_instability` 和 `training_eligible=false`，SFT 导出跳过该回合。

导入归档或补录对话时，用 `--rsi-runs` 指定包含 `<run>/rsi` 的原始划分目录。

运行 `python -m steward.trajectory.dataset select --sft` 导出纯文本 JSONL。DeepSeek 数据每行对应成功训练回合中的一个监督目标。工具报错、一次调用多个工具和选择当步不可用工具的回复只保留在后续上下文。每行仅监督最后一条回复。读取单回合时，将 `conversation.json` 的路径传给 `steward.trajectory.deepseek.samples`。默认使用记录的图像输入，传入 `multimodal=False` 可读取纯文本。旧版函数调用格式仍按回合逐行导出。

每个数据集根目录首次运行 `python -m steward.trajectory.dataset browse` 后，即可用浏览器打开 `trajectory_dataset/index.html`。自定义目录使用 `python -m steward.trajectory.dataset --root PATH browse`，入口为 `PATH/index.html`。请保留录制文件旁的隐藏目录 `.browser/`，其中包含对话与评测结果的本地副本。新回合实时入库后，刷新页面即可查看。浏览器按观测关联图片、掩码和模型请求。「完整对话」展示原生可见回复、各步可用工具和监督标记。缺少日志时，无法确认模型是否收到图像。页面更新失败不影响已入库轨迹。运行 `browse` 可按清单重建页面，运行 `index` 可重新扫描导入的回合目录并更新已启用的浏览器。

逐行读取 `manifest.jsonl`，用根目录和相对路径 `path` 定位回合。记下最后的 `ordinal`，下次用 `select --after` 增量读取。用 `allow_pickle=False` 加载 `trajectory.npz`。T 个动作对应 `time_s` 上的 T + 1 组状态和深度样本。`annotations.json` 中的区间 `[a, b)` 覆盖 `action[a:b]` 和第 a 至 b 帧。`tool_events.row` 是 `tool_calls.jsonl` 从 0 开始的行号。

实时录制在 `metadata.json` 中记录动作维度 `action_dim`、状态列 `state_columns` 和初态来源 `initial_state_source`。同分辨率相机按 `cameras` 顺序写入 `depth_mm` 的第二维。分辨率不同时，按 `depth_keys` 找到每路相机的毫米深度数组。RoboTwin 每次接受动作时记录一帧，Steward 内置任务在仿真推进后采样执行器控制量。这两种轨迹的帧间隔可变，`evaluator_steps` 单独记录评测步数。

RoboTwin、SimplerEnv 和内置任务在运动过程中以 20 FPS 录制所有视角，并保留最终姿态。元数据中的 `video_frames` 和 `video_fps` 表示 MP4 帧数和帧率。用 `trajectory.npz` 中的 `video_time_s` 按仿真时间与控制和工具事件的 `time_s` 对齐。没有这些字段时，每个控制样本对应一帧录像，播放帧率为 `control_freq`，旧版变步长录像使用平均帧率。

新接入的端口若控制间隔超过 100 毫秒，需实现 `subscribe_video_steps(callback)`。每个物理步以控制记录的仿真时钟调用 `callback(simulation_time_s, render)`。录制器仅在需要采样时调用 `render()`。该函数返回相机 ID 到实时 RGB 数组的映射，无需触发 Agent 观测或推进物理仿真。没有独立视频时钟且采样间隔超过 100 毫秒时，实时导出会报错。

`--split train|validation|test` 在已发布的目录中默认使用 [v2.2 清单](src/steward/benchmark-splits.v2.2.json)。挂载目录中的清单与官方 v2 或 v2.1 完全一致时，Steward 直接读取随包提供的 v2.2，不改写挂载目录。自定义 v2 和只有 v1 的目录沿用原划分。复现实验时，在 `benchmark list` 和 `up` 中都指定原来的 `--split-version`。复用从零开始的 `index` 前请核对 `manifestSha256`。

v2.2 沿用 v2.1 的任务和索引，并规定每局的 RGB-D 相机输出尺寸，优先于相机尺寸环境变量。下表按宽 × 高列出视频编码和模型预处理前的像素尺寸。

| 集合 | 训练 | 验证 | 测试 | RGB-D 分辨率 |
|---|---:|---:|---:|---|
| RoboCasa | 213 | 53 | 50 | 640×480 |
| LIBERO | 104 | 26 | 350 | 640×480，其中 28 项噪声测试使用 128×128 |
| RoboTwin | 32 | 8 | 10 | 640×480 |
| MetaWorld | 36 | 9 | 5 | 480×480 |
| Internal TestBench（`steward`） | 22 | 6 | 6 | 头部 2560×1920，广角 480×360，双腕各 640×400 |
| SimplerEnv | 0 | 0 | 540 | 俯视 640×512，辅助 128×128 |
| **六套小计** | **407** | **102** | **961** | — |
| VLABench | 0 | 0 | 2,460 | 480×480 |
| MolmoSpaces | 0 | 0 | 69 | 渲染器报告的原生尺寸 |
| CALVIN | 0 | 0 | 27 | 640×480 |
| ManiSkill3 | 0 | 0 | 8 | 640×480 |
| ALOHA（仅端口） | 0 | 0 | 20 | 640×480 |
| **全库合计** | **407** | **102** | **3,545** | — |

全库共 4,054 条，按多个随机种子展开前统计。前六套基准共 1,470 条，其中验证和测试共 1,063 条。RoboCasa Target 和 MetaWorld ML45 测题保留在测试集。跨集合运行全部智能体任务时排除 ALOHA，测试集共 3,525 条。

LIBERO 的 350 项测试衡量熟悉任务在不同干扰下的鲁棒性，基础任务可能与训练集重合。编号 0–149 包含 LIBERO-PRO 全部 150 项，编号 150–349 包含 LIBERO-Plus 固定的 200 项，分别从空间关系、物体、目标和长程任务中各选 50 项。在控制台或命令行单独选择 `libero-pro` 或 `libero-plus` 时，子集内编号从 0 开始。例如，LIBERO 第 150 号对应 Plus 第 0 号。汇总时每项只计一次。

910B 共享目录提供 `bin/steward-libero`，可直接列出和检查场景。适配器缺少独立的 Python 入口时使用 `envs/libero/bin/python`。PRO 从 LIBERO-PRO 读取物体模型和初态。命令行和控制台按场地选择相机安装位置，覆盖客厅和书房。使用 `--bench-mode smoke` 可检查双相机和机械臂动作，无需调用模型。

```sh
steward benchmark list --split-version v2.2 --split test --benchmark libero
steward up --scenario bench:libero --split-version v2.2 --split test --index 150 --bench-mode agent
```

v2.2 中的 150 项 PRO 和 172 项 Plus 测试共 322 项，均使用 640×480。另 28 项 Plus 的 `Sensor Noise` 测试要求方图，两路相机均保留 128×128，对应 LIBERO 编号 193–199、243–249、293–299、343–349。报告成绩时请注明版本。[v2.1](src/steward/benchmark-splits.v2.1.json) 的 350 项测试均采用 128×128。复现该版本的评测设置时，请确保未设置 `LB_IMG`，再运行以下命令。

```sh
steward benchmark list --split-version v2.1 --split test --benchmark libero
steward up --scenario bench:libero --split-version v2.1 --split test --index 150 --bench-mode agent
```

两个版本的 LIBERO 测试均固定 `init=0`，每项运行一局。使用原生 MuJoCo EGL 渲染，控制频率 20 Hz，每局最多 600 步、限时 720 秒。智能体只使用 RGB、深度、机器人本体状态和语言指令。保留原有扰动设置，禁止读取模拟器真值。按模拟器的官方目标条件判定成功，超时和未完成计为失败，基础设施故障的局次重跑。分别报告 PRO 和 Plus 的成功率，按基础套件和扰动类型列出分项成绩。清单记录了每局的评测设置，选择划分后仍需单独设置每局限时。

自带场景集合名为 `steward`。从筛选结果复制 `index`，或用 `--all` 依次运行所选场景，默认运行第一项。按划分运行时不能改写固定参数。省略划分可手动选场景。划分适用于 benchmark 命令和控制台，不会过滤历史训练数据或独立运行的 RSI 实验。

`list` 每行列出一个场景、可选参数和缺失路径。默认的 `smoke` 不调用模型，`smoke_passed` 只表示仿真和机器人接口通过检查。`serve` 在本机回环地址开放机器人接口，`ego` 连接对应的 Steward 本体并打印 Ego API 地址。两者均可用 Ctrl+C 停止。ALOHA 只支持 `smoke` 和 `serve`。安装对应本体、配置 Ego profile 和模型访问后，`agent` 会派发一条任务指令，再从 `eval.json` 读取评测器给出的布尔值 `success`，只有评测成功才记为 `passed`。`--bench-timeout` 默认 900 秒，限制冒烟测试或机器人启动时长。每次启动都会打印本次在 `<root>/batches/benchmarks` 下的独立目录，内含 `run.log` 和 `result.json`。

新增 benchmark 时，独立安装适配器、Python 环境和资产，参照 [13 个示例](config/examples/benchmark-scenes.toml) 在 `scenarios/*.toml` 中添加文件，写入 `version = 1` 和唯一的 `[scene.NAME]`。填写 `body`、`python`、`port` 和 `smoke`，在 `requires` 中列出依赖路径，在 `params` 中用字符串声明参数默认值。命令数组和 `env` 可引用参数及 `{root}`、`{python}`、`{body}`。命令从安装目录运行。冒烟测试通过环境变量接收 `PORT`、`OUT`、`PYTHON` 和 `STEWARD_BODY`，成功时向 `$OUT/smoke.json` 写入 `{"pass":true}` 并以零退出。启动器会给机器人服务命令追加 `--port` 和 `--out`。服务就绪后须打印 `robot port up on 127.0.0.1:PORT`，并在 `/identity` 返回匹配的 `embodiment`。要支持智能体评测，还需在 `eval.json` 中提供 `lang` 或 `instruction` 及当前评测结果。

## Merom 全屋场景

`merom-house` 加载随包提供的 `phyagentos_assets_new` 优化版全屋布局。环境使用米和 Z 轴向上坐标，包含 132 个固定实体和 1,163 个独立碰撞部件：105 个物体、15 段墙和 12 块地板。物体类别标明家具和物品种类；所有导入刚体保持固定。Cobot Magic 机器人从客厅 `(1.7, 7.2, 0)` m 处开始，朝向沙发一侧的 +Y 方向。计入踢脚线后，10 处门洞的净宽为 0.99–1.61 m。感知系统分别识别门洞两侧的墙段和上方的门楣，导航地图保留通行开口。不需要原始 USD 文件或 USD 解码器。

底盘中心须停在 X 为 1.50–1.90 米、Y 为 8.25–8.55 米的区域内，线速度不超过 0.02 米/秒，角速度不超过 0.05 弧度/秒，持续 0.25 秒。

安装后，在本目录运行：

```sh
.venv/bin/steward --root var/merom-wide-doors up --scenario merom-house --phase phase0 --freeze-idle --wca-port 7460 --robot-port 0 --api-port 0 --no-dispatch-task --segmentation-config '' --world-harness '' --robot-harness ''
```

打开输出的控制台地址。每次加载已发布的房屋都使用当前 SFS 文件。[本地资产清单](src/steward/assets/merom_house/manifest.json)记录本地构建所用的源文件哈希、坐标约定和几何数量。房屋保留优化后的工作台、桌下开放空间、分块碰撞代理和金黄色吐司。

在控制台本体选择框中选择 Cobot Magic 或 Steward，选择 `merom-house` 并点击**加载**，即可让对应本体从客厅位置开始。命令行对应参数为 `--body cobot-magic` 或 `--body steward-bot`。切换本体会开启新 Episode。已有数据目录保留保存的场景，包括旧的不含机器人或未标注语义的副本；上述命令使用独立目录安装当前资产包。

`up` 启动 Ego Runtime，将其感知报告和视图接入控制台。每个 Episode 的首个成功感知结果立即上报，启用 `--freeze-idle` 时也如此；后续报告保持配置的周期，空闲等待不会触发动作的 60 秒超时。勾选预览下方的 **World：物体标签** 和 **Ego：物体标签** 即可显示类别名称。任务角色未知时仍显示感知类别。Phase 0 提供理想检测；召回率以全屋 105 个物体为分母，包括相机视野外的其他房间。这些指标不代表学习式视觉模型的识别准确率。

本地网格几何在视觉或碰撞列表中使用 `kind: "mesh"` 和文件 `ref`，可选网格 `scale`；带 UV 的网格可用 PNG 或 JPEG `textureFile`。碰撞网格要求 `link.inertial.value` 提供正数 `mass`、三个正数 `diagonal` 惯性矩和 `pose`；视觉网格不参与碰撞，也不增加质量。

## 导入 MJCF 物体

`import-mjcf` 把一个 LIBERO 或 RoboCasa MJCF 格式的刚体物体转换为资产库中的资产，保留带贴图的视觉网格和源资产自带的碰撞分解（盒子或凸网格）。在 `steward/` 下：

```sh
.venv/bin/steward import-mjcf assets/open-objects/robocasa/lightwheel/kettle/Kettle003/model.xml --name robocasa-kettle \
  --category kettle --mass 0.8 --affordance graspable --affordance container \
  --attribution 'RoboCasa lightwheel objects' --license CC-BY-4.0
.venv/bin/steward compose-scene my-kitchen.json
.venv/bin/steward world --scenario my-kitchen
```

导入在 `var/steward/imports/<name>/` 下写入 `template.json`、复制的网格与贴图以及 `report.json`，再把资产连同预览图发布到资产库。已存在的名称会被拒绝；网格引用是绝对路径，目录不要移动。源文件含关节、旋转的 body、非四元数朝向，或除视觉网格、盒子/网格碰撞以外的几何时会被拒绝，且不写任何输出。模板原点位于视觉包围盒中心正下方、最低碰撞点的高度。质量取给定值，惯性按视觉包围盒的均匀长方体估计，源接触参数由 `--friction` 替代。用 `--license` 和 `--attribution` 记录源许可与署名；LIBERO 和 RoboCasa 资产均为 CC BY 4.0。

`compose-scene` 与 World Harness 一样摆放资产库中的资产：每个实体给出 `asset`，以及 `at` 或带 `offset` 的 `on`，场景必须通过稳定性检查。可选的 `scenario` 对象（含 `robots` 和 `task`）会保存同名场景任务：

```json
{"name": "my-kitchen",
 "entities": [{"id": "w:room", "asset": "kitchen-room", "at": {"x": 0, "y": 0}},
              {"id": "w:counter-1", "asset": "counter", "at": {"x": 0, "y": 2.18}},
              {"id": "w:kettle", "asset": "robocasa-kettle", "on": "w:counter-1", "offset": [-0.5, 0]},
              {"id": "w:robot-1", "asset": "steward-bot", "at": {"x": -1.8, "y": -1.2}}],
 "scenario": {"robots": ["w:robot-1"], "task": "把水壶放到桌上。"}}
```

厨房资产需先运行 `build-kitchen` 生成。[assets/open-objects](assets/open-objects/README.zh.md) 收录了十个 LIBERO 和 RoboCasa 物体，以及一次导入全部物体的脚本。`phase1-sam` 词表包含 kettle、pot、tray 和 basket。

## 导入 USD 机器人

随仓库提供的 [AgileX 资产](assets/agilex/README.zh.md) 无需转换即可运行；下面的步骤用于重新转换并检查源模型。可选的 `usd` extra 使用 MuJoCo 4.0 的原生 OpenUSD 解码器。在独立的 Python 3.12 环境中安装它，以保留常规仿真环境。从仓库根目录运行：

```sh
uv venv --python 3.12 steward/var/usd-env
uv pip install --python steward/var/usd-env/bin/python -e './steward[usd]'
steward/var/usd-env/bin/steward import-usd steward/assets/agilex/robot.usd --name agilex-usd \
  --meters-per-unit 1 --orient-joints --fixed-base \
  --bound-mass 0.001 --bound-inertia 0.000001 --inertia-from-bounds --drive-frequency 5
steward/.venv/bin/steward world --scenario agilex-usd --phase phase0 \
  --wca-port 7450 --robot-port 7460 --ego-api '' --world-harness '' --robot-harness ''
```

打开 `http://127.0.0.1:7450/console`。导入会创建带地面的检查场景，并将 `template.json`、二进制网格和 `report.json` 写入 `var/steward/imports/<name>/`。已有名称会被拒绝。网格引用使用绝对路径，因此应保留该目录的位置。查看结果也支持 MuJoCo 3.17，不再读取源 USD。源文件始终不会被修改。

示例选项用于提供的 AgileX 资产：文件将米制几何数值标记为厘米，一个底盘关节方向相反，且缺少惯量。质量和惯量下限、均匀盒体惯量估算以及 5 Hz 临界阻尼驱动均为显式仿真近似，会记入报告。正确编写的资产可省略这些选项；依赖动力学结果前应检查报告。驱动在启动时保持导入的静止姿态，不执行 USD 中的驱动目标。

导入器支持一棵刚体机器人树，包括固定、旋转和平移关节、网格与基本几何体、力式位置驱动以及标量 PhysX mimic 联动约束。转换保留关节限位、枢轴和显式惯量。网格碰撞使用 MuJoCo 凸包。着色网络、贴图和相机不会转移；缺失的 MDL 着色器会记入报告，缺失的几何依赖则会中止导入。闭环和不支持的动力学会被拒绝。通用导入不会自动分配任务控制器；可通过机器人端口的 `/command` 接口按名称驱动关节。提供的双 Piper 模型另有已注册的适配器 `agilex-usd`，使用方式如下。


在任务场景中启动随仓库提供的 `agilex-usd` 本体：

```sh
steward/.venv/bin/steward up --scenario cobot-table --body agilex-usd --phase phase0 \
  --speed 1 --no-dispatch-task
```

打开 `http://127.0.0.1:7400/console`，在本体选择器中选择 **AgileX USD 双 Piper**。也可用它替换厨房场景中的机器人。`up` 会启动其 Ego Runtime；导航、抓取和放置使用与其他本体相同的预测回执和技能 API。原始导入检查场景仍独立保留，不注册为可执行任务的本体。

[USD 独立配置](config/agilex-usd.toml) 管理导入机器人的伺服增益和原始 `lift_home`、平面 `[base]` 驱动、`[cameras.head]`/`[cameras.wide]` 内参与安装位置、`[arm]` 展开与 IK 参数、`[motion]` 执行参数、`[trajectory]` 接近与恢复路点及重试上限，以及 `[planning]` 回执参数。可用 `STEWARD_AGILEX_USD_CONFIG` 指定本地 TOML，逐项覆盖；省略的字段使用仓库附带的 USD 默认值。模板路径相对声明它的文件解析。已有扁平配置仍受支持；提供 `arm_effort` 而省略 `finger_effort` 时，夹爪沿用手臂的力限。未知字段、类型错误、非有限数值、无效范围以及超过驱动限速的底盘速度会在启动前被拒绝；模板缺失或不兼容也会明确报错。

`lift_home` 和原始 `/command` 关节目标使用 USD 坐标（约 `[-0.6, 0]` 米）；共享 Ego 机械臂的虚拟 `lift` 表示 TCP 离地高度。默认原始初始位置仍为 `-0.45` 米。两臂启动和归位时的关节角度均为零；`arm.deploy_joints` 是中间工作姿态和 IK 初始解，不是启动姿态。关节限位、TCP 偏移和安装变换来自导入模型。依赖工作空间的工作高度与退出高度由该模型的 IK 计算，不从简化机器人复制。

Piper 的 TCP 反馈来自实测编码器，包含横向偏移和伺服滞后，不以目标位置替代测量。向支撑面放置时，仅在 `motion.release_settle_s` 内确认实测高度和伸距进入 `motion.release_joint_tol`（Piper 配置为 8 毫米）后才打开夹爪。反馈缺失或等待到期会使任务失败并保持夹持。释放成功本身不证明物体最终由目标表面支撑，任务测试还会核对最终世界状态。

普通表面放置后，机械臂按运动策略撤回，底盘退离后才降低到收拢高度，以保持撤离过程中的桌面间隙。两种 Piper 本体使用 `PiperMotionPolicy`：接近把手时，若下降伸距会将手指置于柜体上方，底盘先退开并留出 `trajectory.handle_lower_clearance` 再下降。释放把手后，机械臂先升到由自身模型计算出的工作高度再缩臂，随后底盘退离，机械臂降低到收拢高度，以避开简化 Cobot 在收拢高度的短伸距 IK 不可达区。滑台机器人使用 `PlanarMotionPolicy`，不执行关节臂的下降前退让或绕行工作高度。

对于柜体顶板下方的抽屉内容物，AgileX 通过 `planning.drawer_entry_pitch`、`drawer_grasp_raise`、`drawer_grasp_backoff` 和 `drawer_entry_backoff` 配置倾斜的前侧抓取点及下降间隙。规划使用本体的工作高度，并从抽屉开口正面接近。闭合高度必须同时满足 IK 工作空间和物体顶部的抓取范围。机械臂先稳定倾斜姿态，从抽屉露出部分的中部下降，再斜向接近抓取点；下降间隙以柜体前缘为基准。抓住后先退出顶板覆盖区再抬升。已露出顶板的抽屉内容物沿用普通接近路径。

Phase 0 从盒沿抓取可倾倒容器；空心中心不能与盒内拼图竞争抓取候选。倒料规划根据容器相对工具的姿态，检查其偏离世界竖直方向的倾角是否达到 `planning.pour_roll_min`，不能仅检查腕部滚转角。Piper 默认请求腕部滚转 2.3 弧度：以 1.05 弧度工具俯仰抓住竖直容器时，容器倾角约为 1.83 弧度；腕部滚转 1.9 弧度时则只有约 1.57 弧度。每条候选轨迹仍须通过连续可达性检查。回执提供 `containerTilt`，物理任务测试仍要求内容物实际离开盒子并落到桌面。

适配器保留 USD 网格、惯量和手指联动，添加抓取点，并将移动底盘映射为轮子关节固定的平面位置控制。两个仿真 RGB-D 视角安装在 `top_camera_link` 上并随升降运动，其标定不来自 USD。编辑此配置不会改变 `cobot-magic` 或其旧控制器。两种本体都使用共享 Ego Runtime；Phase 0 使用理想附着，不依赖夹爪接触抓取。该配置支持仿真任务，不提供真机控制或经过验证的轮式动力学。其增益和任务容差是仿真参数，不保证抓放成功。

运行装配位于 [`ego/agilex.py`](src/steward/ego/agilex.py)；`prepare_body` 从同一份配置快照生成模型、控制器和策略。两种 Piper 本体共享 [`piper_arm.py`](src/steward/ego/piper_arm.py)、[`piper_ik.py`](src/steward/ego/piper_ik.py)、ESim 和 SkillExecutor。可注入的 [`MotionPolicy`](src/steward/ego/motion_policy.py) 负责停靠后的机械臂准备、接近、把手接近、搬运抬升前的撤离、放置和释放把手后的退离、撤臂及失败恢复；执行器负责技能顺序、计时、取消和任务结果。接近把手时的下降失败会先记入当前任务日志，再尝试恢复。IK 自碰撞连杆分组可通过 [`SelfCollisionPolicy`](src/steward/ego/collision_policy.py) 注入；USD 装配从自身模型选择障碍连杆。原有 `cobot_arm` 与 `ik.CobotIK` 导入路径仍可用。机器人端口通过 `GET /identity` 提供本体身份，CLI 在启动 Ego 前核对。旧 `CobotEgoRuntime`、`CobotSkills` 和 Cobot 脚本任务只接受 `cobot-magic`；导入模型应使用 `steward up --body agilex-usd`。

本地资产集成测试命令为 `STEWARD_TEST_AGILEX_USD=1 steward/.venv/bin/python -m pytest -q steward/tests/test_agilex.py`。它通过 Ego API 导航、抓起碗并放到桌面另一处，最后核对世界坐标。运动学测试夹具包含源关节数据，以小盒体替代网格；集成测试使用随仓库提供的网格，因完整物理任务耗时较长，需显式启用。

同一资产开关还会启用 [`test_agilex_physics.py`](tests/test_agilex_physics.py)，验证原生肩高、原始升降行程、相机外参、手指联动、多个姿态下的网格遮罩覆盖，以及从记录的释放姿态撤离后物体仍由桌面支撑、从记录的停靠姿态下降时避开柜体并实际拉开抽屉，以及存在小幅感知误差时仍抓住正确的抽屉物体。[`test_cobot_ego.py`](tests/test_cobot_ego.py) 经各本体的正式运行装配执行共享任务断言；未启用开关时会跳过真实 USD 参数。[`test_body_retreat.py`](tests/test_body_retreat.py) 为三种本体验证表面支撑、抽屉打开与关闭、最终收拢姿态和观察位置，以及释放保护。轻量 IK 对照使用相同物理肩高，原生初态检查则保留 USD 配置自身的初始升降位置。

## RoboCasa365 中的 PandaOmron

四个场景共用一个带版本的资源包。列举场景只读取随代码发布的目录。首次加载时，Steward 从基准根目录下的 `sources/steward/assets/robocasa365/` 读取资产，根目录依次取 `--bench-root`、`STEWARD_BENCH_ROOT` 和 `/mnt/sfs_steward/steward-benchmarks`。显式指定的根目录必须包含匹配版本。默认挂载盘没有匹配版本时，Steward 会下载资源包到基准缓存并校验。请将四个场景目录、`resources/`、来源说明与许可证放在一起。所有厨房的 Ego 都会读取开柜门场景中的机器人模型。

仅更新厨房包时，使用 Python 3.11 或更高版本，在基准根目录执行 `python /path/to/steward/scripts/build_benchmark_downloads.py --kitchens-only /tmp/kitchen-release`。请使用新的输出目录。校验生成的压缩包，将可读的 `<sha256>.zip` 放入 `downloads/`，确认可以下载后再用生成的索引替换 `src/steward/benchmark_downloads.json`。保留旧版本压缩包，供仍使用旧索引的客户端读取。

[原生 PandaOmron Ego Runtime](src/steward/ego/pandaomron.py) 负责后台观测、导航凭据和 S0 任务，感知由 Universal Ego 提供。

在无桌面的 Linux 服务器上，从 `steward/` 目录启动已安装的 RoboCasa365 场景。

```sh
MUJOCO_GL=egl .venv/bin/steward up --scenario robocasa365-open-cabinet --phase phase0
```

控制台可加载开柜门、收拾剩菜、装洗碗机和煮咖啡四个场景。每个场景都载入原生 MuJoCo PandaOmron 模型和三路相机。进程内策略在当前 `WorldSim` 上调用 `sim.step_pandaomron(action)`。12 维动作依次为末端 XYZ 位移增量、旋转向量增量、夹爪、底盘前向／侧向／偏航、躯干高度增量和控制模式。在已恢复且空闲时不推进物理的场景中，每次调用推进 50 毫秒仿真并返回动作后的 14 维策略观测。Console 通过通用 Ego API 显示 Ego State。 通用 Ego API 也提供坐标导航。用 `x`、`y` 和可选的弧度制 `yaw` 预测 `navigate`，再执行返回的凭据。原生 Robot Port 通过 S0 跟踪路点，并保持机械臂和夹爪的设定值。参见[资产来源说明](assets/robocasa365/NOTICE.md)。

在控制台 World State 工具栏选择 **Flat · 平涂** 或 **Textured · 贴图**，即可实时切换预览材质。当前 Episode 和机器人相机继续按原有配置运行。

## 与 DeepSeek Harness 一起运行

```sh
echo 'DEEPSEEK_API_KEY=sk-...' > .env     # 已被 Git 忽略，运行脚本自动加载
.venv/bin/steward up                      # WCA :7400，机器人端口 :7410，Ego API :7420；场景任务自动交给 Ego Harness
.venv/bin/steward up --phase phase1-sam   # 机器人用 SAM 3.1 自行分割 RGB-D（设置在 config/segmentation.toml）
./scripts/setup-dsh-profiles.sh           # 构建插件，创建 ego、world、world-task profile
./scripts/run-ego.sh "把杯子放到桌上"       # 机器人智能体
./scripts/run-world.sh "按描述构建一间厨房……"  # World Harness 一次性任务
./scripts/run-world.sh --port 3091        # World Harness 浏览器界面
./scripts/install-desktop-app.sh          # 在桌面安装 Steward.app：选场景后启动世界、Ego Harness 并打开控制台
.venv/bin/steward services                # 检查远程感知服务（SAM 3.1、NovelAnything、NVS、SLARM）是否可达
```

如需录制 两种模式下的 RSI 决策，在启动前将 `STEWARD_DECISION_TRACE_DIR` 设为私有目录的绝对路径。未设置时关闭录制。每个会话新建一个目录。`run.jsonl` 的可选标签来自 `STEWARD_CODE_VERSION`、`STEWARD_POLICY_VERSION`、`STEWARD_EXPERIENCE_VERSION` 和 `STEWARD_PERCEPTION_MODE`，未设置时记为 null。

按 turn、step、attempt 关联 `requests.jsonl` 和 `responses.jsonl`。读取独立系统提示时，也要按顺序保留消息中的系统提示。图片块按输入顺序引用 `images/<sha256>`。在 `tools.jsonl` 中按调用 ID 配对调用和结果，按父调用 ID 关联嵌套调用。排除标记为不完整的请求、未配对的尝试和缺少 `turns.jsonl` 结束记录的轮次。

录制点位于 DSH 内部，早于 Provider 序列化和代理追加 World-ICL 等内容。插件跳过私有推理块和认证元数据。复用前仍需检查自由文本、工具参数和图片中的敏感信息。

控制台按场景顺序选择第一个已确认 Ego API 身份的机器人。控制台名称、首轮任务指引和控制请求都使用同一个绑定。机器人、运行时实例或上报能力变化时，下一次任务会开启新会话。外接 API 的要求见 [Ego API 身份信息](../docs/upgrade-guide/v0.2.2-alpha.2/steward-ego-identity/guide.zh.md)。

## Git 版本 A/B 测试

从仓库根目录使用，在 [A/B 配置 TOML](config/examples/batch-ab.toml) 中填写 `[a].commit` 和 `[b].commit`。两个提交都需支持 `steward batch`。运行器将两个提交分别导出到临时目录，并验证两组使用相同的场景、种子和时限。

```sh
steward batch-ab --config steward/config/examples/batch-ab.toml --dry-run
```

去掉 `--dry-run` 后，两组会顺序复用本机已安装的 Ego Harness。两个提交的 `steward/dsh` 必须与其一致。默认选择训练集和验证集。设置 `splits = ["validation"]` 可只跑验证集。结果在数据根目录的 `ab/` 下按场景配对写入 `report.json`。

## CI 测试集

在 `master` 分支保护中，将提交状态 `steward checks passed` 设为合入必需项。[Steward CI 服务器](ci/README.zh.md)通过 GitHub Webhook 接收 PR 和合并队列事件。只有 core、toy 测试集和真实 SAM 检查全部通过，且没有跳过或预期失败的用例，服务器才会报告成功。

[core 测试清单](tests/core_tests.json)覆盖 HTTP 和运行时接口、场景加载、仿真推进、任务下发、感知阶段及机器人资产，包括随库提供的 AgileX 网格。ARM64 服务器使用 Mesa 软件 EGL 进行离屏渲染，在断网容器中模拟 x86-64 环境运行原生 USD 导入测试。toy 测试集运行[装配测试清单](tests/assembly_profile_tests.json)中的专用用例。

真实 SAM 检查会向[配置中的 SAM 服务](config/perception-services.toml)发送一张合成图，要求 Steward 客户端解码出尺寸与原图一致的非空掩码。客户端在请求掩码时还会请求提示词标签和置信度分数。服务不可达或响应不兼容都会阻止合入。基础测试也验证 Python NovelAnything 客户端调用 `/api/health` 并要求响应明确报告就绪。

每次收到 PR 时，服务器还会使用 DeepSeek 和 SAM 运行 [6 组共 36 个 v2.2 样例](ci/README.zh.md)。将独立的 `Steward extensions` 状态保留为可选项，其结果不影响合入必需检查。

[手动触发的 x86-64 工作流](../.github/workflows/ci-steward.yml)将 `Steward extensions` 分为四组并行运行，分别覆盖 Cobot Magic 任务、AgileX USD 任务、家务和拼图、其余 Python 扩展测试。最后一组还运行 RSI、Steward Harness 和 Skill 测试。分支保护将这四组检查设为可选。使用真实 SAM 的定位实验和真实 Skill 测试仍需手动启用。

## Windows

Windows 上使用同样的命令：`uv sync` 把 `steward` 可执行文件装在 `.venv\Scripts` 下，每个 `.sh` 脚本都有同名、同参数的 PowerShell 版本。如果 PowerShell 拒绝运行未签名脚本，先执行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

```powershell
uv sync
.venv\Scripts\steward up --phase phase1-sam
.\scripts\setup-dsh-profiles.ps1          # 构建插件，创建 ego、world、world-task profile
.\scripts\run-ego.ps1 "把杯子放到桌上"      # 机器人智能体
.\scripts\run-world.ps1 --port 3091       # World Harness 浏览器界面
.\scripts\check.ps1                       # Python 测试、DSH 插件编译与测试、组合配置快照比对
.\scripts\install-desktop-app.ps1         # 在桌面创建 Steward 快捷方式：选场景后启动世界、Ego Harness 并打开控制台
```

桌面启动器的日志写在 `%LOCALAPPDATA%\Steward\Logs`；macOS 上写在 `~/Library/Logs/Steward`。

`ego` profile 是机器人的 Ego Harness，只能经 Ego API 感知与行动，shell、文件、网页等通用工具已禁用；`world` 与 `world-task` profile 是 World Harness，经世界控制接口构建资产、组合场景、控制 Episode。机器人与世界使用不同的 `DSH_HOME`。

### 本机 benchmark 安装

在 Windows 上使用 64 位 Python 3.11 和已发布的目录。保持 `STEWARD_BENCH_ROOT` 未设置，省略 `--bench-root`。在 `/console` 选择集合，按页面提示在 Steward 终端运行安装命令，完成后刷新目录。命令将所选仿真器的 Python 依赖安装到 `~/.cache/steward/windows` 或 `$XDG_CACHE_HOME/steward/windows` 下的独立环境。LIBERO 和 LIBERO-PRO 共用一个环境。当前解释器已具备所需模块时，适配器也可直接使用它。

```powershell
steward benchmark install --benchmark libero
steward up --scenario bench:libero --split train --index 0 --bench-mode smoke
```

**启动预览**会打开所选仿真器。**场景自检**会独立运行一局，检查机器人身份、RGB-D 画面、机械臂动作和评测记录。两者都不调用模型。首次启动会下载并校验该集合的共享资源。准备期间停止会保留已下载完成的分包。确认运行智能体后，Steward 从适配器读取任务和最终成功标记。感知优先使用仿真器提供的匿名实例掩码，其余 RGB-D 画面使用本机深度聚类。预览和自检不计入任务成功数。

| 集合 ID | Windows 环境要求和限制 |
|---|---|
| `metaworld`、`libero`、`libero-pro`、`vlabench` | 使用原生 OpenGL。VLABench 还会从 GitHub 安装经校验的运动规划器。 |
| `libero-plus` | 安装带 DLL 的 64 位 ImageMagick，在安装依赖和启动前将 `MAGICK_HOME` 指向其安装目录。 |
| `aloha` | 仅支持预览、自检和机器人端口。 |
| `calvin` | 从源码编译 PyBullet 需要 MSVC C++ 生成工具和 Windows SDK。 |
| `maniskill3` | 使用 Vulkan 驱动和 CPU 仿真。SAPIEN 缺少 Pinocchio 时，控制器使用自身的 Torch 逆运动学求解器。 |
| `robocasa` | 适配器使用厨房资产要求的 MuJoCo 和 NumPy 版本。空闲时间也会消耗仿真步数。 |
| `molmospaces` | 实验性支持。运行智能体前，请先对已安装的场景执行自检。 |
| `maniskill2`、`simplerenv`、`robotwin` | Windows 可浏览，请在有对应 SAPIEN 2 或 MPLib 版本的 Linux 主机上启动。 |

## 目录

| 路径 | 内容 |
|---|---|
| `src/steward/scene` | WS 与 ES 共用的 SceneState、校验器、MJCF 转换 |
| `src/steward/assets`、`authoring` | 资产生成、校验、预览、资产库；场景与 Scenario |
| `src/steward/world` | WSim 与 Steward 主机（WCA、机器人端口） |
| `src/steward/ego` | Ego Runtime：估计器、ESim、技能、Ego API |
| `src/steward/observer` | ES 与 World State 的对比评估 |
| `dsh/` | DeepSeek Harness 插件与 bundle（锁定 `@deepseek-ai/dsh@0.2.1-rc.3`） |
| `scripts/` | profile 创建、检查、多种子回归 |
| `config/perception-services.toml` | 远程感知服务清单（地址、健康检查、接口），见 steward.md 13.7.6 |
| `config/segmentation.toml` | `phase1-sam` 的机器人侧分割设置：词表、阈值、裁剪与语义融合，见 steward.md 13.7.7 |
| `compat/snapshots` | 组合配置快照 |

运行数据写入 `var/`，不纳入版本管理。
