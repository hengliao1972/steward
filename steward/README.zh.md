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
.venv/bin/steward shuttle --api http://127.0.0.1:7420 --steps 0   # 在餐桌、柜子、餐边柜之间循环搬运
./scripts/check.sh              # Python 测试、DSH 插件编译与测试、组合配置快照比对
.venv/bin/steward build-kitchen # 机器人模型改动后（如头部加装的广角相机）重建默认场景
```

在 **World State** 旁的 **包围盒** 列表选择物体，即可显示随物体转动的虚线包围盒。使用 **碰撞体** 可以用青色线框查看所选物体当前生效的 MuJoCo 碰撞几何。

点击任一预览面板或用 Tab 聚焦：WASD 水平移动共用视角，Shift 加速，拖动原地转头，滚轮缩放。松开按键、焦点离开预览或按 Escape 停止移动，预设视角可回到场景中心。这些操作不移动机器人或其传感器相机。

控制台的“当前思考”为每个分块标明模型步骤，用分隔线区分正文和后续工具调用，并突出最近一步。突出显示表示最近记录的步骤，不代表模型仍在生成。每段不超过2000字符时原样显示，超出时保留末尾2000字符、标明已截断，并提供展开／收起入口。全文通过 `GET /console/thinking?robot=<id>&entry=<id>` 按需读取；同一记录的展开状态在轮询刷新时保留，离开可见记录窗口后清除。读取失败保留预览并提供重试；场景重置后，旧会话也不能通过全文接口读取。

聊天回合预算包含向 Harness 进程发送提示词的时间。操作员取消机器人回合时，Steward 会先请求停止动作，再交还机器人控制权。

机器人头部有两台 RGB-D 相机：`head_camera` 看前方，`wide_camera` 是短焦广角相机，看身前台面与夹爪；两台都进入感知，见 [steward.md 13.8](../steward.md#138-机器人本体的双相机)。

在 `phase1-sam` 下，控制台的「SAM 分割结果」面板显示每台相机最近完成的感知关键帧，叠加彩色实例掩码、类别分数和采集时的仿真时间。结果取自合并和裁剪后的 SAM 输出，不含深度补充和剥离；实例编号仅属于本帧，不是持久轨迹编号。读取预览不会调用 SAM。分割失败时保留最近完成的图像并显示错误；切换感知模式或重置 Episode 时清空。`GET /ego/segmentation?camera=head_camera` 提供预览，由 `/console/segmentation?robot=w:robot-1&camera=head_camera` 转发；`after=<frame-id>` 省略未变化的图像像素。

`cobot-magic` 的 `ego_predict` 接受 `arm: "L"` 或 `arm: "R"`：预测使用对应臂的几何，执行收据时选择同一物理臂及夹爪。省略 `arm` 会沿用工作臂，初始为 L。预测不会切换正在执行的技能。每个夹爪独立保留持物；换臂前需要释放抽屉把手。单臂本体拒绝显式选臂。

Cobot 头部相机光心位于底盘中心前方 0.33 m，超出升降机构碰撞盒前沿；相机标定固定于底盘，升降机构经过相机高度时仍可检测桌面物体。已有 Cobot 场景需重新生成以采用此安装位置；历史相机证据沿用其已记录标定。

在 `phase1-sam` 中，Cobot 任一夹爪的开合、持物或持把手状态变化都可以触发近景相机关键帧。两次分割帧之间，机器人自身状态更新保留双夹爪反馈，持物随夹持它的机械臂移动。

`cobot-magic` 左右臂 joint1～joint6 初始角度均为 0 弧度，夹爪初始张开。`cobot-magic` 夹爪使用简化的掌体、导轨、滑块与手指几何。手指沿工具轴延伸，对称张开时内侧开口最大为 100 mm；抓取点位于两侧指垫之间、指尖后方 5 mm。这些显示几何不代表厂家 CAD，也不提供接触式抓取。

`cobot-magic` 双臂和升降机构的几何采用厂家 `robot.usd` 数据；[本体配置说明](embodiments/cobot-magic.yaml)记录坐标映射、单位假设和保留的仿真近似。运行时资产由 `src/steward/assets/cobot.py` 生成，说明性 YAML 不直接驱动资产。已有场景及原始升降指令的调整见[迁移说明](../docs/upgrade-guide/v0.2.2-alpha.2/cobot-lift-coordinates/guide.zh.md)。

AgileX 在停靠成功前保持机械臂姿态。放置规划检查目标腕姿及从实测关节状态出发的 IK 连续性，但不代替完整碰撞或动力学规划。操作成功且双手空闲时，双臂各六个关节归零后任务才完成，升降轴和夹爪开度保持不变。任一手持物或抓着把手时不归位；失败和停止也不启动归位。归位失败与已完成的动作分别报告。

传入 `--misnames-config ''` 会禁用名称映射。缺少映射时切换到 `phase0-misnamed` 会被拒绝，当前世界和后续 Episode 保留原感知级别。

## Merom 全屋场景

`merom-house` 加载随包提供的 `phyagentos_assets_new` 优化版全屋布局。环境使用米和 Z 轴向上坐标，包含 132 个固定实体和 1,163 个独立碰撞部件：105 个物体、15 段墙和 12 块地板。物体类别标明家具和物品种类；所有导入刚体保持固定。Cobot Magic 机器人从客厅 `(1.7, 7.2, 0)` m 处开始，朝向沙发一侧的 +Y 方向。计入踢脚线后，10 处门洞的净宽为 0.99–1.61 m。感知系统分别识别门洞两侧的墙段和上方的门楣，导航地图保留通行开口。不需要原始 USD 文件或 USD 解码器。

安装后，在本目录运行：

```sh
.venv/bin/steward --root var/merom-wide-doors up --scenario merom-house --phase phase0 --freeze-idle --wca-port 7460 --robot-port 0 --api-port 0 --no-dispatch-task --segmentation-config '' --world-harness '' --robot-harness ''
```

打开输出的控制台地址。场景也会出现在控制台场景选择器中，首次加载时安装。网格解压到指定数据目录；后续加载会保留已有场景编辑。[资产清单](src/steward/assets/merom_house/manifest.json)记录源文件哈希、坐标约定和几何数量。资产包保留优化后的工作台、桌下开放空间、分块碰撞代理和金黄色吐司。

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

控制台按场景顺序选择第一个已确认 Ego API 身份的机器人。控制台名称、首轮任务指引和控制请求都使用同一个绑定。机器人、运行时实例或上报能力变化时，下一次任务会开启新会话。外接 API 的要求见 [Ego API 身份信息](../docs/upgrade-guide/v0.2.2-alpha.2/steward-ego-identity/guide.zh.md)。

## Git 版本 A/B 测试

从仓库根目录使用，在 [A/B 配置 TOML](config/examples/batch-ab.toml) 中填写 `[a].commit` 和 `[b].commit`。两个提交都需支持 `steward batch`。运行器将两个提交分别导出到临时目录，并验证两组使用相同的场景、种子和时限。

```sh
steward batch-ab --config steward/config/examples/batch-ab.toml --dry-run
```

去掉 `--dry-run` 后，两组会顺序复用本机已安装的 Ego Harness。两个提交的 `steward/dsh` 必须与其一致。默认选择训练集和验证集。设置 `splits = ["validation"]` 可只跑验证集。结果在数据根目录的 `ab/` 下按场景配对写入 `report.json`。

## CI 测试集

在 GitHub 的 `master` 分支保护中，将 Actions 检查 `steward checks passed` 设为 PR 合入必需项。[默认测试清单](tests/core_tests.json)选取 Steward 的 HTTP 和运行时接口、内置场景、感知阶段及机器人资产用例，包括随库提供的 AgileX 网格和原生 USD 导入。toy 测试集运行[装配测试清单](tests/assembly_profile_tests.json)中的专用用例。两个测试集和真实 SAM 检查都必须通过，跳过或预期失败也会阻止合入。

基础场景测试检查加载、仿真推进、任务下发和框架行为。机器人扩展功能和 Skill 执行用例在 `Steward extensions` 中运行。Python 测试套件在 Ubuntu 上使用 Mesa 软件 EGL 进行离屏渲染，并加载原生 USD 插件。

真实 SAM 检查会向[配置中的 SAM 服务](config/perception-services.toml)发送一张合成图，要求 Steward 客户端解码出尺寸与原图一致的非空掩码。客户端在请求掩码时还会请求提示词标签和置信度分数。服务不可达或响应不兼容都会阻止合入。基础测试也验证 Python NovelAnything 客户端调用 `/api/health` 并要求响应明确报告就绪。

`Steward extensions` 独立报告必需清单之外的 Python 用例、RSI、Steward Harness 和 Skill 的测试结果。该检查在分支保护中设为可选。使用真实 SAM 的定位实验和真实 Skill 测试仍需手动启用。[Steward CI 工作流](../.github/workflows/ci-steward.yml)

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
