# Steward robot port 适配集

[English](README.md) | 中文

每个 port 启动对应 benchmark 的一个官方回合，并在其上提供 Steward 的 robot-port HTTP 接口（`/identity`、`/sensors`、`/sensors/kinematics`、`/sensors/rgbd`、`/command`、`/clock/wait` 等）。场景、机器人、物理、控制器、相机、任务与成功判定均保持 benchmark 原样。

| Benchmark | Port | 身体档案（`steward ego --body`） | 回合参数 | 官方观测 | 官方动作 |
|---|---|---|---|---|---|
| CALVIN（env D） | `calvin_port.py` | `calvin-panda` | `--jobs jobs.json --job <task>__r<k>`（`task_D_D` 验证集初始状态） | `static` 200x200 | 绝对 TCP 位姿 + 夹爪（`robot.apply_action`），官方单步限幅 |
| LIBERO | `libero_port.py` | `libero-mounted-panda`（`libero_object` 用 `libero-mounted-panda-floor`） | `--suite --task-id --init`（官方初始状态） | `agentview`、`robot0_eye_in_hand` 640x480 | `OSC_POSE` 增量 + 夹爪 |
| LIBERO-Plus | `libero_plus_port.py` | `libero-mounted-panda`（地面、客厅和书房使用各自的相机安装位置） | `--suite --task-id --init`（官方扰动任务与初始状态） | `agentview`、`robot0_eye_in_hand` 640x480 (Sensor Noise 128x128) | `OSC_POSE` 增量 + 夹爪 |
| LIBERO-PRO | `libero_pro_port.py` | `libero-mounted-panda`（地面、客厅和书房使用各自的相机安装位置） | `--suite --task-id --init`（`*_lan`、`*_object`、`*_swap`、`*_task`、`libero_pro`） | `agentview`、`robot0_eye_in_hand` 640x480 | `OSC_POSE` 增量 + 夹爪 |
| VLABench | `vlabench_port.py` | `vlabench-franka` | `--track --task --episode`（评测 track JSON） | `forward`、`left` 480x480 | 经评测器 IK（`get_qpos_from_ee_pos`）将 grip-site 位姿转为关节与手指目标 |
| ManiSkill2 0.5 | `maniskill2_port.py` | `maniskill2-panda` | `--env LiftCube-v0\|StackCube-v0 --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + 夹爪 |
| ManiSkill3 | `maniskill3_port.py` | `maniskill3-panda` | `--env PickCube-v1\|... --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + 夹爪 |
| MetaWorld v3 | `metaworld_port.py` | `metaworld-sawyer` | `--task <name>-v3 --variant` | `corner`、`gripperPOV` 480x480 | mocap xyz 增量 + 夹爪 |
| RoboTwin 2.0 | `robotwin_port.py` | `robotwin-aloha-agilex` | `--task <name> --key <k>`（第 `k` 个官方通过种子） | `head_camera`、`left_camera`、`right_camera` 320x240 | 14 自由度双臂 `take_action(qpos)`（直接关节 + 夹爪，不经 `planar_bridge.py`） |
| ALOHA（gym-aloha） | `aloha_port.py` | 仅 port（`aloha-vx300s`）* | `--task transfer_cube\|insertion --seed` | `top` 640x480 | 14 自由度双臂关节 + 夹爪目标（直接运行，不经 `planar_bridge.py`） |
| MolmoSpaces | `molmospaces_port.py` | `molmospaces-franka` | `--bench-dir <dir> --episode <k>`（官方 JSON benchmark） | 官方回合相机（bench-v1 为 5 台相机，624x352） | 7 自由度 Franka `joint_position` + 夹爪控制 0..255（可经 `planar_bridge.py` 平面桥接，或直接调用 `joints`/`tcp`/`gripper`/`action`） |

\* ALOHA 直接通过 robot-port 接口提供双臂 ViperX 300s（`vx300s`）关节控制。当前未附带生成的 Steward 身体档案，因为 `steward/src/steward/assets/generated.py` 与 `steward/src/steward/ego/bodies.py` 目前只支持单臂 `grid` 与双臂 AgileX `piper` 身体。

CALVIN、LIBERO、LIBERO-Plus、LIBERO-PRO、ManiSkill2、ManiSkill3 和 RoboTwin 2.0 默认提供 640x480 图像；例外情况以及恢复官方尺寸的变量见 [`setup.md`](setup.md)。

成功信号由 benchmark 自己在每步后判定，仅写入评测通道 `$STEWARD_EVAL_FD`（或 `<out>/eval.json`），绝不暴露给 robot port。

## 运行方式

直接启动端口脚本和 `planar_bridge.py` 时默认使用 `STEWARD_BENCH_RENDERER=auto`。分配单张 `NPU_DEVICE` 后，LIBERO（含 Plus 和 PRO）、RoboCasa、MetaWorld、ALOHA、VLABench 和 MolmoSpaces 优先 T5。RoboTwin 继续优先 T4。遇到可恢复的渲染错误时告警并切换到 CPU。其余基准在自动模式下使用原生渲染。在 RoboTwin、ManiSkill3 或使用 MuJoCo 公共工厂的端口进程中设置 `STEWARD_BENCH_RENDERER=t4` 可请求 Ascend C 融合 PBR。CALVIN、ManiSkill2 和 SimplerEnv 会拒绝 T4。[评测与自进化入口](../../npu/validation/T4-GL8.md)、三个八卡配置与 `launch_npu_8card.sh` 使用同一默认策略。显式指定版本时禁止自动切换到 CPU。RoboTwin 的 `t3` 固定使用 #93 前的着色器，`tex_lit` 沿用历史选择逻辑。

评测、RSI 和独立端口共用 [render_policy.py](../../src/steward/render_policy.py) 中的默认值。T4 和 T5 使用 Ascend C、Gouraud、GL8、`STEWARD_T4_RGB_SSAA=1`，并检查设备错误状态。T5 各相机的采样策略独立于该缩放系数。RoboTwin 使用默认光栅化着色器，同时设置 `RT_CPU_SHADOWS=0` 和 `SAPIEN3_NPU_SHADOWS=0`。

评测和 RSI 可用 `--renderer t6`，直接启动端口时设置 `STEWARD_BENCH_RENDERER=t6`。显式选择 T6 需要指定 `NPU_DEVICE`，禁止回退。八套 MuJoCo 基准沿用下文的 T5 相机采样策略。RoboTwin 和 ManiSkill3 启用 SAPIEN 3 材质和光栅化，ManiSkill3 合批采集传感器。使用 minimal 着色器时，未命中几何体以及达到或超出当前相机远裁剪面的像素返回黑色和零深度。RoboCasa 对天空像素复现单精度深度回读，保留几何体命中深度。其他 SAPIEN 3 相机沿用环境光背景。SimplerEnv 使用融合 RGB-D 和实拍背景合成，ManiSkill2 使用独立着色。算子配置见 [NPU 指南](../../npu/README.zh.md)。

`STEWARD_RENDER_PIPELINE=t6` 标识本次选择。底层工作进程仍接收 `t4` 或 `tex_lit` 作为通信模式。移除旧版命令选项时保留共享的工作进程、采样策略和对应的算子。默认的 `auto` 选择不变。

显式 `STEWARD_BENCH_RENDERER=t5` 禁止自动回退。`STEWARD_RENDER_PIPELINE` 记录所选管线。T5 仅支持这八套 MuJoCo 基准，使用 T4 的 Ascend C 通信协议。显式 `t4` 保留旧版 MuJoCo 采样策略。

T5 在 LIBERO-Plus 的原始传感器方向施加噪声，再转换回顶行在前的图像。VLABench 自动模式优先直接使用进程内的 MuJoCo 模型，显式设置的独立渲染选项仍然有效。较新的独立渲染进程可能拒绝原生模拟器接受的网格。固定 T4 并继承了 `LB_SIDE_PY` 时可设置 `STEWARD_RENDER_SIDECAR=0`。ALOHA 和 VLABench 通过 dm_control 回退，MolmoSpaces 通过自身相机注册表回退。检查 `renderer_runtime` 可识别部分使用 T4 的局次。

MuJoCo T4 在进程内和子进程中均支持 ALOHA 和 MolmoSpaces 的外部相机位姿。MolmoSpaces 切换视角后沿用默认自由相机的头灯方向。工作进程配置一致时，T4Run 可在串行运行的 LIBERO、LIBERO-Plus、LIBERO-PRO、RoboCasa、MetaWorld、ALOHA、VLABench 和 MolmoSpaces 任务间复用进程。RSI 验证清单仍只包含 LIBERO、RoboCasa 和 RoboTwin。

ManiSkill3 单环境 CPU 仿真显式选择 T4 时，可设置 `MS3_NPU_SENSORS=1`，将全部 RGB-D 传感器一起渲染，端口读图复用当前观测。初始化时仍通过原生重置核验相机格式。后续步骤返回 CPU 张量，RGB 为 uint8，深度为 int16 毫米值。此模式默认隐藏标记物。在支持的任务上用 `--robot panda_wristcam` 可同时获取基座和腕部视角。场景重建后需重新创建端口。暂不支持原始纹理、额外通道或 GPU 仿真。

对比 ManiSkill3 时，同时设置 `STEWARD_BENCH_RENDERER=tex_lit` 和 `STEWARD_NPU_PBR_BACKEND=torch`，确保 PyTorch 参考实现与 T4 分开运行。对于两个纹理视图共用同一张内嵌贴图的 glTF 材质，T4 从绿色通道读取粗糙度，从蓝色通道读取金属度。采集后检查 `renderer_runtime.ascendc_captures`。环境每步仍生成原生 RGB-D，控制步与外部相机读取应分开计时。

9 个固定底座单臂 port 通过 `planar_bridge.py` 启动，再让 Steward 连接：

```sh
cd steward/benchmarks/robot_ports
STEWARD_BODY=calvin-panda STEWARD_PROFILE_PATH=../../embodiments/generated/calvin-panda.yaml \
  python planar_bridge.py calvin_port --jobs jobs.json --job lift_red_block_table__r00 --port 20951 --out run1
steward ego --body calvin-panda --robot-url http://127.0.0.1:20951 ...
```

直接启动的关节/夹爪 port（不经 `planar_bridge.py`）：

```sh
cd steward/benchmarks/robot_ports
RT_ROBOTWIN_ROOT=/path/to/RoboTwin \
  python robotwin_port.py --task place_empty_cup --key 0 --port 20971 --out run_rt
steward ego --body robotwin-aloha-agilex --robot-url http://127.0.0.1:20971 ...

python aloha_port.py --task transfer_cube --seed 0 --port 21201 --out run_aloha

MLSPACES_ASSETS_DIR=/path/to/assets NLTK_DATA=/path/to/nltk_data \
  python molmospaces_port.py --bench-dir /path/to/json_benchmark --episode 0 --port 21890 --out run_ms
```

`run_smoke.sh BENCH [port 参数]` 是面向全部 11 个 port 的无大脑连通检查（检查 `/identity`、相机、关节编码器、RGB-D 帧、空闲 `/clock/wait` 消耗 0 仿真步、单次机械臂运动、底盘平移返回 HTTP 400 以及评测记录）。各 benchmark 的依赖与环境变量见 `setup.md`。

## 平面桥接（`planar_bridge.py`）

`planar_bridge.py` 包装 9 个固定底座单臂 port，提供 Steward Ego Runtime 对固定底座生成身体所需的协议翻译：

- 将平面指令（`lift`、`reach`、`wrist_yaw`、`wrist_roll`、`wrist_pitch` 及仅绕枢轴旋转平面的 `base` 朝向）转换为 port 的 TCP 位姿指令；腕角为 0 表示末端竖直朝下。底盘平移请求一律以 HTTP 400 拒绝。
- 每次平面指令基于实时虚拟关节合并，避免单个不可达轴污染后续指令；纯朝向旋转在插值步间锁定起转时的平面位姿，并在里程计中上报实际的 TCP/腕部朝向进度。
- 夹爪持握状态（`holding`）完全由 benchmark 自身手指关节编码器推算（已下发闭合、手指停稳且剩余指距 > 4 mm），不读取仿真真值。
- 时钟策略：仅在机器人运动（机械臂趋近目标或夹爪闭合稳定）期间步进仿真；静止时 `/clock/wait` 仅推进 port 时间戳偏移而不消耗 benchmark 官方步数。每一步真实步进都计入官方步数上限，观察与思考不耗步。
- 评测记录同步按 JSON 行写入 `$STEWARD_EVAL_FD`（含 `lang` 与 `success_ever`）。设置 `STEWARD_BRIDGE_TRACE=1` 可将指令与等待轨迹写入 `<out>/cmd_trace.jsonl`。

## 身体档案

`steward/embodiments/generated/` 中的身体档案由 `steward/tools/embodiment_from_model.py` 从各 benchmark 自己的机器人模型文件自动生成，`generated.sources` 记录了读取的每个文件及其 sha256；相机尺寸按对应 port 默认提供的分辨率写入（`tools/camera_size.py`）。其中两个档案做了实测收紧：

- `calvin-panda`：CALVIN 自带 IK 的实际可达高度上限低于 URDF 理论上限（reach 0.35 m 时只能保持 lift 0.70 m，而非 0.85 m）。通过 `tools/calvin_reach_probe.py` 实测并由 `tools/mask_envelope.py` 裁去超限网格（`arms[0].envelope.measured`）。
- `metaworld-sawyer`：MetaWorld 仅支持末端平移（mocap）。`tools/metaworld_planar_profile.py` 将平面枢轴设在工作盒中心，半径取盒内最大内切圆，高度取工作盒范围，腕角仅保留 0；根节点及其上的相机随枢轴一起平移（在枢轴坐标系中根节点位于 `-pivot`）。

全部连通检查结果与 Steward 实测记录见 `MEASURED.md`。

T5 以进程内方式运行 MolmoSpaces，自动将 `MS_T4_RGB` 设为 `adaptive`。该模式根据中心光线可见的半透明材质覆盖率选择三点或四点采样。三点路径复用中心几何，四点路径沿用 `msaa4` 的前景采样。两条路径都保留中心深度，在玻璃后只渲染一次不透明背景。场景变化可能使相邻帧采用不同的采样数。请同步更新客户端和工作进程。

T5 Gouraud 按相机选择颜色采样，深度和几何 ID 保持原采样。LIBERO 和 LIBERO-Pro 的 object 系列仅对 agentview 采用双采样，LIBERO-Plus 保留原路径。VLABench 只对 forward 增强采样。绘画任务使用含中心点的三点采样，麻将和插花使用旋转四点采样，试管和玩具选择任务在原分辨率上进行轻量四邻域滤波。RoboCasa 的 msaa4 以像素中心计算光照和纹理，在多层半透明几何覆盖较大时，分别合成背面与正面。颜色仍为近似结果。请同时更新渲染客户端和工作进程。

MetaWorld 和 ALOHA 的 T5 阴影贴图边长上限为 2048，其余端口保持 4096。无阴影的三点或四点颜色采样成对提交几何计算。RoboCasa 在首个颜色采样点与深度采样点重合且未命中禁用深度写入的透明面时复用深度。请同步更新客户端、工作进程和光栅化模块。

RoboCasa 与 MolmoSpaces 的 GL8 路径在刚体姿态和相机外参一致时可复用同一批次的顶点变换，逐采样点重新投影和测试深度。MolmoSpaces 分开保留阴影和颜色采样的缓冲区。部署时请同时更新工作进程和光栅化模块。

MolmoSpaces 注册相机使用 T5 Gouraud 时，请同步部署端口和工作进程。平行光阴影从光源近裁面开始，双面投射。对局部顶点及顺序、材质和当前位姿相同的不透明面，光照按跨网格重复次数累加。无材质的面只在同一几何体内计数。透明壳体按每次绘制混合两面近似计算，只计一次光照。阴影采样和偏移仍近似 OpenGL。颜色处理保留原有深度和对象编号。

MetaWorld 的 T5 GL8 路径对横跨立方体相对面且六面共用一张图的宽三角形，导出 1024² 平面纹理，近似逐像素立方体投影。请同步部署端口、渲染子进程与工作进程。其他端口沿用原投影。

VLABench 先按原流程初始化。仅当 insert_flower 在初始化阶段单独触发 mjWARN_BADQACC 时，才使用 RK4 重新执行两次完整重置。控制开始前恢复原积分器。恢复的场景（含原生渲染）标记为 warmup_recovered=true 和 official_comparable=false，须单列统计。再次失败时直接报错。

VLABench 可指定 `t5` 和 `STEWARD_RENDER_SIDECAR=0` 来渲染当前模型。在 MuJoCo 3.2.2 上，进程内 T5 导出器为具有显式 UV 和立方体纹理的网格沿用此前不透明物体绑定的二维纹理。找不到绑定或同一材质对应多个绑定时保留原材质。改动只作用于导出副本。
