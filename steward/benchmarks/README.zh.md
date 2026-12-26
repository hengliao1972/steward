# Steward benchmark 适配层

> 主流开源具身模型公开参考成绩见：[BASELINES.md](BASELINES.md)（交互版单文件网页：[baselines.html](baselines.html)）。

[English](README.md) | 中文

这是一个新增的可选目录，组织方式与 `steward/npu`、`steward/rsi` 相同。里面是 robot port 适配层，让 Steward 可以驱动公开的操作类 benchmark：

| Benchmark | 机器人 | 仿真器 | 适配层 |
|---|---|---|---|
| RoboCasa | PandaOmron（移动底盘，Panda 机械臂） | MuJoCo（robosuite） | [`robocasa/`](robocasa/) |
| SimplerEnv | Google 机器人（固定底座，7 自由度机械臂） | SAPIEN 2（ManiSkill2 real2sim） | [`simplerenv/`](simplerenv/) |
| CALVIN（env D） | Franka Panda（装在桌上） | PyBullet | [`robot_ports/`](robot_ports/) |
| LIBERO | MountedPanda | MuJoCo（robosuite） | [`robot_ports/`](robot_ports/) |
| LIBERO-Plus | MountedPanda | MuJoCo（robosuite） | [`robot_ports/`](robot_ports/) |
| LIBERO-PRO | MountedPanda | MuJoCo（robosuite） | [`robot_ports/`](robot_ports/) |
| VLABench | Franka | MuJoCo（dm_control） | [`robot_ports/`](robot_ports/) |
| ManiSkill2 0.5 | Franka Panda | SAPIEN 2 | [`robot_ports/`](robot_ports/) |
| ManiSkill3 | Franka Panda | SAPIEN 3 | [`robot_ports/`](robot_ports/) |
| MetaWorld v3 | Sawyer（mocap 驱动的手） | MuJoCo | [`robot_ports/`](robot_ports/) |
| RoboDojo | 双臂 ARX X5 | MuJoCo CPU 开发场景和实验性 Isaac Sim 适配器 | [运行说明](robot_ports/robodojo/README.zh.md) |
| RoboTwin 2.0 | ALOHA AgileX（双臂 Piper） | SAPIEN 3 | [`robot_ports/`](robot_ports/) |
| ALOHA（gym-aloha） | ViperX 300s（双臂，仅 port） | MuJoCo（dm_control） | [`robot_ports/`](robot_ports/) |
| MolmoSpaces | Franka FR3 | MuJoCo | [`robot_ports/`](robot_ports/) |

每个适配层启动 benchmark 自己的环境，在它上面提供 Steward 的 robot port HTTP 接口（`/identity`、`/sensors`、`/command` 等），并上报 benchmark 自己的成功判定。外部团队让 Steward 连上这个 port 运行，自行判断结果。

## 改了什么，没改什么

- Steward 的技能、感知、规划规则和提示词都不改；Steward 里已有的场景相关规则保持原样。有一个提交让 `steward ego --body` 能加载由 benchmark 机器人自己的模型文件生成的身体（`steward/src/steward/ego`、`embodiments.py`）。本目录新增适配层（robot port）、它们的安装和运行脚本、一个可选的渲染器和数据文件。
- 全部 13 个适配层均采用官方设定：官方场景、任务配置、初始状态与评测划分、相机分辨率、控制器、步数上限与成功判定。适配层不调场景、种子、控制频率和成功判定。
- 具备 Steward 身体档案的 benchmark 机器人（13 个中的 12 个；仅 ALOHA VX300s 暂为仅 port，因为 Steward 生成身体加载器当前只支持单臂 `grid` 与双臂 AgileX `piper` 身体）均按 Steward 原有的方式加为身体：由 benchmark 自己的模型文件生成档案，登记在已有身体旁边，用 `steward ego --body` 选择。没有手填的身体参数。每个适配层的 README 写明它的 port 呈现哪个身体 id。

## 后端支持

全部 13 个适配层（RoboCasa、SimplerEnv 以及 [`robot_ports/`](robot_ports/) 下的 11 个 port）的物理均在 CPU 上计算，并统一通过 `STEWARD_BENCH_RENDERER` 切换四种渲染模式（13 个 benchmark 的完整实测矩阵与 8 卡昇腾 NPU 部署方式见 [`robot_ports/setup.md`](robot_ports/setup.md) 与 [`robot_ports/MEASURED.md`](robot_ports/MEASURED.md)）：

- `native`（默认）：benchmark 自己的原生渲染器（MuJoCo EGL/OSMesa、SAPIEN 2/3 Vulkan/lavapipe、PyBullet），是可与官方数字比较的设置。
- `npu_tex`（T2，NPU 渲染加速算子）：仓库自带的昇腾 NPU 纹理白模渲染器（`steward/npu`，`steward_npu.renderer_tex`，底层为 Ascend C `npu_ascriptor_t2`）。
- `tex_lit`（T3，NPU 渲染加速算子）：仓库自包含的 PyTorch NPU 光照+阴影渲染器（非 MuJoCo 走 `_sapien2_lit.py`、`sapien3_renderer.py`、`calvin_renderer.py`，MuJoCo 8 个 port 走内置 `steward/npu/ascendsim/common/tex_lit`）。
- `module.path:factory_fn`：插件式渲染器入口，无需修改任何 port 即可接入外部光照或神经渲染后端。

`npu_tex` 与 `tex_lit` 的成像均不同于原生渲染器，因此使用它们测得的分数均单独报告。

“NPU 主机”指整套程序都跑在昇腾（aarch64）主机上；SAM 3 分割在那里跑在 NPU 上。

下表每一格是在该类主机上跑的一次连通检查（`run_smoke.sh`，不用大脑）；数字和证据路径在各适配层的 `MEASURED.md` 里。

| 组件 | GPU 主机，native | CPU 主机，native | NPU 主机，`npu_tex` |
|---|---|---|---|
| RoboCasa | 通过（EGL） | 通过（OSMesa） | 通过 |
| SimplerEnv | 通过（NVIDIA Vulkan） | 通过（Mesa lavapipe） | 通过 |
| SAM 3 分割服务 | 跑在 GPU 上 | 服务不支持（`--device-type` 只接受 `cuda` 或 `npu`） | 跑在 NPU 上 |

CPU 上的软件渲染与 GPU 路径是同一份渲染器代码，但图像会有驱动精度级别的差异：RoboCasa 原生 GPU 对 CPU 的 PSNR 为 37-39 dB，SimplerEnv 为 68.8 dB。`npu_tex` 的图像不打光，与原生图像本来就不同，所以用它取得的分数单独报告。

## 现有 Steward 通过适配层的成绩

Steward 的技能、感知和提示词保持原样，下表为通过 RoboCasa 与 SimplerEnv 适配层在官方回合上运行的结果（`robot_ports/` 下 11 个 port 的连通与实测记录见 [`robot_ports/MEASURED.md`](robot_ports/MEASURED.md)）。成功与否用 benchmark 自己的判定，由适配层原样上报。大脑是 `deepseek-flash`，低推理强度；没有任何一局被模型调用次数或墙钟上限截停。

Steward 的运行时在模型思考和观察期间不暂停仿真：在 SimplerEnv 上，它发出第一条手臂命令之前，中位数已经原地站了 96 个控制步，超过官方一局的 80 步。因此适配层提供两种计步方式（`SX_STEP_COUNT`、`RC_STEP_COUNT`）：`all` 是官方计法；`motion` 只计机器人被命令运动的步。`motion` 下的结果标记为 `official_comparable: false`，不与已发表的数字比较。

| Benchmark | 渲染器 | 计步 | 局数 | 官方成功 |
|---|---|---|---:|---:|
| SimplerEnv `coke_h` | native | `all`，80 步（官方） | 7 | 0/7 |
| SimplerEnv `coke_h` | native | `motion`，80 步 | 19 | 11/19 |
| SimplerEnv `coke_h` | `npu_tex` | `motion`，80 步 | 8 | 3/8 |
| RoboCasa target50 | native，256x256 | `motion`，官方 horizon | 8 | 0/8 |

局号：SimplerEnv 官方 `coke_h` 的 0-17 和 19（`motion`，native）、0-7（`npu_tex`）、0, 7, 22, 39, 57, 64, 79（`all`）。RoboCasa：`--split target --seed 0`，target50 的 8 个任务：CloseFridge、CloseToasterOvenDoor、OpenCabinet、OpenDrawer、PickPlaceCounterToCabinet、PickPlaceSinkToCounter、TurnOnMicrowave、TurnOnSinkFaucet。

RoboCasa 各局停在哪里（来自日志）：Steward 的 `open` 技能只接受抽屉；它的导航把机器人当作半径约 0.5 m 的圆，而 RoboCasa 开局时机器人离台面比这更近，OpenCabinet 一局连机器人所站的位姿都找不到路径；SAM 3 对不常见的物体名在这些画面上打分偏低（“measuring cup” 在 128x128 下 0.13，256x256 下 0.16）。没有一次抓取成功。

### 对照检查（不用大脑，不用 Steward 的技能）

每个适配层带一个脚本，从仿真器读取目标的真实位置，只通过 port 自己的 `command` 和时钟调用驱动机器人，用官方判定和官方计步打分。它们说明适配层本身能做到什么，与 Steward 无关。

| Benchmark | 脚本 | 局数 | 官方成功 |
|---|---|---:|---:|
| SimplerEnv `coke_h` | `simplerenv/scripted_pick_check.py` | 19 | 8/19（脚本竖直下探够得到的 8 局为 8/8） |
| RoboCasa `TurnOnMicrowave` | `robocasa/scripted_press_check.py` | 6（种子 0-5，4 种布局） | 6/6，第 202 步成功（上限 450） |

## 每个适配层提供的相机

每个适配层原样提供 benchmark 自己的相机，彩色和深度都有。下面每个 benchmark 一个回合，原生渲染器与 `STEWARD_BENCH_RENDERER=npu_tex` 并排：

| Benchmark | 图中的回合 | 官方相机 | 图像尺寸 |
|---|---|---|---|
| RoboCasa | `PickPlaceCounterToCabinet`，split target，seed 0 | `robot0_agentview_left`、`robot0_agentview_right`、`robot0_eye_in_hand` | 128x128 |
| SimplerEnv | pick coke can（`coke_h`），第 0 局 | `overhead_camera` | 640x512 |

![RoboCasa 官方相机，native 与 npu_tex](figures/robocasa_official_cameras_native_vs_npu_tex.png)

![SimplerEnv 官方相机，native 与 npu_tex](figures/simplerenv_official_cameras_native_vs_npu_tex.png)

两种渲染器下每台相机的深度有效像素都是 100 %，逐相机的深度范围相差 1-5 mm。RoboCasa 的两行是同一个回合，录一次后用 port 的 `--replay` 在另一个渲染器上重建。

13 个 benchmark 在同一台 NPU 主机上的画面：取连通检查（`run_smoke.sh`）第一帧的第一个官方相机，依次为官方渲染、T2（`npu_tex`，NPU 渲染加速算子）与 T3（`tex_lit`，NPU 渲染加速算子）。MetaWorld 的 T2/T3 画面里场景后面没有天空，官方渲染画的是灰色。

![13 个 benchmark，官方渲染、T2 与 T3](figures/benchmarks_native_t2_t3.jpg)

## 各后端的安装

所有主机共同的步骤：

1. 按 Steward 顶层文档安装 Steward（`steward/`，Python）。
2. 按适配层的 `README.md` 安装 benchmark（benchmark 及其资产的固定版本）。
3. 启动一个 SAM 3 分割服务（见下），并让 Steward 指向它。

### SAM 3 分割服务

Steward 的分割器（`steward/config/segmentation.toml`，`service = "sam3"`）调用 `steward/config/perception-services.toml` 里的 `sam3` 条目。服务代码在本仓库里：`steward/npu/src/steward_npu/perception/sam3_api_srv.py`，说明见 [`steward/npu/README.zh.md`](../npu/README.zh.md)。它需要固定的官方 SAM 3 提交加四个文件的兼容补丁（`steward/npu/dependencies/`），以及本地准备的 `sam3.pt` 权重（不随仓库提供）。

要使用本地服务，启动它，并把 `steward/config/perception-services.toml` 中 `[services.sam3]` 的 `urls` 列表换成它的地址，例如 `urls = ["http://127.0.0.1:18230"]`。这里没有环境变量可用，只能改这个文件。

- GPU 主机：`python -m steward_npu.perception.sam3_api_srv --device-type cuda --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
- NPU 主机：把 `ASCEND_RT_VISIBLE_DEVICES` 设为要用的卡，然后运行
  `python -m steward_npu.perception.sam3_api_srv --device-type npu --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
  （可选的 NPU 参数见 `steward/npu/README.zh.md`）。需要与主机匹配的 CANN、`torch` 和 `torch_npu`。
- CPU 主机：服务没有 CPU 设备类型。在网络可达的 GPU 或 NPU 主机上运行服务，或使用 `perception-services.toml` 里已列出的远程服务。

### 各主机的渲染设置

| 主机 | RoboCasa（MuJoCo） | SimplerEnv（SAPIEN 2） |
|---|---|---|
| GPU | `MUJOCO_GL=egl` | NVIDIA Vulkan 驱动 |
| CPU | `MUJOCO_GL=osmesa`（软件 OpenGL） | Mesa lavapipe（软件 Vulkan） |
| NPU 主机 | 同 CPU，或在 NPU 上用 `STEWARD_BENCH_RENDERER=npu_tex` | 同 CPU，或在 NPU 上用 `STEWARD_BENCH_RENDERER=npu_tex` |

每个适配层读取的具体变量列在它自己的 README 里。

## 接入别的渲染器

每个适配层通过一个开关 `STEWARD_BENCH_RENDERER` 渲染相机图像：

- 不设置：benchmark 的原生渲染器；
- `npu_tex`：本仓库的 NPU 渲染器；
- `module:factory`：任何其他渲染器。适配层导入 `module`，调用 `factory(port)`，然后向返回的对象请求 `render(camera_name, width, height) -> (rgb, depth)`：RGB 为 `uint8` 的 `H x W x 3`，深度为 `float` 的 `H x W`，单位米、沿光轴，首行在上，相机名、内参和分辨率与原生相机相同。每个适配层传入的具体对象列在它的 `RENDERER_INTERFACE.md` 里。

接入的渲染器会改变 Steward 看到的图像；用它得到的结果请与原生渲染器的结果分开报告。
