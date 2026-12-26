# 在昇腾上运行 RoboDojo

[English](ISAAC-NPU.md) | 中文

`--bench-set backend=isaac-npu` 在单张昇腾卡上运行双臂 X5 的 `stack_blocks` 和 `fold_clothes` 试验场景。打过补丁的 Isaac Sim 5.1 SimulationApp 管理 OpenUSD 场景，Steward 提供 AscendC 求解器和渲染器。该模式无需 Kit、CUDA 或 RTX，结果仅供开发验证。

## 构建和启动

在 Linux 的 `steward/` 目录运行。使用已安装 Steward、NumPy、SciPy、Pillow、OpenCV、`usd-core` 26.11、PyTorch 2.10 和配套 `torch-npu` 的 Python 3.11 环境。安装 CANN、编译工具和对应的 Python 构建依赖。挂载 [RoboDojo 资产](README.zh.md)，包括 X5 USD、支架、积木 USDZ、房间、材质贴图和 HDR 背景。导入 PyTorch 前将 `CARD` 设为空闲物理卡编号，T2 通过逻辑卡 `npu:0` 访问它。

```bash
port="$PWD/benchmarks/robot_ports/robodojo"
build=$(mktemp -d)
export ROBODOJO_ASSETS=/path/to/Assets
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?set CARD to a free physical NPU index}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
source /usr/local/Ascend/cann/set_env.sh
export STEWARD_ISAAC51_SOURCE="$build/isaac51"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v5.1.0 https://github.com/isaac-sim/IsaacSim.git "$STEWARD_ISAAC51_SOURCE"
git -C "$STEWARD_ISAAC51_SOURCE" apply "$port/isaac51_cpu.patch"
bash "$port/build_dynamics.sh" "$build"
export STEWARD_NPU_DYNAMICS="$build/dynamics.so"
```

要复用兼容的 [T2 算子包](../../../npu/ascendsim/common/npu_ascriptor_t2/README.md)，将 `STEWARD_NPU_TEX_VENDOR` 设为它的绝对目录。从源码构建时使用保留可执行权限的 Linux 检出目录和全新的输出目录。

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --output "$build/t2"
export STEWARD_NPU_TEX_VENDOR="$build/t2/custom_op/vendors/customize"
```

注册清单记录绝对路径，请同时保留清单和构建目录。每次打开新终端后需重新激活 CANN 环境并设置算子路径和设备编号。

```bash
test -f "$STEWARD_NPU_TEX_VENDOR/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$STEWARD_NPU_TEX_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
python "$port/install.py" --root "$build/manifest" --assets "$ROBODOJO_ASSETS" \
  --isaac-source "$STEWARD_ISAAC51_SOURCE" --npu-dynamics "$STEWARD_NPU_DYNAMICS"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke --bench-set backend=isaac-npu
```

预期渲染器为 `ascend-t2-isaac-npu`。交互运行时改用 `--bench-mode serve`。若算子库加载失败，检查 CANN 版本、算子包目录及动态库搜索路径。缺少 NPU 资源会使启动或渲染失败，不会自动切换至 CPU 渲染。

## 在昇腾上折衣

选用仅含一件 `Garment/Top_Long` 上衣且无刚体杂物的布局。准备衣物的 `object.usdz`、`metadata.json` 和布局引用的 `Material/Garment` 材质与纹理。在新目录重新运行 `build_dynamics.sh`，将 `cloth.so` 和 `dynamics.so` 放在一起。端口有独立的 Python 搜索路径，若 OpenUSD 安装在解释器环境之外，注册时给 `install.py` 加上 `--extensions /包含pxr的目录`。

```bash
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke \
  --bench-set backend=isaac-npu --bench-set task=fold_clothes
```

这条命令检查默认评测布局（种子 0、布局 0、上衣 00009）。改为 `serve` 可控制双臂。每个 40 毫秒动作推进十步 X5 动力学，求解出的法兰位姿和夹指开度驱动二十步布料仿真，每步 2 毫秒、迭代 16 次。AscendC 计算重力、拉伸、弯曲、桌面摩擦、粒子间和点边自接触。指垫闭合时柔性约束附近粒子，有粒子附着时端口报告夹持。布料没有向手臂施加反作用力，指垫与衣物间缺少连续实体碰撞检测。主机准备拓扑、同步 USD 并判定折叠状态。T2 更新形变网格的法线和剔除范围并渲染。

另行回放[官方 X5 演示](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/fold_clothes/arx_x5/data/episode_0000002.hdf5)时先安装 `h5py`，并使用新的输出目录。脚本校验 HDF5 摘要并检查 305 条动作与下一帧的 14 维状态逐项相同。脚本复制种子 0、布局 1 的模板，按这段演示拟合上衣 00004 的初始位姿及材质，保留原始布局。相机内参来自录像，腕部外参来自 X5 仿真。

```bash
demo=data/RoboDojo/fold_clothes/arx_x5/data/episode_0000002.hdf5
python "$port/replay_fold.py" --assets "$ROBODOJO_ASSETS" --demo "$demo" \
  --out "$build/fold-2" --all-frames
```

回放在首次终局时结束。省略 `--all-frames` 只保存部分视图。输出包含 `layout.json`、`eval.json`、`trajectory.npz`、`reference/` 下的原始 JPEG、`candidate/` 下的 RGB 与毫米深度 PNG，以及 `report.json` 中各相机的 RGB 误差。录像没有原生驱动指令、深度、接触或衣物顶点轨迹。拟合演示不能衡量策略成功率，也无法证明 GPU 一致性。

在 910B3 上，衣袖和下摆通过几何检查，双手张开并归位，第 298 步触发开发判定。两次运行的 299 个状态中，关节值和衣物顶点坐标逐个相同。9,455 个粒子共推进 6,360 个微步，含 0.8 秒沉降。剔除前四组预热后，三路 RGB-D 合计渲染与读回耗时中位数 376 毫秒，P90 为 400 毫秒，未计入物理、场景更新及文件写入。

| [第 0–298 步逐帧数据](isaac-fold.csv) | 实测结果 |
|---|---:|
| RGB 平均绝对误差（满量程 255），头部 / 左腕 / 右腕 | 12.87 / 19.95 / 21.51 |
| 897 对 RGB 整体平均绝对误差 / PSNR | 18.11 / 17.71 dB |
| 头部衣物与固定颜色掩膜的 IoU，平均 / 末帧 | 88.94% / 76.76% |
| 有严格三角面自交的帧数 / 总帧数 | 65 / 299 |

离线检查将仿真衣物投影到头部视图。`head_color_iou` 用官方 JPEG 的颜色估计衣物区域，`head_visible_iou` 再从估计区域扣除仿真双臂投影。两者都没有使用人工标注。严格自交只统计无共享顶点、边穿过另一三角面内部的面片对，排除共面和边界接触。逐帧累计 259 对，第 260 步最多 11 对，末帧为零。该检查无法排除帧间穿插或夹指穿过衣物。

| 第 153 步右腕 | 第 298 步头部 |
|---|---|
| ![仿真夹持](examples/isaac-fold-right-wrist-153.png) | ![仿真折叠结果](examples/isaac-fold-head-298.png) |

## RGB-D

主机加载资产，预处理静态三角形、UV 系数、纹理及 HDR 环境光。物体姿态改变后，T2 分别为接触遮蔽和定向阴影绘制深度图，三台相机共用这两张图。AscendC 完成投影、裁剪和光栅化。昇腾上的 PyTorch 计算材质、反射和光照可见性。主机读回 RGB 字节和沿光轴的 16 位无符号毫米深度，未命中时深度为零。摄影棚光照使用近似模型，与 RTX 光线追踪有差异。

每个机位额外生成一次桌面对称视角的深度，用反射光程估算遮蔽范围。夹指用附近方块的平均反照率近似反射。臂壳优先使用 USD 插值法线，只有平面法线时，沿夹角小于 25° 的流形边按顶角加权平滑。指尖和锐边保留原法线。

可选图像回归测试需要独立的 CPU 参考扩展、CMake、C++ 编译器、Python 头文件、`pybind11` 和 `pytest`。请在新进程运行。测试对比种子 0、布局 0 的三路 640×480 图像以及抬高一块积木 8 厘米后的头部图像。随后每组采集将同一积木抬高 1 毫米，预热 4 组后测量 20 组三路同步读回耗时。渲染耗时不含仿真、场景更新和 HTTP。

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 python -m pytest -qs "$port/test_npu_view.py"
```

在昇腾 910B3、CANN 9.1.0、PyTorch 2.10.0 和 `torch-npu` 2.10.0.post6 上，测试场景含 981,328 个三角形，共读回 76 张图像，生成 52 张阴影图和 76 张反射图。三路总耗时中位数为 342.9 毫秒，95 分位为 343.3 毫秒。头部相机最先运行，耗时包含两次光照投影。相同计时方法下，增加反射与法线插值前的三路中位数为 223.4 毫秒。

| 初始视角 | 读回中位耗时（毫秒） | 相对 CPU 的 RGB 平均绝对误差（0–255） | 相对 CPU 的深度平均绝对误差（毫米） |
|---|---:|---:|---:|
| 头部 | 154.3 | 3.03 | 0.00007 |
| 左腕 | 91.9 | 3.97 | 0.00022 |
| 右腕 | 96.6 | 2.80 | 0.00104 |

对于用 `material_0564` 的布局，两端按[官方地面变换](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/scene_manager/objects/ground.py#L167-L295)加载可见顶面。USD 先缩放后平移的操作顺序让标准布局的顶面位于 47.5 毫米处。请保留整个材质目录。两端从 Fineline 纹理生成错缝木地板的基色、法线、粗糙度和缝隙贴图，根据后窗边框限制反射范围。其他材质沿用室内木地板近似。演示 0000000 用于调光。更改前的三路读回中位数为 322.3 毫秒。

## 刚体动力学

主机解析 USD 关节坐标系、质量属性和碰撞体尺寸，提交 16 个关节目标并将结果同步到场景。每条 25 Hz 动作由 AscendC 内核执行 10 个 4 毫秒子步。前 8 个子步使用 1/9 至 8/9 的插值比例，机械臂从实测关节位置开始，夹爪从上次指令开始，与 [RoboDojo 的动作插值](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/eval_env.py#L579-L640)相同。内核计算关节质量矩阵、隐式驱动、接触点、摩擦冲量和刚体位姿。设备计数器必须增加 10，端口才会接受新状态。

每个物理子步中，[RoboDojo 控制器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/control_manager.py#L22-L48)将两指共同目标限制在第七关节实测值的 ±10.8 毫米内。下一条指令从上次限幅后的目标开始。每个 4 毫秒子步分 8 次各 0.5 毫秒的时间迭代，计算耦合关节冲量、速度相关惯性力和接触面摩擦。实现参考 [PhysX 驱动公式](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L74-L89)。同一子步内，NPU 固定质量矩阵和接触雅可比矩阵。

桌面、方块、连杆和指尖之间的接触使用有向包围盒。自碰撞和双臂互碰使用从每个 USD 连杆网格选出的 24 个凸包顶点和 44 个面，排除直接父子连杆。求解器检测两侧面法线、连杆局部轴和局部轴的叉积，每对连杆生成一个接触点。它没有穷举所有棱对，也没有复现原生凸分解。模型及状态缓冲区均有变化，请重编 `dynamics.so`。加载旧库会在仿真前报错。

夹爪夹住慢速移动的积木时，积木的唤醒计时器可能归零。计时器按平动和转动能量以及接触数量更新。失去最后一个接触且计时器归零时，内核保留上一子步的位姿，清零速度，下一子步恢复积分。这近似了[PhysX 的休眠处理](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/src/DySleep.cpp#L168-L235)，仅处理单个积木脱离接触的情形。

独立 CPU 诊断使用 `--match-x5` 对齐插值和夹指限幅，配置驱动力上限、桌面摩擦和求解次数，默认 CPU 模式保持不变。诊断前请重编 CPU 扩展。434 条动作的测试使用已知初始位置。硬件测试还覆盖夹指自由运动、方块下落、夹爪压桌、肘关节正反向运动和双腕朝同一处移动。

先在 NPU 环境运行硬件测试，再在安装了两项 CPU 扩展的环境生成参考记录，最后回到 NPU 环境回放。两个环境均需安装 `pytest`。

```bash
STEWARD_TEST_ISAAC_NPU=1 python -m pytest -q "$port/test_isaac_npu.py"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_dynamics.py" capture --match-x5 --out "$build/cpu"
python "$port/check_dynamics.py" replay-npu --reference "$build/cpu/reference.npz" --out "$build/npu"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_contacts.py" --out "$build/cpu-contacts"
python "$port/check_contacts.py" --reference "$build/cpu-contacts" --out "$build/npu-contacts"
```

## 实测结果

在昇腾 910B3 上回放官方演示，266 条可配对动作中，第 261 步达到开发版终止条件。共执行 2,610 个物理子步，含初始帧在内共 262 个状态，采集 786 张 RGB-D 图像。三块积木的最终中心高度为 782.50、817.50 和 852.50 毫米。末尾 5 条动作未执行。机械臂关节跟踪均方根误差为 0.00439 弧度，末端法兰为 1.74 毫米和 0.293°，末端位置最大误差为 5.67 毫米。本次只回放了一条演示，不能计算策略成功率。

| 同帧 RGB | 帧数 | 平均绝对误差（0–255） | PSNR（dB） |
|---|---:|---:|---:|
| 头部 | 262 | 11.98 | 22.93 |
| 左腕 | 262 | 13.85 | 22.75 |
| 右腕 | 262 | 12.70 | 23.83 |
| 全部 | 786 | 12.84 | 23.14 |

[逐帧结果](isaac-npu-rgb.csv)包含用于调整光照的帧。此前的光照版本回放同一段演示，平均绝对误差为 15.54，PSNR 为 21.16 dB。反射、接触阴影、高光和纹理细节仍有差异。

此前单步驱动求解器的[同姿态渲染对照](isaac-matched.csv)将 10 个时刻的 NPU 场景位姿和相机标定原样交给两个渲染器。30 对图中两端 RGB 平均绝对误差为 4.37，深度差超过 1 毫米的像素占 0.00104%。在同一批时刻对照官方演示，CPU 和 NPU 的 RGB 平均绝对误差分别为 15.39 和 13.54。

| 机位与步数 | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| 头部，第 145 步 | ![CPU 放置](examples/isaac-cpu-head.png) | ![NPU 放置](examples/isaac-npu-head.png) |
| 右腕，第 35 步 | ![CPU 抓取](examples/isaac-cpu-wrist.png) | ![NPU 抓取](examples/isaac-npu-wrist.png) |
| 头部，第 261 步 | ![CPU 堆叠](examples/isaac-cpu-stack.png) | ![NPU 堆叠](examples/isaac-npu-stack.png) |

另用种子 0、布局 0 的 434 条动作对照 `--match-x5`。独立 CPU SDK 和昇腾均完成三层堆叠。全部 435 个状态的关节、夹指、法兰和方块中心均方根误差分别为 0.0000103 弧度、0.052 毫米、0.0041 毫米和 0.134 毫米，方块中心最大误差为 0.313 毫米。相同参考下，单步驱动求解器的法兰和方块中心误差分别为 0.209 和 0.237 毫米。新版 NPU 回放耗时 3.10 秒，包含场景同步和状态采集，不含初始化和渲染。

[6 组开环接触对照](isaac-contacts.csv)使用种子 0，共 607 条动作。CPU 先用匹配参数的独立 PhysX SDK 记录 16 路驱动目标，两个 NPU 版本原样回放。表中误差均为相对 CPU 的三维欧氏距离，包含初始状态。旧版为合入 PR #109 的球形近似。负向折肘的均方根误差下降，但第 2 步的最大误差上升。

| 场景和测量部位（毫米） | 旧版 RMS | 新版 RMS | 旧版最大值 | 新版最大值 |
|---|---:|---:|---:|---:|
| 双腕相碰，法兰 | 14.610 | 0.700 | 28.714 | 1.866 |
| 负向折肘，法兰 | 2.244 | 1.164 | 9.333 | 11.505 |
| 正向折肘，法兰 | 0.00091 | 0.00091 | 0.00428 | 0.00428 |
| 压桌，法兰 | 0.067 | 0.067 | 0.672 | 0.672 |
| 30 毫米积木中心 | 1.302 | 0.070 | 17.860 | 0.240 |
| 40 毫米积木中心 | 1.155 | 0.057 | 18.537 | 0.207 |

使用 `h5py` 和[官方 X5 示范](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5)核对 RGB 和状态。脚本校验 HDF5 的版本和文件摘要。省略 `--all-frames` 可只采集 10 个检查点。每次使用新的输出目录。

```bash
demo=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
python "$port/replay_demo.py" --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --demo "$build/data/$demo" --out "$build/replay" --all-frames
```

演示文件把下一帧实测状态当作当前动作目标，另有三路 JPEG、相机标定和末端法兰位姿。文件不含原评测布局、驱动子步、独立指关节编码器、方块位姿、深度和设备记录。回放将首帧三个方块顶面中心投影到桌面上方 35 毫米的平面，估算初始位置。第 35、120、197 步的腕部图像与 35 毫米方块的投影轮廓吻合。RGB 指标按相同帧号全图计算，包含相机跟踪与布局估算误差。回放实测状态目标只能衡量跟踪误差。

## 独立演示的光照对照

[演示 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5)未参与调光。两端使用录像内参和[同一步的位姿](examples/episode_0000001-poses.npz)。机器人、两指、积木及相机外参全部来自一次昇腾回放。根据初始头部画面和第 35、118、197 帧腕部轮廓估算 35 毫米积木的布局。录像缺少积木位姿和深度真值。排除这 4 个时刻后，剩余 792 张图的 RGB 平均绝对误差为 CPU 13.72、NPU 12.66。

| 机位 | CPU MAE | NPU MAE | CPU PSNR（dB） | NPU PSNR（dB） |
|---|---:|---:|---:|---:|
| 头部 | 13.44 | 12.19 | 21.87 | 22.78 |
| 左腕 | 11.96 | 11.18 | 23.94 | 24.27 |
| 右腕 | 15.73 | 14.57 | 21.72 | 22.09 |
| 全部 | 13.71 | 12.65 | 22.40 | 22.95 |

[804 组画面](isaac-views-0000001.csv)中有 788 组的 NPU 结果与官方 JPEG 的 RGB 平均绝对误差更低。两端 RGB 平均绝对误差为 3.41，深度平均绝对误差为 0.00045 毫米。相对官方演示的误差包含回放轨迹和光照差异。此前图册把夹爪指令当成了手指位置。修正后，268 帧中四个指垫与三个方块的包围盒最大穿透量从 17.13 降至 0.0143 毫米。未检查相邻帧间的子步。

在 NPU 环境中加载 CPU 光栅扩展和 `h5py`。加 `--frames 35 52 145 210` 可快速试跑。默认只渲染。加 `--verify-replay` 可在渲染前重放 267 条动作，校验全部物体和相机位姿。旧版档案缺少同步相机数据，请用随代码提供的新版档案。

| 机位和帧号 | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| 头部，第 145 帧 | ![CPU](examples/episode1-cpu-head.png) | ![NPU](examples/episode1-npu-head.png) |
| 右腕，第 52 帧 | ![CPU](examples/episode1-cpu-wrist.png) | ![NPU](examples/episode1-npu-wrist.png) |

```bash
demo1=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo1" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/compare_demo_views.py" \
  --assets "$ROBODOJO_ASSETS" --demo "$build/data/$demo1" \
  --poses "$port/examples/episode_0000001-poses.npz" --out "$build/views"
```

## 实际控制指令回放

[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)将每条动作与执行后的关节读数分开保存。两端分别从第 0 组布局开始，每步执行原始 14 维控制，达到堆叠并归位、动作结束或本地 550 步上限时停止。CPU 使用 `--match-x5` 对应的驱动设置。下表按已执行前缀比较两臂 12 个关节的均方根误差，排除重置帧。夹爪读数是限幅后的指令，单独计算，详见[八次回放](isaac-hybrid.csv)。

| 布局 | 记录 | 执行步数 / 原动作数 | CPU（弧度） | NPU（弧度） | 原记录成功 | CPU / NPU 堆叠并归位 |
|---|---:|---:|---:|---:|---|---|
| 0 | 116 | 550 / 750 | 0.004832 | 0.002891 | 否 | 否 / 否 |
| 1 | 117 | 247 / 247 | 0.001639 | 0.002804 | 是 | 否 / 否 |
| 2 | 118 | 428 / 428 | 0.001846 | 0.002131 | 是 | 否 / 否 |
| 3 | 211 | 271 / 271 | 0.000159 | 0.000151 | 是 | 是 / 是 |

三条原记录成功的轨迹中，两个后端都只复现了布局 3。布局 1 的 NPU 单关节最大误差为 0.05471 弧度，发生在第 35 步首次抓取期间。原记录上限为 750 步，原生环境在重置时先稳定场景，本地直接载入布局。记录缺少积木位姿、接触和 GPU 物理证据。回放不重新调用策略，不能推算闭环成功率或确认 GPU 一致性。

仅转换需要 PyArrow。下载上述版本的 `data/chunk-000` 中四个 Parquet 文件，将该目录设为 `records`。在已构建 CPU 和 NPU 扩展的环境中运行。

```bash
python -m pip install pyarrow==20.0.0
episodes=(116 117 118 211)
for layout in 0 1 2 3; do
  file="$records/file-${episodes[$layout]}.parquet"
  record="$build/hybrid-$layout.npz"
  python "$port/hybrid_reference.py" "$file" --layout "$layout" --out "$record"
  for backend in isaac-cpu isaac-npu; do
    PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/replay_hybrid.py" "$record" \
      --layout "$layout" --backend "$backend" --out "$build/$backend-$layout"
  done
done
```

## 原生对照

如需严格配对，在昇腾环境和安装了[官方模拟器](README.zh.md)的 RTX 机器上分别使用相同布局和动作文件采集，将两个目录放到同一机器执行最后一条命令。原生采集要求启用 GPU 物理，三路 CUDA 渲染同步，物理步长为 4 毫秒。两端可设置相同的 `--every N` 抽帧，物理状态仍逐步记录。开启 Fabric 后，采集器从渲染相机的 Fabric 世界矩阵读取外参，避免读取未同步的 USD 手腕位姿。该路径只通过了模拟接口测试。

```bash
python "$port/compare_isaac.py" capture --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --actions "$build/cpu/reference.npz" --out "$build/ascend"
python "$port/compare_isaac.py" capture --backend isaac --assets "$ROBODOJO_ASSETS" \
  --source "$ROBODOJO_SOURCE" --actions "$build/cpu/reference.npz" --out "$build/rtx"
python "$port/compare_isaac.py" compare --gpu "$build/rtx" --npu "$build/ascend" --out "$build/comparison.json"
```

比较器核对 RGB、毫米深度、相机标定、关节、方块位姿和最后一个子步的 18 对方块接触。退出码 0 表示采样值完全相同，1 表示有差异，2 表示对照无效。当前还没有原生 RTX 配对数据。
