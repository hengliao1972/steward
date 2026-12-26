# 在 Steward 运行 RoboDojo

[English](README.md) | 中文

这个适配器在独立目录注册 `bench:robodojo`，不改变 PR96 的任务划分和计分。

| 后端 | 支持范围 | 结果含义 |
|---|---|---|
| `cpu`（默认） | 42 个仿真任务和 12 个 `_random` 变体 | 用 MuJoCo 计算物理和 CPU 射线交点，读取双臂 X5 网格及官方布局。控制器、碰撞体、光照和表面材质是近似实现，用颜色区分纹理块。 |
| `cpu-usd` | 全部 54 个 CPU 配置 | MuJoCo 动力学，使用 OpenUSD 网格和纹理生成 CPU RGB-D 观测。 |
| `physx`、`isaac-cpu` | `stack_blocks` | 独立 PhysX CPU 动力学配合 X5 摄影棚光照，可直接运行或通过修改后的 SimulationApp 启动。 |
| `isaac-npu` | `stack_blocks`、`fold_clothes`（单件长袖上衣，无杂物） | 单卡运行 AscendC 双臂动力学和三路 T2 RGB-D 渲染。查看构建步骤和实测报告（[英文](ISAAC-NPU.md)、[中文](ISAAC-NPU.zh.md)）。 |
| `isaac`（实验性） | 上游安装中带双臂 X5 布局的任务 | 调用原生任务动作和奖励函数，需要已安装的 Isaac Sim 与 RTX 硬件。尚未在该硬件上实测。 |

## 启动 CPU 场景

在已装好 Steward Python 依赖的环境中，进入 `steward/` 执行以下命令。共享目录只存放资产，每台机器单独注册本地清单。

```sh
python -m pip install mujoco==4.0.1 numpy scipy Pillow
python benchmarks/robot_ports/robodojo/install.py --root ./dojo-local --assets /path/to/Assets
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode smoke
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode serve --bench-set task=push_T_random --bench-set seed=0 --bench-set layout=0
```

使用[固定版本的官方资产](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets)。CPU 需要 `Assets` 里的 `Robots/x5/meshes/*.STL` 和所选的 `Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<layout>.json`。除 `stack_blocks` 和 `stack_blocks_by_language` 外，还需挂载对应物体及干扰物的 `Object/RoboDojo/<kind>/<category>/<index>/metadata.json`。清单记录绝对路径，默认使用执行注册的 Python，可用 `--python` 另选解释器。移动代码或切换环境时，请换一个本地清单目录。

`smoke` 检查三路 RGB-D、空等步数、任务指令和左肩实际运动。`serve` 打印端口地址。`ego` 和 `agent` 模式默认使用 Universal Lite，并保留在线 Python 沙箱、分割和三插件的动作门控。正式使用前请配置隔离镜像与分割服务。在 Windows 上调用 SAM 同样需要配置分割服务。`agent` 还需配置机器人智能体。

查看 V0 的 CPU 实验报告与复测步骤（[英文](REPORT.md) | [中文](REPORT.zh.md)）和 [10 局数据](results.csv)。

## CPU 纹理渲染

从仓库的 `steward/` 目录运行。Linux 需要 Python 3.11、开发头文件、venv 和支持 C++17 的 g++。直接挂载上文的官方 `Assets`，或用 Hugging Face CLI 单独下载资产目录，保留文件结构。以下预览无需安装 Isaac Sim、PyTorch 或 RTX 驱动。把示例路径换成实际资产根目录。

```sh
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --include 'Assets/*' --local-dir ./dojo-data
```

```sh
port="$PWD/benchmarks/robot_ports/robodojo"
build=$(mktemp -d)
python3.11 -m venv "$build/venv"
. "$build/venv/bin/activate"
python -m pip install -r "$port/requirements-cpu-usd.txt"
bash "$port/build_raster.sh" "$build"
export PYTHONPATH="$build:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2
export ROBODOJO_ASSETS="$PWD/dojo-data/Assets"
python -m pytest -q "$port/test_raster.py"
python "$port/preview_usd.py" classify_objects_by_language --assets "$ROBODOJO_ASSETS" --out "$build/preview" --wrists
python "$port/preview_usd.py" all --assets "$ROBODOJO_ASSETS" --out "$build/gallery" --wrists --jobs 4
```

打开输出目录的 `index.html` 查看图册、原图和深度图，查看 `timings.csv` 对比加载与渲染耗时。每次选择空目录。默认只采集头部，`--wrists` 增加两路腕部。内存有限时省略 `--jobs 4` 串行运行。以下是 910B 的实测样例，种子和布局均为 0。[54 个配置的计时记录](cpu-render-times.csv)每项只采集一次三路首帧，不衡量任务成功率。

| [`classify_objects_by_language`](examples/classify_objects_by_language.png) | [`pick_from_conveyor_by_image`](examples/pick_from_conveyor_by_image.png) | [`stack_bowls_random`](examples/stack_bowls_random.png) |
|---|---|---|
| ![classify_objects_by_language](examples/classify_objects_by_language.png) | ![pick_from_conveyor_by_image](examples/pick_from_conveyor_by_image.png) | ![stack_bowls_random](examples/stack_bowls_random.png) |

通过 Steward 启动时，用 `--extensions` 将编译目录写入新的场景清单。端口在独立环境运行，保留注册时的虚拟环境和编译目录。

```sh
python "$port/install.py" --root "$build/bench" --assets "$ROBODOJO_ASSETS" --extensions "$build"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo --bench-root "$build/bench" --bench-mode smoke --bench-set backend=cpu-usd
```

预览脚本逐相机记录首次无缓存的 RGB 和毫米深度图，再发送一个动作。头部相机计时包含共用的阴影计算，场景加载和图像编码单独计算。X5 腕部相机已改用上游的内禀 XYZ 旋转约定，V0 报告使用的是旧朝向。

`cpu-usd` 光栅器读取 USD 基色、面组材质和环境贴图，通过一张阴影图近似照明。程序化 MDL、玻璃和间接光仍有差异。刚体跟随仿真位姿，按钮和盖子跟随关节偏移。衣物跟随根节点移动，暂不显示布料形变，液体粒子尚未渲染成液面。部分视觉线索与使用颜色编码的 CPU 任务不同。图像和奖励仅用于开发验证。

### PhysX 堆叠试验

两个 PhysX 后端都读取 X5 表面材质、相机外壳和支架。请保留完整的 `material_0122` 目录，包括 MDL、基色、法线和 ORM 贴图。使用 Fineline 地面的布局还需要完整的 `material_0564` 目录。渲染器通过 HDR 环境反射、接触阴影和边缘平滑近似摄影棚光照。深度取自 RGB 滤波前的可见几何。54 个配置的图册使用 `cpu-usd`。

用 CMake 编译独立的 PhysX SDK 后可选择 `--bench-set backend=physx`。如需 `--bench-set backend=isaac-cpu`，在隔离目录对 [Isaac Sim 5.1 源码](https://github.com/isaac-sim/IsaacSim/tree/v5.1.0) 应用随附补丁。修改后的 SimulationApp 通过自定义生命周期运行 CPU 场景，这条路径未使用原生 Kit、RTX 或 Isaac Lab。各组件遵循各自的上游许可。

```sh
bash "$port/build_physx.sh" "$build"
export STEWARD_ISAAC51_SOURCE="$build/isaac51"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v5.1.0 https://github.com/isaac-sim/IsaacSim.git "$STEWARD_ISAAC51_SOURCE"
git -C "$STEWARD_ISAAC51_SOURCE" apply "$port/isaac51_cpu.patch"
python -m pytest -q "$port/test_physx.py" --basetemp="$(mktemp -d "$build/stack-XXXXXX")"
```

通过 CLI 运行 `isaac-cpu` 时，注册新清单并同时指定 `--extensions "$build" --isaac-source "$STEWARD_ISAAC51_SOURCE"`，选择 `--bench-set backend=isaac-cpu`。请在独立进程运行堆叠测试。测试利用已知初始位置发送关节指令，抓取并堆叠三个积木。X5 第三连杆用单个凸包近似，接触材料有所简化。通过只代表这条脚本轨迹可执行，不能据此判断与原生渲染的一致性或基准成功率。

## 动作与结果

固定坐标系的 +X 向右，+Y 向前，+Z 向上。每个路点对应一次 25 Hz 动作，双臂各有六个关节目标（弧度）和一个归一化夹爪开度。未指定的目标保持不变。同步双臂命令请省略 `ticks`。Bridge 和 Lite 由端口推进仿真时钟。路点支持 `tcp_left`、`tcp_right`、`gripper_left`、`gripper_right` 和关节映射。以下 HTTP 命令移动左肩并闭合右夹爪。

```json
{"joints":{"L_joint1":0.15},"gripper":{"R":"close"}}
```

请读取实际编码器和 `openingM` 确认执行效果，不能仅凭闭合指令推断抓取成功。RGB-D 使用 OpenCV 相机轴，深度为沿光轴的毫米距离，0 表示未命中。观察和等待均不消耗动作步。仿真动作结果不确定时，本局作废并拒绝继续执行。

每次运行的日志保存在 `batches/benchmarks` 下的独立目录。`smoke.json` 表示接口测试结果。CPU 和 `isaac-npu` 任务是否完成只看 `eval.json` 的 `development_success`，`success` 固定为假。统计正式成功率时应排除这些开发局。原生模式读取终局仿真奖励，在默认 RGB 之外额外请求深度。本适配器不含视频评分或排行榜提交。

## CPU 覆盖范围

运行 `python benchmarks/robot_ports/robodojo/dojo_tasks.py` 查看 54 个区分大小写的配置名及动作步数上限。通过 `--bench-set task=...`、`--bench-set seed=...` 和 `--bench-set layout=...` 选择已有布局。随机变体会加载存档中的场景和干扰物。此处不含真机任务。

两个原始堆叠场景沿用 V0 的几何和判定。其余 52 个配置使用存档位姿、元数据包围盒、组合碰撞体和分任务开发判定。简化形状和颜色代替 USD 网格和纹理，颜色提示可能降低识别难度。数字块、按钮、插杆、插槽、托盘、铰链和传送带支持交互。拧螺母检查套入后的旋转，不模拟螺纹。液体用小球近似，衣物用铰接面板近似。模仿排序、麻将和井字棋通过脚本移动物体来模拟辅助臂，图片提示使用目标缩小模型。这些差异会影响难度和完成判定。

资产测试对每个配置选一个布局，推进 25 个动作，检查编码器位移并读取三路 RGB-D。测试仅验证启动和动作链路，不能据此推算策略成功率或确认每个任务都能完成。上文 V0 报告只覆盖原始两个堆叠任务。

## 原生环境和验证

按 [RoboDojo 上游说明](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/d419d611ff7c5541be986c43e63420fa70e792c8) 安装子模块、Isaac 依赖及完整资产，确保上游仓库的 `Assets` 指向同一份数据。注册时使用 `--root ./dojo-isaac --source /path/to/RoboDojo --python /path/to/isaac/python`。运行时指定 `--bench-root ./dojo-isaac --bench-set backend=isaac`。每次启动一个环境，由 Steward 本地提供动作。布局不存在或场景不稳定时中止。

设置 `ROBODOJO_ASSETS` 和 `ROBODOJO_SOURCE` 指向资产目录与上游仓库，安装 PyYAML 和 OmegaConf，运行 `python -m pytest benchmarks/robot_ports/robodojo`。上游模型发生变化时，核对变更后用 `python benchmarks/robot_ports/robodojo/generate.py /path/to/RoboDojo /path/to/Assets` 重新生成机身描述。
