# 可选的昇腾 NPU 后端

[English](README.md) | 中文

本包提供可选的昇腾渲染与感知后端。分配昇腾卡后，评测入口在八套 MuJoCo 端口默认选择 T5，在 RoboTwin 和内置 World 默认选择 T4。仅导入 `steward_npu` 不会开启渲染。早期 toy 装配测试见 validation 目录。模型权重需单独准备。

## 组成

- `perception/sam3_api_srv.py`：可配置的 SAM 3 文本提示分割服务，支持 CUDA 或 NPU。
- `perception/graph_accel.py`、`decoder_meta.py`：可选的 NPU 图回放和主机侧元数据缓存，用开关显式启用。

物理和场景元数据仍在 CPU 上；像素求交、阴影、光照和纹理采样在 NPU 上执行。

## 依赖和安装

验证环境：910B3 64 GiB、CANN 8.5.2、Python 3.11、torch/torch_npu 2.10.0，
模拟端 MuJoCo 3.17.0。分割端还需 SAM 3 和本地 `sam3.pt`。
先按机器实际环境准备 CANN、动态库、匹配的 PyTorch/NPU 依赖；本包不会自动升级这些。
SAM 需要四处兼容改动：固定官方版本与补丁见`dependencies/README.md`，
补丁的前后文件哈希也已记录。不要直接用任意未修改的 SAM 安装代替。

在需要导入本包的 Python 环境中执行（依赖已准备好时）：

```sh
python -m pip install --no-deps -e /path/to/this/directory
```

模拟进程与 NPU 工作进程可以使用不同 Python 环境，两边均需安装本包或配置 `PYTHONPATH`。
模拟端需要原 Steward 和 MuJoCo；工作进程需要 NumPy、torch、torch_npu。

## 启动分割服务

```sh
export ASCEND_RT_VISIBLE_DEVICES=0
python -m steward_npu.perception.sam3_api_srv \
  --device-type npu --devices 0 --ckpt /path/to/sam3.pt \
  --host 127.0.0.1 --port 18230 --memory-fraction 0.45 \
  --npu-text-cache 16 --npu-empty-box-fastpath --npu-empty-geometry \
  --npu-shared-geometry --npu-batched-postprocess --npu-graphs
```

`--devices` 为可见设备中的逻辑编号；兼容旧参数名 `--gpus`。不加优化开关则走普通
推理路径。CUDA 模式用 `--device-type cuda`，不能带 NPU 专用开关。接口是 `/api/health` 与 `/api/segment`；具体请求格式、
缓存限制、日志参数见英文 README。服务没有鉴权，按原部署方式放在可信网络中。

## 速度与成绩

同场景、单路渲染耗时，包含场景更新及 RGB/深度/编号回传，单位秒/帧：

| 画面 | A800 SXM4 80GB | Kunpeng 920 CPU | 910B3 NPU |
| --- | ---: | ---: | ---: |
| 头部 2560×1920 | 0.2561 | 1.3095 | 0.6702 |
| 广角 480×360 | 0.00535 | 0.1410 | 0.1859 |
| 手部 848×480 | 0.01158 | 0.1600 | 0.2122 |

CPU 用 OSMesa/llvmpipe、8 线程；机器为四路 Kunpeng 920，共 192 核。
GPU 主机为双路 Xeon Platinum 8358P，共 64 核。
NPU 在头部大图上比 CPU 快，小图更慢；三种画面均比 A800 慢。

另一次一/二路并发测试中，NPU 单路延迟分别为头部 0.723/0.949 秒、广角
0.198/0.239 秒、手部 0.237/0.265 秒，总吞吐提高约 1.52/1.58/1.75 倍。
对应 CPU 延迟为 1.328/1.301、0.171/0.155、0.191/0.168 秒。
没有同条件 GPU 双路结果。原始汇总 CSV 在 `validation/`。

**装配策略不变的首批 8 局，四卡、每卡两路、每局最多 180 分钟：20 毫米判据 1 局成功，
6 毫米判据 0 局成功。** 成功局约 81.7 分钟首次达到四颗，131.1 分钟结束，
最大横向误差 16.55 毫米。32 局的批次正在进行。

渲染仍有限制：仅针对不透明盒子/圆柱、透视相机、方向光与 RGB 立方体纹理。
不支持通用网格、透明材质、完整 OpenGL 阴影/抗锯齿等效果。NPU 与 GPU/CPU 的图像
不是逐像素一致，边缘可能有很大的深度误差。

## T4 版本选择与评测

分配昇腾卡后，八套 MuJoCo 基准的评测与自进化入口默认优先使用 T5。MuJoCo 默认 Gouraud 着色与 GL8 覆盖规则。视口量化使三角形额外覆盖像素时，Gouraud 着色会归一化插值权重，避免纹理采样越过边缘。使用前需重新构建包括 `SapienBatchPbrShade` 在内的算子。`STEWARD_MUJOCO_COVERAGE=legacy` 可恢复旧投影。详见[版本与 PR 对照、回退规则、逐场景数据和测量方式](validation/T4-GL8.md)。

## T2 贴图白模渲染（`npu_tex`）

`renderer_tex/` 是另一个独立的渲染后端，用 AscendSim 的 Ascriptor T2 渲染器（Ascend C 算子）绘制实时 MuJoCo 场景：不打光的贴图白模，即材质颜色或贴图颜色乘一个固定方向的白模系数，没有光源、阴影和高光。深度（米，与 MuJoCo 相同）和分割（每像素 `objid`、`objtype`）与 `mujoco.Renderer` 一致。不限于 toy 配置，支持长方体、圆柱、球、胶囊、平面和网格（含网格 UV 贴图和立方体贴图；2D 自动贴图坐标已导出，但尚未与原生图像对照）。与 MuJoCo 一样剔除背面，`STEWARD_NPU_TEX_CULL=0` 改为双面绘制；不绘制 `mjGEOM_SDF`、高度场、天空盒和 site 贴图。

`steward/npu/ascendsim/` 存放 `npu_tex` 使用的 T2 渲染器和场景导出代码，源自 AscendSim（Apache-2.0，见 `ascendsim/LICENSE`）：`common/npu_ascriptor_t2/`（`src_tree/src` 下的 Python 包 `proxy2real_render`、Ascend C 算子工程和 `compile.sh`）供 NPU worker 使用，`libero/torch_gpu/fast_tex/{mj_dump,mjx_dump,mujoco_export}.py` 用于仿真进程里的场景导出。`STEWARD_ASCENDSIM_DIR` 可让后端改用别处的副本。

Ascend C 算子编译一次：

```sh
cd steward/npu/ascendsim/common/npu_ascriptor_t2
ASCEND_TOOLKIT_HOME=/path/to/cann ASCENDSIM_NPU_PYTHON=/path/to/python ./compile.sh
```

默认编译目标是 910B。使用 A3 时，运行 `./compile.sh` 时设置 `ASCENDSIM_COMPUTE_UNIT=ascend910_93` 和 `ASCENDSIM_BUILD_DIR="$PWD/build-a3"`。请用新的输出目录，启动工作进程前将 `STEWARD_NPU_TEX_VENDOR` 指向 `$PWD/build-a3/custom_op/vendors/customize`。

`ASCEND_TOOLKIT_HOME` 默认是 `/usr/local/Ascend/cann-8.5.2`。`ASCENDSIM_NPU_PYTHON` 是装有 torch_npu 的解释器；也可以改用 `ASCENDSIM_CONDA` 指定 conda 根目录，使用其中的 `ta_sam3` 环境。算子包输出到 `common/npu_ascriptor_t2/build/custom_op/vendors/customize`，即 `STEWARD_NPU_TEX_VENDOR` 的默认值；只有在别处编译时才需要设置这个变量。

```sh
source /path/to/cann/set_env.sh
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
export NPU_DEVICE=0 STEWARD_RENDER_BACKEND=npu_tex
python -m steward_npu.renderer_tex <steward.cli arguments>
```

模型的第一帧在仿真进程里把编译后的 `MjModel`（几何、逐三角形材质、贴图）导出到 `STEWARD_NPU_TEX_CACHE`（默认在系统临时目录下按用户区分），键为模型数组、可见 geom/site 组、MuJoCo 版本和导出代码的哈希；改动单个 geom 的颜色、组、尺寸或位置会重新导出。之后每帧只发送导出物体的世界位姿和相机（取自 `mjv_updateScene` 的视锥，自由相机和各传感器的近平面都适用）。每个仿真进程一个常驻 worker 进程独占一张卡并保留已上传的场景；一帧的 RGB、深度和分割一次算出，经共享内存返回。`STEWARD_NPU_TEX_PYTHON`（或 `STEWARD_NPU_PYTHON`）指定 worker 的解释器，需要 NumPy、PyTorch、torch_npu 和本包。测试：`tests/test_renderer_tex.py`（只用 CPU）；硬件对照：`tests/compare_renderer_tex.py`。

延迟 PBR 着色器一次分配对齐的四通道纹理图集，逐层写入各张纹理的 mip 数据。转换当前图片仍需要临时存储空间，进程显存上限和 HBM 预算均生效。

MuJoCo T4 默认采用 Gouraud 着色，支持纯色及纹理天空盒和固定在世界坐标系中的刚体灯。非纯色天空盒只在未命中几何的像素上由 CPU 采样。双线性过滤在单个立方体面内截断，接缝和抗锯齿效果可能与 OpenGL 不同。T4 按 MuJoCo 3.3 的透视投影系数还原背景深度，结果可能与远裁剪面距离不同。使用分割类型 -1 判断未命中。每盏投影灯使用一张最大 4096 × 4096 的深度图，每层颜色都要多算一次光照。各视角在刚体位姿相同时复用阴影图，运动后重新生成。硬深度测试和 8 位颜色累加会使阴影边缘和高光与原生结果有差异。不透明网格等深时，后绘制的几何体优先。

在 MuJoCo 的 GL8 路径中，T5 分别比较物体位姿和相机外参，FP32 数值一致时复用设备上的对应数据。每个采样点仍独立投影并测试深度。当三个颜色采样点包含中心点且没有投影光源时，工作进程可以将三者合批光栅化。背景只在前景透光处着色，反射只在镜面可见处着色。多个采样点共用中心背景时，背景着色范围取各采样点半透明区域的并集。

T4 Gouraud 对可见圆柱的几何和材质三角形统一使用模型的 `vis.quality.numslices` 切分数。在启用的 site 组内，T4 Gouraud 使用单独的昇腾几何批次处理透明度为负的辅助标记。与 MuJoCo 3.3.1 一致，这些标记不改变 RGB，但可以写入深度和分割结果。天空盒、阴影和反射仍使用主通道的可见性。透明度为零的标记保持隐藏。可通过 `last_timing["worker"]["depth_site_pass"]` 核对是否执行了辅助标记渲染。复用常驻进程时，仿真端和工作进程需要使用匹配的版本。

生成与校验 (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/ascrip_kernels/README.md`)覆盖 GL8 视口投影和融合着色的工程清单。按算子工程说明 (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/custom_op/README.md`)构建。Gouraud 默认将顶点量化到 1/256 像素，主通道与辅助标记都需要设备回执。旧版工作进程或算子不能通过该检查。详见[实测与版本选择](validation/T4-GL8.md)。

单独运行 MuJoCo T4 时，工作进程启动和 CPU 导出并行。[RSI 渲染对比](../rsi/README.zh.md)还会在串行任务间复用工作进程。T4 在设备上只保留一个场景，加载不同的场景前先释放旧场景。磁盘缓存使用 `STEWARD_NPU_TEX_CACHE`。T4 跳过离线预览色、纹理统计和重复的 T2 着色图集。查看 `TexNpuRenderer.last_timing` 中的 `load_wait_s` 可以了解导出结束后的等待时间。加载场景时，`worker_load` 记录 `worker_pid`、`resident_hit` 和进程启动时的 `worker_import_s`。导入耗时可能与导出重叠，也可能发生在前一任务。

worker 把显存上限设为整卡的 `STEWARD_NPU_TEX_MEMORY_FRACTION`（默认 0.4）。MuJoCo 的批量分配检查沿用该额度，适用于 RoboCasa 厨房等大贴图场景。其他 T2 调用方的显存预算默认为 7680 MiB。可用正整数 `STEWARD_NPU_HBM_BUDGET_MB` 按 MiB 设置预算，MuJoCo 仍受 worker 额度限制。渲染器在创建时的 NPU 流上复用相同规格的相机批次缓冲区。结束使用时调用 `close()` 释放资源。绘制哪些 geom 由调用方的 `MjvOption.geomgroup` 决定，与 `mujoco.Renderer` 相同：第 0 组的碰撞 geom 会被画出，除非调用方像 robosuite 那样隐藏该组。与 worker 之间的消息只含普通 Python 值（像素走共享内存），所以仿真进程和 worker 可以用不同的 NumPy 版本，例如 RoboCasa 用 NumPy 2、worker 用 NumPy 1.26。`install()`（`python -m steward_npu.renderer_tex` 会调用）在设置了 `NPU_DEVICE` 时启动 worker 并等它导入完 torch_npu/CANN，使导入不拖慢第一帧（任务线程最多等 10 秒）；`STEWARD_NPU_TEX_EAGER=0` 改为在第一次渲染时启动。fork 出的子进程会启动自己的 worker。

## T6 算子选择

使用 `--renderer t6` 时按仿真器选择算子。为 MuJoCo 和 ManiSkill2 设置标准的 `STEWARD_NPU_TEX_VENDOR`。RoboTwin 和 ManiSkill3 使用 `STEWARD_SAPIEN3_VENDOR`，SimplerEnv 使用 `STEWARD_SAPIEN2_VENDOR`。这些变量指向各构建目录下的 `custom_op/vendors/customize`。仅运行一类任务时，也可直接将 `STEWARD_NPU_TEX_VENDOR` 指向该类算子。保留对应的 `build_record.json`，用独立目录分别构建。

```sh
python -m proxy2real_render.custom_op.build --sapien3-materials --sapien3-raster --output build-s3
python -m proxy2real_render.custom_op.build --sapien2-normals --output build-s2
```

## SimplerEnv 的 RGB-D 观测

在 SimplerEnv 的 SAPIEN 2 端口选择 `STEWARD_BENCH_RENDERER=tex_lit`，再用
`SX_NPU_FUSED=1` 启用实验性的 AscendC 融合 RGB-D 着色器。`SX_NPU_AUDIT=1` 可记录
每批融合调用。该适配器需要已编译的算子，融合不可用时会报错。端口初始化和第一次反照率采集仍使用原生渲染。

标准 RGB-D 包装器和实拍背景合成模式可加用 `SX_FAST_RGBD=1`。适配器直接返回所有相机的
RGB-D 图像，分割的前两个通道均为实体 ID。场景、相机或照片变化时需重建端口。
合成前和合成后的 RGB 精度应分别统计，深度始终来自几何。

同时启用上述两个开关后，在 Linux 上设置 `SX_PIPELINE=1` 可先提交所有分辨率的渲染请求，再等待各路 RGB-D 帧。模拟器在缓冲区复用前读取各工作进程的共享内存快照。Google Robot 和 WidowX 都保留原控制器。

## 在昇腾上运行 RoboTwin 渲染

在装有 SAPIEN 3、RoboTwin 2.0 及其资产的 Linux 环境中，进入 `steward/npu` 运行评测。按上文步骤编译包含 PBR 算子的 T2 包。将 `ASCEND_TOOLKIT_HOME` 指向配套的 CANN 安装目录，将 `RT_ROBOTWIN_ROOT` 指向 RoboTwin 仓库。渲染子进程需要装有 torch_npu 的 Python 环境。

```sh
export STEWARD_NPU_PYTHON=/path/to/npu/python
export STEWARD_NPU_TEX_VENDOR="$PWD/ascendsim/common/npu_ascriptor_t2/build/custom_op/vendors/customize"
export NPU_DEVICE=0
export STEWARD_NPU_PBR_BACKEND=ascendc
python benchmarks/robotwin_bench.py --robotwin-root "$RT_ROBOTWIN_ROOT" --renderer tex_lit --tasks place_empty_cup --seed 100000 --camera-type D435 --no-shadows --warmup 5 --steps 30 --physics-steps 50 --action-steps 0 --save-snapshot run/frames --out run/result.json
```

`tex_lit` 批量渲染多相机几何信息，再执行 PBR 延迟着色。用 `STEWARD_NPU_PBR_BACKEND=torch` 运行 PyTorch 参考实现。未设置时允许回退到 PyTorch。评测算子时用 `ascendc`，算子不可用就报错。查看 `runtime` 中各后端的采集次数及 `shadows_active` 的实际值。评测脚本默认给 `tex_lit` 开启阴影，传入 `--no-shadows` 可关闭。评测以外的渲染器默认关闭阴影，可用 `SAPIEN3_NPU_SHADOWS=1` 开启。

渲染器通过共享内存传输图像，在 `SAPIEN3_NPU_CACHE_DIR` 或渲染工作目录中缓存场景，并在同一宿主进程内复用渲染子进程。设置 `SAPIEN3_NPU_RESIDENT_WORKER=0` 后，关闭渲染器会停止子进程。`SAPIEN3_NPU_REQUEST_TIMEOUT_S` 默认为 180 秒。

设置 `SAPIEN3_NPU_MATERIALS=1` 可启用双面几何、线性光透明合成和未命中射线的环境光底色。导出时在部件内合并相同位置，逐面角保留法线和 UV。对于本地 glTF 文件，仅当三角面数量匹配的所有图元都声明了 `doubleSided` 时才补反面。开启法线坐标系修正后，两个绕序都保留源法线，贴图扰动后再将法线朝向相机。

处理细小的 SAPIEN 3 网格时，在已配置的构建环境中运行 `python -m proxy2real_render.custom_op.build --sapien3-materials --output <build>`，设置 `STEWARD_NPU_TEX_VENDOR=<build>/custom_op/vendors/customize`，并保留相邻的构建记录。派生内核降低了三角形边向量叉积模长平方的判定阈值，保留亚毫米网格的 UV 插值。此选项和 `--sapien2-normals` 互斥。开启材质开关后，PyTorch 参考实现使用相同的较小阈值。

融合着色器将前景视角与看见无基础色贴图半透明表面的相机所需的透射像素一起处理。前六次采集有两次看见透明表面时，之后分别光栅化不透明场景和紧凑的透明网格，省去第二次全场景几何计算。对于两端面双面、轮廓相同且对齐坐标轴的薄片，后绘制端面可见时近似为两个等辐亮度的透明层。边缘遮挡可能存在偏差。RoboTwin 按最前层的不透明度对深度加权。ManiSkill3 通过 `opacity_depth=False` 读取前表面深度。暂不支持纹理透明度、任意多层透明叠加和透明阴影。

设置 `SAPIEN_NPU_NORMAL_FRAMES=1` 可开启逐三角形法线贴图方向修正。SAPIEN 3 融合渲染器使用独立缓存，先核对本地 GLB 与导入网格的逐面角位置、法线和 UV，再使用模型切线及其手性。SAPIEN 2 导出器优先使用网格提供的切线和副切线。无法验证方向时沿用 UV 推导的基底。融合路径在导出时选择线性贴图变体，仅修正坐标轴符号，未插值完整的顶点切线。两个材质选项默认关闭。

使用 SAPIEN 3 光栅路径时，在独立构建中同时传入 `--sapien3-materials --sapien3-raster`，让 `STEWARD_NPU_TEX_VENDOR` 指向该构建，配合材质和法线开关启用 `SAPIEN3_NPU_RASTER=1`。该路径按截断方式输出 RGB8，省略未用的 mip 层，为未提供切线且带法线贴图的双面 glTF 图元插值生成的切线基底。法线纹理槽的标签指向顶点缓冲区末尾每面六条 float4 记录。工作进程检查构建记录，缓存使用独立命名空间。仅当大体量刚性网格的包围盒在全部相机视锥外时跳过该网格，输出保留原始三角形编号。

实时 SAPIEN 3 光栅路径未命中缓存时，渲染器在提取网格期间启动工作进程，在设备初始化期间校验 CRC 并私有映射几何和材质。小型共面标识和接触面可使用原始局部绘制数据、物体四元数与 FP32 窗口深度。能恢复俯仰角的水平相机和提供匹配 ROS 四元数的腕相机使用齐次裁剪与 FP32 仿射变换。相邻三角形跨越视锥边界时，仍按各自裁剪情况舍入视口坐标。主机仅为有界重叠区准备候选，设备按可见性与原面归属限制替换，仅更改着色编号。对部分出画的小型边缘，可逐像素比较顶点顺序不同的重合三角形。缺少变换信息或重叠区过大时仍使用近似覆盖率。每局最多缓存 16 份接触面投影，每处边缘最多缓存 16 个窗口，按位姿和相机参数区分。连续的透射相机使用张量切片。

独立 Ascend C 构建记录顶点变换、裁剪投影、区间打包和图块光栅化四个头文件的摘要。投影按跨步访问三个顶点平面，向量化计算 XY 范围。跨相机分派图块行，每次最多打包 48 列，每列循环使用 4 个数据包，在行末统一等待尾包写入完成后复用缓冲区。光栅化每次最多读取连续 16 个数据包。玻璃后方斜视接触面的量化深度与相对深度判断不一致时，同一批可采样两种材质。每台相机除透射层外最多增加一张稀疏采样图，三目最多着色九张图，返回三组 RGB-D。

非 glTF 平面四边形若法线恒定、UV 覆盖完整，并使用边长至多 2048 像素且水平连续段总数不超过 16384 的文件透明掩码，则按半覆盖阈值细分。小型网格内不透明三角形完全重合、绕序及角点法线一致时，优先采用唯一带纹理的面。薄片在四个 float32 深度间隔内覆盖重合的不透明表面。这些近似仍无法复现任意多层透明、亚像素透明度过滤和不同物体间的 Vulkan 深度竞争。

SAPIEN 2 融合渲染可在已配置的构建环境中运行 `python -m proxy2real_render.custom_op.build --sapien2-normals --output <build>`，生成独立算子包。保留同一次构建的记录，设置 `STEWARD_NPU_TEX_VENDOR=<build>/custom_op/vendors/customize` 和 `SX_NPU_S2_NORMALS=1`，保留可见表面的法线贴图方向，并按原生材质选择最近邻或双线性采样。仅法线槽携带采样标记，其他贴图仍用原有采样方式。此选项默认关闭，需要上述派生内核。

T6 验证使用 [sapien_quality.py](benchmarks/sapien_quality.py)，对齐状态、相机矩阵和原生目标掩码。每项任务至少 5 个种子，覆盖干净和随机场景或等价配置。纳入官方相机、多角度近景、适用的抓取、抬升、翻转、倾倒状态，以及法线、透明、金属度、粗糙度专项。合成前后分开评分。每个视角的整图和目标 RGB SSIM 都应达到 0.95，报告均值、最低值及未达标数。目标内完整的 7×7 窗口不足 50 个时标为缺测。报告 RGB MAE、深度、掩码重叠度、首帧、稳态及实际融合次数。回退样本不计入加速。

在本目录执行 `python benchmarks/t6_quality.py manifest.json episodes.jsonl`，统一验收十二套机器人基准。清单把 `SUITES` 中的各套基准映射到任务列表。按[样例](tests/test_t6_quality.py)逐行写入配对记录，从实测变换生成状态和相机位姿标识，分别记录外观与轨迹标识。每条轨迹采样至少 20 个状态，覆盖全部官方相机和两个近景角度。分别核验机器人运动、物体运动或接触、任务成功。回放 RoboCasa 时，在当前 GL 上下文中调用 [t6_quality.py](benchmarks/t6_quality.py) 的 `robocasa_rgbd`，从同一渲染过程读取颜色和深度。单独渲染分割图会改变天空和透明表面的深度。SimplerEnv 同时保留原图和合成图。命令分开报告覆盖缺口和 SSIM 未达标，两者都会返回非零退出码。ManiSkill2 使用独立的设备着色路径。只有 RGB-D 时使用原生实例掩码并报告深度重叠度，预测实例标签留空。

`total_obs` 统计每次物理步进后的渲染更新及 RGB-D 采集耗时，不含场景初始化、预热、物理步进和动作执行。传入 `--concurrency 4 --cards 0,1,2,3` 可并行运行。按实际经过时间计算的吞吐量包含物理步进。同步吞吐量用相同帧序号的最大耗时估算，进程之间不逐帧同步。使用 `benchmarks/compare_reports.py` 的 `--reports`、`--ref-snapshot`、`--test-snapshots` 比较任务及种子相同的目录，例如 `run/frames/place_empty_cup/tex_lit`。单独运行 `benchmarks/kunpeng_phys_bench.py --urdf /path/to/X5A.urdf` 可测量合成双臂场景。

## 离线渲染 OpenUSD 场景

在 `steward/npu` 目录下，用安装了 NumPy、Pillow 和 OpenUSD（`usd-core`）的 Python 环境导出场景。示例按米读取仓库中的 AgileX 机器人，增加一盏平行光，并根据机身和双腕上的相机生成三个 320×240 的针孔视图。渲染使用上文配置的 T2 算子目录和 NPU 解释器。跨机器运行时只需复制导出的场景包。

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python benchmarks/agilex_usd_fixture.py --out-dir run/usd
python -m steward_npu.sim_bridge.usd_export --usd run/usd/agilex.usda --cameras-json run/usd/cameras.json --camera-name head --task agilex --episode pose0 --out-pack-dir run/pack
STEWARD_NPU_PBR_BACKEND=ascendc "$STEWARD_NPU_PYTHON" benchmarks/isaac_npu_eval.py --pack-dir run/pack --npu-device 0 --warmup 5 --steps 30 --out-dir run/npu
python benchmarks/compare_reports.py --reports run/npu/isaac_npu_eval.json
```

如需 RTX 参考帧，在带有 RoboDojo 资产的 Isaac Sim 5.1 和 Isaac Lab 环境中运行 `python benchmarks/isaac_bench.py --robodojo-root /path/to/RoboDojo --task-name stack_bowls --resolution 320x240 --save-snapshot run/rtx --out run/rtx.json`，使用新的快照目录。在能访问引用资产的机器上，用 `run/rtx/scene_flat.usdc`、对应的 `run/rtx/cameras.json` 和实际任务名另行导出场景包。将这个包和 `--gt-dir run/rtx` 一起传给 NPU 评测脚本。相机平移量和深度均以米为单位。

每次计时覆盖固定姿态下的全部相机，包括设备同步和 RGB-D 回读，排除场景初始化、物理步进和策略推理。没有参考帧时只报告性能。有参考帧时，先确认 `parity_valid`，再看 RGB 峰值信噪比、深度误差和轮廓交并比。视角或通道缺失、深度图没有共同命中像素都会使对比无效。材质和灯光转换只能近似还原 RTX 的着色效果。

## 验证

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

检查范围和在 NPU 机器上的回归结果见 `validation/README.md`。
