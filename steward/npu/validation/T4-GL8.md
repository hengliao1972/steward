# T4-GL8 渲染版本与配对评测

在仓库根目录运行 `python steward/npu/validation/summarize_gl8.py` 可从[逐场景记录](t4-gl8.csv)重新计算表中结果。2026-12-25 10:02 UTC+8 截取当时完成的全部 142 个场景，每种方法各 7,200 张 RGB-D。五组均已覆盖，完成顺序受场景耗时影响。全量计划为 930 个场景，以下结果仅代表当前子集。

## 版本和入口

| 选项 | 实际路径 | 历史来源 |
| --- | --- | --- |
| native | 环境原生 MuJoCo 或 SAPIEN，设备取决于环境 | [#65](https://github.com/hengliao1972/steward/pull/65) 接入机器人端口 |
| cpu | 原生 MuJoCo 使用 Linux OSMesa，RoboTwin 使用 Mesa Lavapipe | 本次增加显式软件渲染选项 |
| t2 | npu_tex，贴图白模和几何光栅化 | [#62](https://github.com/hengliao1972/steward/pull/62) 后端，[#92](https://github.com/hengliao1972/steward/pull/92) 算子 |
| t3 | MuJoCo 走 tex_lit PyTorch，RoboTwin 固定为 #93 之前的 Python 着色器 | [#65](https://github.com/hengliao1972/steward/pull/65) 的端口与 [#93](https://github.com/hengliao1972/steward/pull/93) 前的实现。单独传 tex_lit 仍保留原来的自动选择行为 |
| t4 | T2 几何结合 Ascend C 融合着色。MuJoCo 默认 Gouraud + GL8，RoboTwin 使用 SAPIEN GGX | [#92](https://github.com/hengliao1972/steward/pull/92) 几何、[#93](https://github.com/hengliao1972/steward/pull/93) 融合 PBR 及本次保真与运行时改造。[#94](https://github.com/hengliao1972/steward/pull/94) 提供独立的 OpenUSD 离线接入，在线评测无需加载 USD |

[#50](https://github.com/hengliao1972/steward/pull/50) 的动态后端和 [#88](https://github.com/hengliao1972/steward/pull/88) 的混合后端仍可手动指定。[#106](https://github.com/hengliao1972/steward/pull/106) 将内置 World 切至贴图网格。[#104](https://github.com/hengliao1972/steward/pull/104) 提供 [#96](https://github.com/hengliao1972/steward/pull/96) 的 18 项 v2 验证入口。复查历史任务成功率时显式选择 native。下表是 v2.1 像素回放，不能推断抓取或任务成功率。

- 自进化在 `[task]` 或单个 `[[benchmark.jobs]]` 下写 `renderer = "t3"`。任务级别提供默认值，单个作业可以覆盖。自定义命令须消费 `STEWARD_BENCH_RENDERER` 或 `{renderer}`。
- `steward up`、`steward-rsi bench-driver` 和 `python -m steward_rsi.baseline` 支持 `--renderer`。命令行优先于 `STEWARD_BENCH_RENDERER`。外部基准选择 serve、ego 或 agent。smoke 只做原生连通检查。直接运行检出版本的端口、`planar_bridge.py`、三个八卡配置和 `launch_npu_8card.sh` 均默认 `auto`。控制台正式运行向子进程传递用户请求的版本，保留自动回退能力。本机预览与 smoke 使用原生路径。
- `auto` 在 LIBERO 系列、RoboCasa、MetaWorld、RoboTwin 和内置 World 分配了单张 `NPU_DEVICE` 时优先 T4。其他端口保留 native。未分配卡时告警并使用原生环境。按 [NPU 构建说明](../README.md) 安装对应卡型的算子，配置工作进程解释器和 `STEWARD_NPU_TEX_VENDOR`。RoboTwin 需要 Lavapipe，非标准安装可用 `STEWARD_LAVAPIPE_ICD` 指向其 JSON。
- 自动模式下遇到已处理的渲染进程、导入、显存或采集错误时发出 RuntimeWarning，改用软件渲染。请查看 port.log、eval.json 的 renderer / renderer_runtime、RoboTwin 的 renderer.json 和 World 的 renderer-failure.txt。已采集过 T4 的回退局需排除出纯版本统计。无效配置、缺少 CPU 驱动、模拟器或控制器异常仍会报错。显式固定版本时禁止自动切换。内置 World 在线需要实例 ID，T3 仅用于离线 RGB-D 对比。
- `STEWARD_MUJOCO_COVERAGE=legacy` 复查旧投影，`STEWARD_MUJOCO_SHADING=ggx` 选择实验性 GGX。GL8 只用于 Gouraud。GL8 对视口裁剪后的顶点按 1/256 像素量化。阴影、透明层、反射、纹理过滤和共边采样仍可能与 OpenGL 有差异。算子生成及逐字节检查见[构建流程](../ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/ascrip_kernels/README.md)。

## 数据构成

| 基准 | 计划 train / validation / test | 完成 train / validation / test | 图像尺寸 | 每状态相机数 |
| --- | --- | --- | --- | --- |
| LIBERO 系列 | 104 / 26 / 350 | 12 / 5 / 44 | 360×360 | 2 |
| RoboCasa | 213 / 53 / 50 | 42 / 5 / 5 | 360×360 | 3 |
| MetaWorld | 36 / 9 / 5 | 7 / 1 / 1 | 480×480 | 2 |
| RoboTwin | 32 / 8 / 10 | 7 / 2 / 3 | 320×240 | 3 |
| Steward 内置 | 22 / 6 / 6 | 4 / 1 / 3 | 480×360 | 3 或 5 |
| 合计 | 407 / 102 / 421 | 72 / 14 / 56 | | |

按 v2.1 分组、分区和零起始索引保留场景标识。每项一次固定初态，帧 0 为初态，帧 1 至 19 为脚本运动。MuJoCo 每次前进四个物理步，有 mocap 时将首个目标沿 x 轴先移 4 mm 再反向，帧 10 起反向。选取首个质量大于 0.05 kg 的铰链所在刚体对应的自由度，无匹配则取首个可用自由度，速度先设 0.7 再设 −0.5。三种方法使用相同状态和相机。RoboTwin 以初始关节向量和 3 倍帧序号生成确定性关节目标，记录官方相机、物体位姿并回放。未使用专家示范。每项只抽取一个初态，不能覆盖全部随机化组合。

## 稳态 RGB-D 与精度

设备为昇腾 910C，CANN 9.0.1，多作业并发。CPU 基准使用 MuJoCo 3.3.1 OSMesa 或 SAPIEN 3 Lavapipe。RoboTwin 采用无阴影配置。测量对象为本次启动器集成前的 T4 渲染实现，显式启用 GL8，三条管线均重新运行。T4 核对融合算子回执，MuJoCo 额外核对 GL8。130 个 MuJoCo 场景均出现 T3 局部算子回 CPU 的告警，T4 此类告警为 0。T3 时间包含这些开销，无法据此推断纯 NPU 算子加速比。

| 基准 | 场景 | CPU / T3 / T4 稳态 ms | T3 / T4 SSIM ↑ | T3 / T4 RGB MAE ↓ | T3 / T4 深度 MAE mm ↓ | T4 实例一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO | 61 | 224.11 / 1710.27 / 29.76 | .97418 / .97420 | 1.734 / 1.735 | 2.4296 / .0043 | 99.990% |
| RoboCasa | 52 | 267.71 / 1976.72 / 38.80 | .94274 / .95186 | 4.442 / 3.615 | 46.0537 / .0170 | 99.998% |
| MetaWorld | 9 | 206.37 / 4880.85 / 58.44 | .77740 / .98257 | 24.897 / .778 | 1.3163 / .0233 | 99.874% |
| RoboTwin | 12 | 663.25 / 666.14 / 14.65 | .99495 / .99495 | .651 / .651 | .8216 / .8216 | 未测 |
| Steward | 8 | 160.15 / 1334.15 / 30.47 | .97350 / .97351 | 3.284 / 3.284 | 17.1841 / .1019 | 99.753% |
| 场景等权 | 142 | 272.46 / 1899.37 / 33.65 | .95191 / .96827 | 4.190 / 2.358 | 19.0294 / .0847 | 99.970%（130 项） |

稳态取帧 1 至 19 的每相机 RGB-D 调用耗时，含读回，RoboTwin 三相机批次按三等分。先对每个场景求均值，再对场景等权平均。计时不含保存、控制、模型决策及单独读取掩码。首个调用均值为 CPU 3277、T3 2811、T4 6934 ms，RoboTwin 首次计整批。进程启动与显式初始化发生在计时前，首次调用仍可能触发延迟加载。该测量没有量化跨任务常驻进程带来的收益。

精度取全部 20 帧，逐视图相对 CPU 计算。SSIM 使用亮度 0.299R + 0.587G + 0.114B、7×7 均值窗口并去除三像素边界。RGB MAE 按 0–255 三通道计算。深度统计包括背景，仅排除原生非有限值，本批为 0 个。深度误差超过 10 mm 的像素占比由 2.4303% 降至 0.0279%。实例一致要求对象编号和类型同时相等，T3 未提供掩码。

修复前的 142 项 T4 稳态均快于 T3，但 8 项 LIBERO 的 SSIM 比 T3 低超过 0.001。最大场景深度 MAE 出现在 `robotwin-train-022`，T4 为 9.8552 mm。首帧开销、剩余样本和端到端任务成功率仍需单独评估。

## LIBERO 右上角亮线复测

GL8 量化后，墙面细长三角形可以覆盖原始三角形外的像素中心。Gouraud 着色按原始顶点计算插值权重。将负权重截为零后，另两个权重之和可能超过 1，导致纹理采样偏移。PyTorch 参考实现和 `SapienBatchPbrShade` 现在将超出的权重归一化。部署时需重建融合算子并重启渲染进程。

从已完成的前 104 项 LIBERO 中选出修复前 SSIM 比 T3 低超过 0.001 的全部 11 项，含首批 8 项。在 910C 上按相同状态和相机重放 CPU、原 T4 和修复后 T4，每项 20 帧、双相机、360×360。T3 沿用同场景原始记录。修复前 T4 的 440 张图像逐张重算 SSIM 与原记录相同。两版 T4 均核对 GL8 和融合算子回执，逐像素比较两版深度与实例掩码，全部相同。

[11 项复测明细](libero-edge.csv)按场景等权汇总。对 CPU 的平均 SSIM 为 T3 0.981688、原 T4 0.980451、修复后 T4 0.982117，11 项修复后均超过 T3。T4 全图 RGB MAE 从 1.4443 降到 1.4262。`line_mae` 只测 `agentview` 的亮线位置，左上角为原点，行 78、列 240 至 359，220 张图像的 RGB MAE 从 40.69 降到 2.34。稳态每视图均值从 18.133 ms 变为 18.126 ms，单次配对不足以说明提速。此定向复测与上表分别统计。
