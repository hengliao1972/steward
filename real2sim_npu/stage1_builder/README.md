# 1214 从实拍重建的复现补充

这份补充面向可读 Ascend NPU 共享目录的同学。代码在 Git，原片、Panda/Piper 资产和模型权重在机器上。无需旧场景 XML 或历史存档动作。原目录下的 `run_dsh_vision_fast.sh` 用于已有场景的视觉控制，视频建模请用本目录的入口。

## 在 Ascend NPU 上检查

在仓库根目录运行。将 `REAL2SIM_DEPLOY_HOME` 设为共享部署根目录，其中包含 `projects/real2scene_npu` 和 `miniconda3/envs/ta_sam3`。如已设好，跳过第一行。使用自己的普通账号和独立输出目录。

```bash
export REAL2SIM_DEPLOY_HOME=/path/to/shared/deployment
export R2S_RUNTIME=/path/to/steward_runtime
export R2S_RUNS="$HOME/real2sim1214-runs"
S=real2sim_npu/stage1_builder
V="$REAL2SIM_DEPLOY_HOME/projects/real2scene_npu/cleanroom/videos"
python3 -B real2sim_npu/services/preflight.py existing
bash "$S/run_stage1_npu.sh" --check --fix-compiler
```

第一条检查读取常驻 SAM3 和基础模型服务的健康状态。12 月 17 日的 7450 进程三个模型均已加载，旧配置路径却不可见。请保留进程，重新部署前查阅[服务说明](../services/README.md)。第二条检查仅用 CPU 和本机回环地址，不调用付费模型。它校验 71 个机器人文件并分别加载和步进，导入 Git 内的 7430 后端，检查 22 个 DSH 工具，核对六份视频的 SHA-256 并各抽两帧，编译两个合成测试场景并做原版物理检查。

| 场景 | 共享目录下的原始文件 |
| --- | --- |
| Franka1 | `ar2s_ep_091_real.mp4` |
| Franka2 | `ar2s_ep_052_real.mp4` |
| Franka3 | `ar2s_ep_089_real.mp4` |
| Franka4 | `unseen_mustard_real.mp4` |
| Piper1 | `piper_pink_real.mp4` |
| Piper2 | `piper_orange_real.mp4` |

[视频指纹](videos.sha256)对应历史原片。Git 的 `assets/*_3col_*` 是含对照结果的展示片，不能用作输入。12 月 17 日另一次实验给两条 Piper 做过单机位裁剪，不能与这里的历史输入混算。

## 实际运行

只对允许发给所选模型的输入执行。每次启动会把指定原片复制为随机目录中的 `real_video.mp4`，复制[清单内的机器人资产](robots/README.md)，创建临时 DSH 用户目录及仅回环可访问的独立后端。无需启动 7430、7460 或抢占新卡。DSH 能执行本地命令，提示词和随机文件名不能提供操作系统隔离。评估时请用仅有必要目录读取权限的独立账号或容器。

```bash
# 交互输入自己的 DeepSeek API Key，仅此次进程使用，按 API 规则计费
bash "$S/run_stage1_npu.sh" --fix-compiler --deepseek "$V/ar2s_ep_091_real.mp4"
```

也可用自己的本机 OpenAI 兼容网关。设置 `R2S_LLM_BASE_URL` 为 `http://127.0.0.1:<port>/v1`，用密钥管理器传入临时网关令牌 `PROBE_FORWARD_TOKEN`，运行时省略 `--deepseek`。默认模型为 `deepseek-flash`，可用 `R2S_MODEL` 调整。不要将密钥写入配置、命令行或 Git。日志和抽样图可能包含实拍内容，保留在个人目录。

入口执行感知、场景编译和物理核验，不执行旧版的抓取任务。检查每次报告的目录内 `compiler.txt`、`input.sha256`、`events.jsonl`、`dsh_stderr.txt`、`model.xml` 和 `verified_qa.json`。退出 0 只说明模型能载入且旧物理检查通过。要单独检查物件、机器人、相机、背景和几何是否与原片一致。模型中包含指向本次资产目录的路径，迁移时也要迁移引用的文件并更新路径。

## 原版与修复模式

- 省略 `--fix-compiler` 保留部署版编译器的原有行为。在 MuJoCo 4.1.0 上，`--check` 的双臂 Piper 测试通过，单臂 Franka 可复现 `repeated name 'world'` 并返回 2。两维 `table_size` 也会引起原版索引错误。
- 加上 `--fix-compiler` 给单臂添加 `arm_` 前缀，并在合并时保留 Panda 网格路径。仅有长宽时沿用原版默认厚度 0.04 m，编译响应记录实际尺寸。Panda 的全零初姿使第 4 关节越界，测试中前臂与手掌最大穿透 30.24 mm。修复模式的编译和 QA 初始化使用机器人文件自带的 `arm_home`，并验证不会改变物件初姿。容器探测异常按失败处理。外部渲染器同样要在创建数据时加载这个 keyframe，直接创建 `MjData` 仍是零姿态。
- 两种模式下的工具仍包含 1214 的局限。机器人注册表没有 G1，场景提示中有旧样本编号启发式，物理检查也无法证明视频语义正确。入口不把原文件名传入提示词。修复模式的结果应单列。

## 代码来源和验证范围

- [服务部署清单](../services/deployment.json)与[机器人资产清单](robots/workspace.sha256)记录了 Ascend NPU 核查时的代码与资产指纹。路径、临时目录、DSH 插件装载、内联流程说明、停在建模阶段和可选修复均为本次整理结果。Git 内的 `steward/src` 替代旧脚本指向的外部 `tree_stock`，未修改 `steward/dsh`。
- 7430 缺失的模块为 `geometry_prior`、`physical_prior`、`sysid`、`franka_executor`、`robot_registry`、`pbr_env_synthesizer`、`physics_qa_v2`、`scene_compiler_v2`、`photoreal_upgrade` 和 `generic_dsh_tools`。临时后端禁用公共 SAM3/SAM3D 备用地址。模型服务使用本机 18461 和 7450，可设置 `SAM3_PORT` 和 `FOUNDATION_PORT`。
- 无共享环境时可分别设置 `REAL2SIM_PYTHON`、`R2S_VIDEO_DIR`、`R2S_ROBOT_SOURCE` 和 `R2S_DSH_MODULES`。Python 3.11 需 OSMesa 和[部署版 CPU 依赖](requirements-cpu.txt)。也可在 `steward/dsh` 以 Node 22.19 或 24 运行 `pnpm install --frozen-lockfile`，使用默认的 `node_modules`。DSH CLI 和工具包为 `0.2.1-rc.3`。另需按[服务文档](../services/README.md)准备模型和环境。
- 12 月 17 日使用 Git 基线及这份补充在 Ascend NPU 的独立目录检查。两个修复模式合成场景通过编译和 QA，六份实拍输入通过校验和抽帧。真实 DSH 对本地模拟模型的请求包含 22 项工具。未据此重新计算历史 6/6，也未以这组检查验证六段视频的端到端重建。
