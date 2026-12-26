# NPU 渲染与本机 SAM 3

以下命令从 `steward/experiments/agentic` 执行，适用于独立 Linux 实验副本。Bridge 与 Universal Lite 共用端口。物理模拟在各基准自己的 Python 环境里运行，渲染工作进程和 SAM 3 各自只看见分配的物理卡。`port96.py` 默认使用 `auto`，分配卡后优先 T4。使用 `--renderer t2` 或设置 `STEWARD_BENCH_RENDERER=t2` 可复查旧版简化材质。

## 准备

1. 按 [DSH 工具安装说明](TOOLS.md) 编译并注册工具。执行一次 `bash prepare_profile.sh`。它只在新建的 `profile/` 内生成模板，启用原生工具，关闭文件、命令、网页及额外代理等能力。启动器每局再创建独立的 DSH 配置。
2. 在允许使用 Docker 的运行主机执行 `docker build -t steward-perception-python:1 ../../docker/perception-python`。准备基准适配器与素材、三个虚拟环境、CANN、与设备匹配的 PyTorch 和 torch_npu、SAM 3 源码与权重。LIBERO 需要额外的 MuJoCo 3+ 相机进程。
3. 使用与当前源码匹配、包含 GL8 和融合着色的算子，或在匹配的构建机运行下面的脚本。输出目录须为新目录，目标芯片可选 `ascend910b` 或 `ascend910_93`。构建依赖包括 CMake、C++ 编译器、decorator、attrs、protobuf、psutil 与 NumPy。将输出目录下的 `build/custom_op/vendors/customize` 作为 `STEWARD_NPU_TEX_VENDOR`。跨机部署可解压生成的芯片压缩包并指向解压后的 `customize`。

```bash
bash render/rebuild_t2.sh ../../npu "$BUILD_PYTHON" "$NEW_BUILD_DIR" ascend910b
```

## 每台机器的配置

使用已激活的 Steward 环境或设置 `STEWARD_PYTHON`。以下仅为配置示例，需改成当前机器的绝对路径与实际分配的设备。启动脚本默认读取本目录未入库的 `agentic.local.sh`，也可以用 `STEWARD_AGENT_ENV` 指向可信的 Bash 文件。将文件权限限制为本人可读写。SSH 启动的 worker 也需能读取这些配置。

```bash
export STEWARD_BENCH_ROOT="$HOME/data/steward-benchmarks"
export STEWARD_VENVS="$HOME/envs/bench"
export ASCEND_TOOLKIT_HOME="$HOME/cann"
export STEWARD_NPU_TEX_VENDOR="$HOME/npu/customize"
export RENDER_PY="$HOME/envs/npu/bin/python"
export LB_SIDE_PY="$HOME/envs/mujoco3/bin/python"
export SAM_PYTHON="$HOME/envs/sam3/bin/python"
export SAM_CKPT="$HOME/models/sam3.pt"
export SAM_SRC="$HOME/src/sam3"
export SAM_CARDS=0
export SAM_WIDTH=1
```

`STEWARD_VENVS` 下分别使用 `libero/bin/python`、`robocasa/bin/python`、`robotwin/bin/python`。可选的 `LIBERO-master/` 和 `config-libero/` 放在同级。基准目录需包含 `scenarios/*.toml`、固定版本的 `config/benchmark-splits.v2.json` 及对应资产。`SAM_CARDS` 是物理设备号列表，多个设备用半角逗号分隔。`SAM_WIDTH` 是每个 NPU 编号对应的芯片数，双芯片时设为 2。服务只监听环回地址，端口默认为 36800 加物理设备号，可用 `SAM_PORT_BASE` 调整。Agent 使用的 `DEEPSEEK_API_KEY` 由部署环境注入。无需把密钥写入模板、代码或日志。

## 检查与停止

以下示例假定分配了物理设备 0，端口 37220 空闲。开始前检查设备归属。SAM 启动器拒绝抢占已有作业，停止操作只针对本目录登记且通过进程身份核验的服务。

```bash
bash boot.sh port96.py check
bash sam/serve.sh start 0
bash sam/serve.sh probe 0
bash boot.sh port96.py libero 1 0 37220 first-check
bash sam/serve.sh status 0
bash sam/serve.sh stop 0
```

第一项核对 PR #96 的 18 个 v2 验证选择器。v2.1 更新了 LIBERO 测试集，验证任务及初态仍按 v2 选择。

`probe` 对 SAM 3 仓库自带的卡车图执行真实分割，将结果和掩码存入 `sam/<卡号>/`。传感器检查使用全新标签，读取首路 RGB-D 并核对 `preflight/<标签>/npu_frames.jsonl` 的设备归属。T4 审计要求实际执行 `SapienBatchPbrShade`，只计算几何的批次不计入 T4。发生 CPU 回退时写入 `renderer-failure.txt`，纯 NPU 实验拒绝该局。`port96.py` 单独预检 `native`、`cpu`、`t3` 时只检查传感器响应。`trial.py` 仅接受可审计的 T2、T4。渲染审计按批记录，`batch` 是视角数，`npu:0` 是进程内设备号，`card` 才是物理号。以上检查不启动模型任务。要继续手动运行 Agent，请保持 SAM 运行，完成后再停止。
