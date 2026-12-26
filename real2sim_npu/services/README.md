# 1214 的 SAM3 和基础模型服务

## 在 Ascend NPU 上直接复用

已有服务占用 18461 和 7450。进入 `real2sim_npu` 目录，先检查两个本机服务。

```bash
python3 -B services/preflight.py existing
```

默认仅请求 `127.0.0.1:18461/api/health` 和 `127.0.0.1:7450/health`，不发图、不推理、不重启。SAM3 要有就绪工作进程。7450 逐项核对。已加载的模型可继续复用，尚未加载的模型必须能看到配置。健康检查不能证明三个模型都能推理。12 月 17 日实际 GET 显示三个模型均已加载，三个旧路径配置检查却均为假。此时工具返回成功并发出告警，请保留原进程，按下文独立核对资产。7430 调用方默认使用这两个端口。若之前设置过其他地址，可以在自己的终端设回本机。

```bash
export SAM3_URL=http://127.0.0.1:18461
export AR2S_SAM3_URL="$SAM3_URL"
export REAL2SCENE_FOUNDATION_URL=http://127.0.0.1:7450
```

同学可在 Ascend NPU 使用现有共享根目录。将 `REAL2SIM_DEPLOY_HOME` 设为部署账号的目录，里面有 `projects/real2scene_npu`、`ta_npu/sam3_src`、`models/sam3` 和 `miniconda3/envs/ta_sam3`。若已经按上级说明设置，直接执行下列命令。

```bash
python3 -B services/preflight.py assets
# 可选，逐字节读取约 16 GB，连同独立 VAE 一起验 SHA-256
python3 -B services/preflight.py assets --sha256 --with-vae
```

仅使用已授权的读取权限。这里没有权限修改、模型下载、后台进程管理或凭据配置。服务探测不依赖共享目录，资产检查不需要访问服务。

## 部署来源与差异

[deployment.json](deployment.json) 记录 2026 年 12 月 17 日在 Ascend NPU 只读采集的包版本、配置、代码和权重 SHA-256。环境为 aarch64、glibc 2.34、Python 3.11.18、CANN 9.1.0、驱动 26.1.1.1、torch 和 torch_npu 2.10.0、torchvision 0.25.0。它反映核验当日的磁盘内容，无法回推 12 月 14 日所有进程的内存状态。

- 旧版 `real2sim_npu/` 中的 `start_sam3_card3.sh` 从仓外引入 SAM3 服务。这里的 [steward_npu](steward_npu/) 五个 Python 文件来自同仓 `steward/npu/src/steward_npu`（提交 `1982afb7bba0a39221b476c6299885649aeb87f0`），均与远端启动器引用的版本逐字节一致。保留[原许可](steward_npu/LICENSE)。服务接收 multipart 的 `file` 和 JSON 字符串 `options`，例如 `{"prompts":[{"text":"cup"}]}`。提示项只允许 `text`。缺少文件、传空提示或添加其他字段会返回 422。该服务不提供 SAM3D。
- SAM3 母包由部署环境从 `ta_npu/sam3_src` 可编辑安装，版本为 0.1.0，目录缺 Git 元数据。其四个 Ascend 适配文件与 Steward Git 的便携补丁产物哈希均不同。精确复用请指向原目录。随附的 [SAM3 锁定信息](dependencies/sam3-pin.json) 与 [Ascend 补丁](dependencies/sam3-ascend-image.patch) 来自同一个 Steward Git 提交，供另建环境使用，未验证与共享版本逐像素等价。
- 旧版 `real2sim_npu/server.py` 对应 7450，哈希与远端项目根目录 `server.py` 相同。远端未提交的 `start_server.sh` 用 ta_sam3 环境、一个可见物理卡、逻辑设备 0 启动它。旧文件把模型根固定为 `/data/real2scene_npu`，核查时该路径下没有模型与推理代码。实际文件在部署账号的项目目录。仅凭磁盘文件不能确定现有进程是否用了另一个入口或路径映射。
- [foundation.py](foundation.py) 以 Git 原文件为基础，保留三个 POST 路由、参数、返回结构和推理过程。模型及输出改用配置路径，监听回环，健康接口报告本机名，输出文件名拒绝目录分隔符与空字节。没有保留旧机器的绝对依赖路径。Hunyuan 只做几何推理，未提供贴图服务。
- Hunyuan3D-2.1 候选基线为部署 Git HEAD `82920d643c0dc2f7bfd7255f45f62d386edfe60c`，另有两份未提交修改。[部署补丁](dependencies/hy3dshape-1214.patch) 与部署目录两文件的 `git diff -U3 HEAD` 逐字节相同。它允许后处理模块缺失，并对新版 Transformers 的注意力层权重名作转换。目标 checkpoint 必须含 `conditioner`，此补丁未覆盖其他格式。

## 必需的外部文件

| 组件 | 来源标识 | 路径 |
|---|---|---|
| SAM3 | facebook/sam3 | 共享目录 `models/sam3/sam3.pt` 或 `SAM3_CKPT` |
| Depth Anything V2 | depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf | 模型目录下 `depth-anything-v2-metric-indoor/` |
| SigLIP | google/siglip-so400m-patch14-384 | 模型目录下 `siglip-so400m-patch14-384/`，包含分词器 |
| Hunyuan3D | tencent/Hunyuan3D-2.1 | 模型目录下 `hunyuan3d-2.1/hunyuan3d-dit-v2-1/{config.yaml,model.fp16.ckpt}` |
| Hunyuan3D 推理源码 | Tencent Hunyuan3D-2.1 | `HUNYUAN3D_ROOT/hy3dshape/hy3dshape/pipelines.py` |

上表根据部署源码、配置和随模型保存的说明辨识。四个实际使用的权重共约 15.7 GB。另记录了单独的 VAE 配置和权重，原服务从 DiT checkpoint 读取内置 VAE。此交付未包含权重、外部完整仓库、驱动、CANN 或机器环境镜像。外部文件沿用各自的授权和访问条件。

## 另建服务时使用

已有服务健康时跳过本节。新部署的默认根为 `real2sim_npu/external`，可由 `REAL2SIM_MODEL_ROOT` 替换。默认从根下的 `models`、`repos/sam3`、`repos/Hunyuan3D-2.1` 读取。可分别设置 `REAL2SIM_MODELS`、`SAM3_ROOT`、`HUNYUAN3D_ROOT` 和 `SAM3_CKPT`。7450 输出默认在自己的 `real2sim_npu/external/outputs/7450`，可改 `REAL2SIM_7450_OUTPUTS`，避免写入部署账号的目录。

在已配套 Ascend、torch、torch_npu 的个人 Python 3.11 环境中，用以下示例安装额外包。清单是部署直接依赖的版本记录，未锁定所有传递依赖。SAM3 声明 ftfy 6.1.1，现场实际用 6.3.1。启动器从源码目录导入母包，无需重装共享环境。需要离线包时使用所在环境提供的 wheel 目录。

```bash
python -m pip install -r services/requirements-sam3.txt -r services/requirements-7450.txt
```

只在自己的全新源码副本中应用补丁。以下示例假设两份上游仓库已经按指定提交检出。

```bash
svc="$(pwd)/services"
# facebookresearch/sam3，提交 7f473cfd983d5eb43040ff608f66bff0d7bdcb53
git -C "$SAM3_ROOT" apply --check "$svc/dependencies/sam3-ascend-image.patch"
git -C "$SAM3_ROOT" apply "$svc/dependencies/sam3-ascend-image.patch"
# Tencent Hunyuan3D-2.1，提交 82920d643c0dc2f7bfd7255f45f62d386edfe60c
git -C "$HUNYUAN3D_ROOT" apply --check "$svc/dependencies/hy3dshape-1214.patch"
git -C "$HUNYUAN3D_ROOT" apply "$svc/dependencies/hy3dshape-1214.patch"
python -B services/preflight.py assets --sha256
```

启动器从 `CANN_SET_ENV` 或 Ascend 默认安装目录读取环境。用 `REAL2SIM_PYTHON` 指定个人解释器，未指定时优先部署根下的 ta_sam3，再回退至 python3。每个进程必须显式选择一个已分配的物理卡号。示例采用备用端口，避免与已有服务争用。

```bash
# 分别在两个终端以前台方式运行。提前设置两个分配到的物理卡号。
SAM3_PORT=18471 SAM3_NPU="${SAM3_NPU:?set allocated index}" bash services/start_sam3.sh
FOUNDATION_PORT=7451 FOUNDATION_NPU="${FOUNDATION_NPU:?set allocated index}" bash services/start_7450.sh
# 另一个终端只做健康检查
SAM3_PORT=18471 FOUNDATION_PORT=7451 python3 -B services/preflight.py existing
```

若本补丁的启动器使用备用端口，请导出 SAM3_PORT 和 FOUNDATION_PORT。单独运行旧 7430 时还需更新前文的三个 URL。SAM3 默认进程显存比例 0.45，可由 `SAM3_MEMORY_FRACTION` 覆盖。运行 `python3 -IBS services/test_services.py` 可离线核对接口、哈希和脚本语法。实际重启和新环境推理未执行。
