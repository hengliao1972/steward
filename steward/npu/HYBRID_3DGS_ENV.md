# 3DGS 混合渲染共享虚拟环境构建指南

本文档面向 **同机共享虚拟环境** 部署模式：同一台昇腾 NPU 机器上由管理员维护一份只读的 3DGS NPU 虚拟环境，其余开发者拉取 Steward 代码后只需配置环境变量即可使用，无需各自重复安装 CANN、`torch_npu` 与 `gauss_splat`。

仿真主进程（Steward / MuJoCo）与 3DGS NPU 渲染 worker 通过子进程隔离，两边可使用不同的 Python 虚拟环境与 NumPy 版本；不开启 3DGS 混合渲染时，默认纯 Mesh 渲染路径不依赖本环境。

## 1. 基础环境要求

- 硬件：昇腾 NPU（已验证 910B3，aarch64）
- CANN：`Ascend-cann-toolkit` 8.5.2（默认路径 `/usr/local/Ascend/ascend-toolkit`）
- Python：3.11（与编译 `gauss_splat` 扩展时使用的 ABI 保持一致）
- 外部代码：`veld-system-gitcode`（需包含 `ora_infer/`，提供 `torch21_compat` 等适配模块）
- 3DGS 资产：场景对应的 `.ply` 高斯资产目录（如 `catalog.json` 中 `gs_source` 指向的路径）

## 2. 构建同机共享虚拟环境（管理员执行一次）

### 2.1 创建共享环境

建议使用独立目录（如 `/opt/steward-envs/veld` 或共享 conda 环境），避免放在个人 `$HOME` 下：

```bash
conda create -y -p /opt/steward-envs/veld python=3.11
```

### 2.2 安装匹配的 PyTorch、`torch_npu` 与 `gauss_splat`

`gauss_splat` 的 C++ 扩展（`gsplat_c*.so`）与 PyTorch/`torch_npu` 的 C++ ABI 强绑定，必须安装同一配套版本（勿随意升级 `torch`，否则会出现 `undefined symbol`）：

```bash
ENV_PY=/opt/steward-envs/veld/bin/python
ENV_PIP=/opt/steward-envs/veld/bin/pip

# 1. 安装与当前 CANN 8.5.2 及 gauss_splat wheel 配套的 torch 和 torch_npu
"$ENV_PIP" install <torch-wheel> <torch_npu-wheel>

# 2. 安装 gauss_splat（使用与上述 torch 同 ABI 编译的 wheel 或源码编译）
"$ENV_PIP" install <gauss_splat-wheel>

# 3. 安装基础依赖（NumPy 1.26 与 Pillow / SciPy / plyfile）
"$ENV_PIP" install "numpy<2" pillow scipy plyfile

# 4. 以 editable 模式挂载 steward_npu（不自动升级已有 torch/torch_npu）
"$ENV_PIP" install --no-deps -e /path/to/steward/steward/npu
```

### 2.3 放置 `veld-system-gitcode` 并设置共享权限

将 `veld-system-gitcode` 放到同机共享只读路径（例如 `/opt/steward-envs/veld-system-gitcode`），并开放同机用户读/执行权限：

```bash
chmod -R a+rX /opt/steward-envs/veld /opt/steward-envs/veld-system-gitcode
```

## 3. 环境自检

在激活 CANN 后执行以下检查，确认 `torch_npu` 与 `gauss_splat` 可正常导入且能初始化光栅化器：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
unset PYTORCH_INSTALL_PATH PYTORCH_NPU_INSTALL_PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export ASCEND_RT_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/steward-envs/veld/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/opt/steward-envs/veld-system-gitcode/ora_infer:${PYTHONPATH:-}"

/opt/steward-envs/veld/bin/python -c "
import torch21_compat, torch, torch_npu, gauss_splat
torch.npu.set_device(0)
r = gauss_splat.Rasterizer(build_mask_workspace_factor=64)
print('OK:', torch.__version__, torch_npu.__version__, type(r))
"
```

## 4. 其他开发者使用方式

拉取仓库并准备好常规 Steward `.venv` 后，只需导出共享环境路径即可，无需再安装 NPU 依赖：

```bash
# 指定物理 NPU 卡号
export NPU_DEVICE=0
export ASCEND_RT_VISIBLE_DEVICES=0

# 指向同机共享 3DGS 虚拟环境与 veld 目录
export VELD_PY=/opt/steward-envs/veld/bin/python
export VELD_ROOT=/opt/steward-envs/veld-system-gitcode

# 接入在线混合渲染后端后，worker 解释器同样指向该共享 Python：
export STEWARD_RENDER_BACKEND=npu_hybrid
export STEWARD_NPU_HYBRID_PYTHON=/opt/steward-envs/veld/bin/python
# 可选：若 3DGS 与 T2 mesh 渲染分卡运行，可单独指定 3DGS 卡号
# export STEWARD_NPU_HYBRID_DEVICE=1

# 绑定 3DGS 资产（二选一）：
# 方式 A：显式 JSON 清单（[{"entity": "<body_or_entity>", "ply": "/abs/gaussians.ply", "import_shift": [0,0,0]}]）
export STEWARD_HYBRID_MANIFEST=/path/to/hybrid_manifest.json
# 方式 B：直接指定 Steward 场景 JSON（自动从 open-objects 解析 gaussians.ply）
# export STEWARD_HYBRID_SCENE=/path/to/scene.json
# export STEWARD_HYBRID_ROOT=/path/to/steward-data-root
```

在线任务执行入口（透传原 `steward.cli` 参数）：

```bash
python -m steward_npu.renderer_hybrid <steward args>
```

混合渲染的 RGB 会隐藏已绑定 3DGS 的道具 mesh，再合成 3DGS 外观。相机深度使用完整场景的 mesh 深度，包含这些绑定道具。

离线混合渲染验证入口（位于 `steward/` 目录）：

```bash
# 单帧混合渲染
sh assets/open-objects/tools/run_hybrid.sh var/steward-oo oo-libero-ego

# 任务视频离线混合渲染
sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
```

## 5. 常见问题排查

- **`Failed to load the backend extension: torch_npu` 或 `TORCH_LIBRARY` 重复注册**：确认已设置 `export TORCH_DEVICE_BACKEND_AUTOLOAD=0` 并执行 `unset PYTORCH_INSTALL_PATH PYTORCH_NPU_INSTALL_PATH`。
- **`GLIBCXX_3.4.31 not found`**：将共享环境的 `lib` 目录（`/opt/steward-envs/veld/lib`）放到 `LD_LIBRARY_PATH` 最前面，优先使用 conda 自带的 `libstdc++.so.6`。
- **`gsplat_c*.so: undefined symbol`**：`PYTHONPATH` 中混入了其他虚拟环境的 `torch`（或环境内 `torch` 版本与 `gauss_splat` 编译时不一致）。清理 `PYTHONPATH` 中其他 conda/venv 的 `site-packages`，并确认 `torch` 与 `gauss_splat` 为同一套 ABI 构建。
