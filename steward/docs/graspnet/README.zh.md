# Contact-GraspNet (CGN) 服务部署与 `UniversalEgoRuntime` 融合指南

本文档说明如何下载 NVIDIA 官方 Contact-GraspNet 权重、无 TensorFlow 无损转换为 PyTorch、部署线程安全的 HTTP 推理服务（Ascend 910B NPU / CUDA / CPU），并在 **`UniversalEgoRuntime`（`STEWARD_EGO_ENGINE=universal`，兼容 DSH `ego/native`）** 中启用 **CGN + 几何 Hybrid 6-DoF 抓取与放置**。

## 1. 架构说明

```text
DSH (ego/native, deepseek-flash/low)
  └─ Ego HTTP API (/ego/*, /skill/run)
       └─ UniversalEgoRuntime (STEWARD_EGO_ENGINE=universal)
            ├─ Hybrid 候选生成：CGN HTTP 服务（可选）+ propose_geometric_grasps()
            ├─ 具身规格与夹爪 Mesh 碰撞检测（specs/、graspnet_planner.py）
            ├─ Port IK 校验（POST /ik）与 6-DoF TCP 控制（{"tcp": 4x4}）
            └─ 移动底盘 world <-> base 坐标变换（如 RoboCasa PandaOmron）
```

配置 `STEWARD_GRASPNET_URL`（或在 `config/perception-services.toml` 中配置 `[services.graspnet]` / `[services.cgn]`）后，`UniversalEgoRuntime` 会自动将 **CGN 候选与纯 3D 几何候选合并（Hybrid）**，执行夹爪碰撞过滤与 IK 校验；若 CGN 服务不可达、超时或返回空结果，则**自动降级到纯几何候选**，不阻塞任务执行。

设置 `STEWARD_GRASPNET_MODE=geometric` 时，无需启动 CGN 服务即可运行纯几何 + 夹爪 Mesh 碰撞 + IK 的 6-DoF 抓取。

## 2. 依赖环境

推理服务（`cgn_npu_sidecar.py`）：
- Python 3.10+
- `torch`（昇腾 910B 环境需 `torch_npu`，也支持 CUDA / CPU）
- `numpy`、`scipy`、`pyyaml`

仅权重转换阶段需要（无需安装 TensorFlow）：
- `cramjam`（供 `benchmarks/robot_ports/cgn_nvidia_torch.py` 解压 TF V2 SSTable 中的 Snappy 块）

## 3. 权重下载与无损转换

使用权重：官方 `NVlabs/contact_graspnet` 的 **`scene_test_2048_bs3_hor_sigma_001`（`model.ckpt-144144`）**。

### 方式一：一键下载与转换（推荐）

```bash
cd steward
python scripts/download_cgn_weights.py
```

镜像与校验选项：
- 使用 HuggingFace 镜像：
  ```bash
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_cgn_weights.py
  ```
- 使用内网 / 对象存储镜像（需托管以下 3 个 TF 原始文件）：
  ```bash
  python scripts/download_cgn_weights.py --base-url https://internal.example.com/cgn/scene_test_2048_bs3_hor_sigma_001
  ```
- 仅校验本地已有权重 SHA256：
  ```bash
  python scripts/download_cgn_weights.py --verify-only
  ```

### 方式二：从官方 Google Drive 下载后手动转换

1. 从 NVlabs 官方 Google Drive 下载 `scene_test_2048_bs3_hor_sigma_001`：
   https://drive.google.com/drive/folders/1tBHKf60K8DLM5arm-Chyf7jxkzOr5zGl
2. 将 `config.yaml`、`model.ckpt-144144.index`、`model.ckpt-144144.data-00000-of-00001` 放入：
   `steward/checkpoints/cgn_nvidia/scene_test_2048_bs3_hor_sigma_001/`
3. 运行无损转换脚本生成 `model.pt`：
   ```bash
   python benchmarks/robot_ports/cgn_nvidia_torch.py \
     --ckpt-dir checkpoints/cgn_nvidia/scene_test_2048_bs3_hor_sigma_001 \
     --ckpt-name model.ckpt-144144
   ```

### SHA256 校验表

| 文件 | SHA256 |
| --- | --- |
| `config.yaml` | `116fcb5247a862a5b33c017e9c16970a0144a26da928f9d29b539d1a3379d1b3` |
| `model.ckpt-144144.index` | `95b17d2e9bd6fab0c7c94ccd44e94f4bad6be7efba67965f7ce03df83e4e7b0b` |
| `model.ckpt-144144.data-00000-of-00001` | `ffbd3968ed8526e5b27982eb8e6533bb697e72a5efd56c2f7c2f321f7dc5c9a6` |
| `model.pt`（转换后） | `16c7cab73573a5a6b7cd6fe4feba3c3de625de2974d354abdaf43a705153a53b` |

## 4. 部署 HTTP 服务

`benchmarks/robot_ports/cgn_npu_sidecar.py` 基于 `ThreadingHTTPServer` 并内置推理互斥锁：多并发评测（如 3 项并发）时推理在 NPU 上安全串行执行，`/health` 和 `/api/health` 始终即时响应。

### Ascend 910B NPU

```bash
ASCEND_RT_VISIBLE_DEVICES=7 python -u benchmarks/robot_ports/cgn_npu_sidecar.py \
  --device auto --host 0.0.0.0 --port 21501 \
  --ckpt-dir checkpoints/cgn_nvidia/scene_test_2048_bs3_hor_sigma_001
```

### CUDA / CPU

```bash
python -u benchmarks/robot_ports/cgn_npu_sidecar.py \
  --device cuda:0 --host 0.0.0.0 --port 21501
# 或 --device cpu
```

### 挂载到统一网关（与 SAM 3 同构）

如需像 `/sam3` 一样通过网关暴露公网/集群 URL，可在 Nginx 添加反代：

```nginx
location /cgn/ {
    proxy_pass http://<HOST_IP>:21501/;
    proxy_read_timeout 60s;
    client_max_body_size 50m;
}
```

## 5. HTTP API 接口说明

### `GET /health` 与 `GET /api/health`

```bash
curl -s http://127.0.0.1:21501/api/health
```

返回（`200 OK`）：
```json
{
  "status": "ready",
  "device": "npu:0",
  "checkpoint": ".../model.pt",
  "raw_num_points": 20000
}
```

### `POST /predict`

支持 `application/json` 或 `application/octet-stream`（`.npz`，含 `scene_pts_cam`、可选 `obj_pts_cam`、可选 `seed_pts_cam`、`T_base_cam`、可选 JSON 字符串 `opts`）。

JSON 请求示例：
```json
{
  "scene_pts_cam": [[x, y, z], "..."],
  "obj_pts_cam": [[x, y, z], "..."],
  "T_base_cam": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "local_region": true,
  "score_thresh": 0.05,
  "filter_dist_m": 0.015,
  "max_grasps": 120,
  "shift_to_pinch": true
}
```

返回示例（`200 OK`）：
```json
{
  "grasps_base": ["4x4 矩阵列表"],
  "scores": [0.85],
  "widths_m": [0.04],
  "contact_pts_base": [[x, y, z]],
  "latency_ms": 120.5,
  "raw_count": 2048,
  "returned_count": 120
}
```

Python 快速自检：
```python
import numpy as np, json, urllib.request
payload = {
    "scene_pts_cam": np.random.uniform(-0.1, 0.1, (500, 3)).tolist(),
    "T_base_cam": np.eye(4).tolist(),
}
req = urllib.request.Request(
    "http://127.0.0.1:21501/predict",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(urllib.request.urlopen(req, timeout=30).read())["returned_count"])
```

## 6. Steward `UniversalEgoRuntime` 环境变量

| 环境变量 | 取值 / 默认值 | 说明 |
| --- | --- | --- |
| `STEWARD_EGO_ENGINE` | `universal` | 启用 `UniversalEgoRuntime`（配合 DSH `ego/native`）。 |
| `STEWARD_GRASPNET_URL` | 如 `http://127.0.0.1:21501` | CGN HTTP 服务地址；若未设置，会尝试读取 `config/perception-services.toml` 中的 `[services.graspnet]` 或 `[services.cgn]`（探测一次，2s 超时）。 |
| `STEWARD_GRASPNET_MODE` | `auto`（默认）/ `hybrid` / `cgn` / `geometric` / `off` | `auto`/`hybrid`：合并 CGN + 几何候选，CGN 异常时自动降级纯几何；`cgn`：仅用 CGN；`geometric`：无需 CGN 服务，仅用纯几何 + 夹爪 Mesh 碰撞 + IK；`off`：彻底关闭 6-DoF GraspNet 路径。 |

可在 `steward/config/perception-services.toml` 中追加（可选）：
```toml
[services.graspnet]
title = "Contact-GraspNet（Ascend 910B，NVIDIA 官方权重）"
kind = "grasp-prediction"
urls = ["https://linxlab-research.com/cgn", "http://115.120.57.9/cgn"]
docs = "https://linxlab-research.com/cgn"
health = "/api/health"
timeout_s = 60
[services.graspnet.endpoints]
predict = "POST /predict"
```

### 当前支持范围

- **单臂固定基座 6-DoF TCP**（如 LIBERO、Meta-World、ManiSkill、CALVIN）：直接在 `pick`/`place` 触发。
- **单臂移动基座 6-DoF TCP**（如 RoboCasa `PandaOmron`，`tcpControl="absolute"`）：先完成底盘停靠（docking），再自动做 world <-> base 坐标变换并执行 Hybrid 6-DoF 抓取/放置。
- **双臂平台**（如 RoboTwin 官方 `robotwin_port.py` `aloha-agilex`，内置 URDF 6-DoF 阻尼最小二乘 IK；以及支持 `tcp_{side}` 的双臂端口）：按所选机械臂执行肩部可达性排序与 180° 对称夹爪 Hybrid 抓取/放置。
- **线性臂 `steward-bot`**：保留原有平面路径不受影响。
