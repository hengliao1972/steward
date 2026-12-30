# Contact-GraspNet (CGN) Service & UniversalEgoRuntime Hybrid Integration

This guide explains how to download official NVIDIA Contact-GraspNet weights, convert them to pure PyTorch (no TensorFlow required), deploy the thread-safe HTTP sidecar (Ascend 910B NPU / CUDA / CPU), and enable **CGN + Geometry Hybrid 6-DoF grasping & placing** directly inside `UniversalEgoRuntime` (`STEWARD_EGO_ENGINE=universal`, compatible with DSH `ego/native`).

## 1. Architecture

```text
DSH (ego/native, deepseek-flash/low)
  └─ Ego HTTP API (/ego/*, /skill/run)
       └─ UniversalEgoRuntime (STEWARD_EGO_ENGINE=universal)
            ├─ Hybrid candidates: CGN (optional HTTP service) + propose_geometric_grasps()
            ├─ Embodiment spec & gripper mesh collision (specs/, graspnet_planner.py)
            ├─ Port IK check (POST /ik) & 6-DoF TCP motion ({"tcp": 4x4})
            └─ Mobile-base world <-> base transforms (for 6-DoF mobile arms e.g. PandaOmron)
```

When `STEWARD_GRASPNET_URL` is configured (or a `[services.graspnet]`/`[services.cgn]` entry exists in `config/perception-services.toml`), `UniversalEgoRuntime` merges CGN 6-DoF proposals with pure-3D geometric rim/minor-axis candidates, filters by gripper mesh collision + IK, and falls back gracefully to geometric proposals if the CGN service returns an error or empty response.

When `STEWARD_GRASPNET_MODE=geometric`, hybrid 6-DoF geometric grasping + mesh collision + IK runs locally without any CGN HTTP server.

## 2. Dependencies

Runtime (serving `cgn_npu_sidecar.py`):
- Python 3.10+
- `torch` (+ `torch_npu` on Ascend 910B, or CUDA/CPU PyTorch)
- `numpy`, `scipy`, `pyyaml`

Weight conversion only (TF V2 Bundle -> `model.pt`, no TensorFlow needed):
- `cramjam` (for Snappy SSTable decompression inside `benchmarks/robot_ports/cgn_nvidia_torch.py`)

## 3. Weight Download & Lossless Conversion

Checkpoint: official `NVlabs/contact_graspnet` **`scene_test_2048_bs3_hor_sigma_001` (`model.ckpt-144144`)**.

### Option A: One-command download & convert (recommended)

```bash
cd steward
python scripts/download_cgn_weights.py
```

Mirrors:
- Use `HF_ENDPOINT` for HuggingFace mirrors:
  ```bash
  HF_ENDPOINT=https://hf-mirror.com python scripts/download_cgn_weights.py
  ```
- Use `--base-url` for an internal/object-storage mirror hosting the 3 TF files:
  ```bash
  python scripts/download_cgn_weights.py --base-url https://internal.example.com/cgn/scene_test_2048_bs3_hor_sigma_001
  ```
- Verify existing local weights:
  ```bash
  python scripts/download_cgn_weights.py --verify-only
  ```

### Option B: Official NVlabs Google Drive mirror + manual conversion

1. Download `scene_test_2048_bs3_hor_sigma_001` from the official NVlabs Google Drive folder:
   https://drive.google.com/drive/folders/1tBHKf60K8DLM5arm-Chyf7jxkzOr5zGl
2. Place `config.yaml`, `model.ckpt-144144.index`, and `model.ckpt-144144.data-00000-of-00001` under:
   `steward/checkpoints/cgn_nvidia/scene_test_2048_bs3_hor_sigma_001/`
3. Convert losslessly to PyTorch:
   ```bash
   python benchmarks/robot_ports/cgn_nvidia_torch.py \
     --ckpt-dir checkpoints/cgn_nvidia/scene_test_2048_bs3_hor_sigma_001 \
     --ckpt-name model.ckpt-144144
   ```

### SHA256 Verification Table

| File | SHA256 |
| --- | --- |
| `config.yaml` | `116fcb5247a862a5b33c017e9c16970a0144a26da928f9d29b539d1a3379d1b3` |
| `model.ckpt-144144.index` | `95b17d2e9bd6fab0c7c94ccd44e94f4bad6be7efba67965f7ce03df83e4e7b0b` |
| `model.ckpt-144144.data-00000-of-00001` | `ffbd3968ed8526e5b27982eb8e6533bb697e72a5efd56c2f7c2f321f7dc5c9a6` |
| `model.pt` (converted) | `16c7cab73573a5a6b7cd6fe4feba3c3de625de2974d354abdaf43a705153a53b` |

## 4. Deploying the HTTP Service

`benchmarks/robot_ports/cgn_npu_sidecar.py` uses `ThreadingHTTPServer` with an internal inference lock so concurrent callers (e.g. multiple parallel evaluation workers) serialize safely on the NPU while `/health` and `/api/health` stay immediately responsive.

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
# or --device cpu
```

### Reverse proxy behind the shared gateway (matching SAM 3)

If exposing behind Nginx alongside `/sam3`, proxy `/cgn/` to the host running `cgn_npu_sidecar.py`:

```nginx
location /cgn/ {
    proxy_pass http://<HOST_IP>:21501/;
    proxy_read_timeout 60s;
    client_max_body_size 50m;
}
```

## 5. HTTP API Reference

### `GET /health` and `GET /api/health`

```bash
curl -s http://127.0.0.1:21501/api/health
```

Response (`200 OK`):
```json
{
  "status": "ready",
  "device": "npu:0",
  "checkpoint": ".../model.pt",
  "raw_num_points": 20000
}
```

### `POST /predict`

Accepts either `application/json` or `application/octet-stream` (`.npz` with keys `scene_pts_cam`, optional `obj_pts_cam`, optional `seed_pts_cam`, `T_base_cam`, optional JSON string `opts`).

JSON request schema:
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

Response (`200 OK`):
```json
{
  "grasps_base": ["4x4 matrices..."],
  "scores": [0.85],
  "widths_m": [0.04],
  "contact_pts_base": [[x, y, z]],
  "latency_ms": 120.5,
  "raw_count": 2048,
  "returned_count": 120
}
```

Python quick check:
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

## 6. Steward `UniversalEgoRuntime` Configuration

| Environment Variable | Values / Default | Effect |
| --- | --- | --- |
| `STEWARD_EGO_ENGINE` | `universal` | Activates `UniversalEgoRuntime` (works with DSH `ego/native`). |
| `STEWARD_GRASPNET_URL` | e.g. `http://127.0.0.1:21501` | Base URL of the CGN HTTP service. If unset, `UniversalEgoRuntime` also probes `[services.graspnet]` or `[services.cgn]` in `config/perception-services.toml` once (2 s timeout). |
| `STEWARD_GRASPNET_MODE` | `auto` (default) / `hybrid` / `cgn` / `geometric` / `off` | `auto`/`hybrid`: merge CGN + geometric candidates with automatic geometric fallback when CGN fails. `cgn`: CGN only. `geometric`: pure-3D geometric + gripper mesh collision + IK with no CGN server required. `off`: disable 6-DoF GraspNet path completely. |

Optional entry in `steward/config/perception-services.toml`:
```toml
[services.graspnet]
title = "Contact-GraspNet（Ascend 910B，NVIDIA official）"
kind = "grasp-prediction"
urls = ["https://linxlab-research.com/cgn", "http://115.120.57.9/cgn"]
docs = "https://linxlab-research.com/cgn"
health = "/api/health"
timeout_s = 60
[services.graspnet.endpoints]
predict = "POST /predict"
```

### Supported Robot Scope

- **Single-arm fixed-base 6-DoF TCP** (e.g. LIBERO, Meta-World, ManiSkill, CALVIN): enabled directly at pick/place.
- **Single-arm mobile-base 6-DoF TCP** (e.g. RoboCasa `PandaOmron`, `tcpControl="absolute"`): docks base first, then runs hybrid 6-DoF pick/place with world <-> base frame transforms.
- **Bimanual dual-arm** (e.g. RoboTwin `robotwin_port.py` `aloha-agilex` via URDF 6-DoF damped least-squares IK, and `tcp_{side}` ports): enabled per selected arm with shoulder-aware reachability ranking and 180° parallel-jaw symmetry.
- **Linear-arm `steward-bot`**: kept on native planar path.
