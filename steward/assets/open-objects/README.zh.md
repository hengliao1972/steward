# 开源厨房物体

[English](README.md) | 中文

来自 LIBERO、RoboCasa、DISCOVERSE 和 EmbodiedGen 的高精度物体，布局可供 `import-mjcf` 导入：带贴图的视觉网格、源碰撞分解，以及（DISCOVERSE / EmbodiedGen）可选的已对齐 `gaussians.ply`。[import.sh](import.sh) 通过 `steward import-mjcf` 导入 LIBERO / RoboCasa 的十个物体、全部可导入的 DISCOVERSE 自由体物体，以及全部 EmbodiedGen MJCF+GS 物体；在 `steward/` 下先运行 `build-kitchen`，再运行 `sh assets/open-objects/import.sh var/steward`。设置 `IMPORT_DISCOVERSE=0` / `IMPORT_EMBODIEDGEN=0` 可跳过对应块。导入会复制文件，之后资产库不再依赖本目录。

## Steward 工作流（导入 → 场景 → Ego 任务）

本目录纳入版本库的代码：

| 路径 | 作用 |
|---|---|
| [import.sh](import.sh) | 批量 `import-mjcf` 导入自由体道具 |
| [tools/import_fixed_mjcf.py](tools/import_fixed_mjcf.py) | 以 `root=fixed` 发布家具 |
| [tools/setup_libero_furniture.py](tools/setup_libero_furniture.py) | 缩放并导入 LIBERO 冰箱/柜子/灶台 |
| [tools/compose_scenario.py](tools/compose_scenario.py) | 按 JSON 规格调用 `compose-scene` |
| [tools/run_ego_task_video.py](tools/run_ego_task_video.py) | Phase-0 Ego 抓取放置并录 overview MP4 |
| [tools/gs_compose.py](tools/gs_compose.py) | 解析 `gaussians.ply` 并按场景位姿拼合 |
| [tools/dump_camera_pose.py](tools/dump_camera_pose.py) | 导出机器人 / 自由相机位姿供离线 GS |
| [tools/dump_mesh_layer.py](tools/dump_mesh_layer.py) | 隐藏 GS 道具后导出 mesh RGB-D |
| [tools/npu_hybrid_render.py](tools/npu_hybrid_render.py) | NPU 3DGS 道具 + 深度标定 hybrid |
| [tools/npu_scene_render.py](tools/npu_scene_render.py) | 仅 GS 的 NPU 场景视图（调试） |
| [tools/run_hybrid.sh](tools/run_hybrid.sh) | 一键：位姿 → mesh → hybrid 静帧 |
| [tools/npu_hybrid_video.py](tools/npu_hybrid_video.py) | 批量合成 `hybrid_dump/` 帧 → MP4 |
| [tools/run_hybrid_task_video.sh](tools/run_hybrid_task_video.sh) | Ego 任务 + hybrid 操作视频 |
| [scenarios/](scenarios/) | 示例任务场景 / scenario JSON |
| [workflow.sh](workflow.sh) | 一键：build-kitchen → 导入 → 家具 → compose |

在 `steward/` 下：

```sh
sh assets/open-objects/workflow.sh var/steward-oo
PYTHONPATH=src MUJOCO_GL=egl .venv/bin/python \
  assets/open-objects/tools/run_ego_task_video.py \
  --root var/steward-oo --scenario oo-libero-ego --speed 8
```

`oo-libero-ego` 在 steward 柜台/餐桌后方放置 LIBERO 家具（fixed），桌面放 open-objects 道具，并挂 `steward-bot` 跑 Ego。运行产物与导入库副本在 `var/`（已被 gitignore）。

布置家具用的网格在 [libero/furniture/](libero/furniture/)。完整 arena XML 在 `libero/scenes/`，仅本机保留并已 gitignore。

### Hybrid 3DGS 外观（任务道具）

DISCOVERSE / EmbodiedGen 物体带已对齐的 `gaussians.ply`。对已 compose 的任务场景，hybrid 用 MuJoCo mesh 画房间/家具/机器人，再用 NPU 光栅化的 3DGS 合成可解析到 PLY 的道具（`discoverse/objects`、`embodiedgen/objects`；`ds-plate` 等连字符资产名对应 `ds_plate/`）。相机深度使用完整场景的 mesh 深度，包含这些绑定道具。

需要本机物体树（已 gitignore，用前恢复）、Ascend NPU + veld `gauss_splat`，以及已导入对应 MJCF 的 steward root：

```sh
# 更密的 GS 道具布局（可选；oo-libero-ego 同样可用）
PYTHONPATH=src .venv/bin/python assets/open-objects/tools/compose_scenario.py \
  --root var/steward-oo assets/open-objects/scenarios/oo-gs-kitchen.json

# mesh 用 steward Python；NPU 步用 VELD_PY
sh assets/open-objects/tools/run_hybrid.sh var/steward-oo oo-gs-kitchen
# 产物：var/steward-oo/runs/hybrid-oo-gs-kitchen/{hybrid.png,hybrid_compare.png,gs_layer.png}
```

可设置 `VELD_ROOT`、`VELD_PY`；若 MuJoCo EGL 需在容器内跑，设 `DOCKER=<容器名>`。`--skip-mismatched` 会跳过目录中标记为 mesh↔GS 未对齐的条目。

**Hybrid 操作视频**（与 `*_operation.mp4` 相同的稀疏 overview 节奏，道具为 3DGS）：

```sh
# Ego 抓取放置并逐帧导出 mesh+位姿，再 NPU 合成
sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
# → var/steward-oo/runs/oo-libero-ego-latest/oo-libero-ego_operation.mp4       （mesh）
# → var/steward-oo/runs/oo-libero-ego-latest/oo-libero-ego_hybrid_operation.mp4 （hybrid）

# 仅对已有 dump 跑 NPU：
HYBRID_DUMP=var/steward-oo/runs/oo-libero-ego-latest/hybrid_dump \
  sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
```

`run_ego_task_video.py --hybrid-dump` 在 mesh 帧旁写出 `hybrid_dump/frame_*/{pose,entity_poses,mesh_*.npy}`；`npu_hybrid_video.py` 离线合成，Ascend/veld 不进入 Ego 进程。

## LIBERO 与 RoboCasa（精选十个）

| 资产名 | 源目录 | 类别 | 碰撞 |
|---|---|---|---|
| `libero-white-bowl` | `libero/stable_scanned_objects/white_bowl` | bowl | 36 个盒子 |
| `libero-akita-black-bowl` | `libero/stable_scanned_objects/akita_black_bowl` | bowl | 40 个盒子 |
| `libero-plate` | `libero/stable_scanned_objects/plate` | plate | 10 个盒子 |
| `libero-porcelain-mug` | `libero/turbosquid_objects/porcelain_mug` | mug | 22 个盒子 |
| `libero-wooden-tray` | `libero/turbosquid_objects/wooden_tray` | tray | 15 个盒子 |
| `robocasa-kettle` | `robocasa/lightwheel/kettle/Kettle003` | kettle | 18 个网格 |
| `robocasa-pot` | `robocasa/lightwheel/pot/Pot064` | pot | 40 个网格 |
| `robocasa-tray` | `robocasa/lightwheel/tray/Tray002` | tray | 28 个网格 |
| `robocasa-tupperware` | `robocasa/lightwheel/tupperware/Tupperware027` | box | 26 个网格 |
| `robocasa-basket` | `robocasa/lightwheel/basket/Basket026` | basket | 29 个网格 |

质量和可供性在 [import.sh](import.sh) 中设定，是估计值，不是源数据。

`robocasa/archives/` 保存完整的 RoboCasa 物体压缩包（`lightwheel.zip`、`sketchfab.zip`、`objaverse.zip`，约 2.3 GB，1200 多个物体）。它们被 git 忽略；`python scripts/download_open_assets.py --skip-libero` 经 `HF_ENDPOINT`（默认 `https://hf-mirror.com`）重新下载，加 `--extract-robocasa` 会解压到 `robocasa/<压缩包名>/`。其他物体用 `import-mjcf` 导入各自的 `model.xml`。部分物体使用导入器拒绝的特性，例如欧拉角朝向或关节。

## DISCOVERSE（全量规范化库）

[`discoverse/`](discoverse/) 保存规范化后的 DISCOVERSE 物体集（见 [`discoverse/SOURCES.txt`](discoverse/SOURCES.txt) 与 [`discoverse/catalog.json`](discoverse/catalog.json)）：

| 类型 | 数量 | 布局 |
|---|---:|---|
| 自由体 mesh MJCF（± GS） | 33 | `discoverse/objects/ds_*/object.xml` + `assets/` + 可选 `gaussians.ply` |
| 由 mesh 合成 | 2 | `ds_banana`、`ds_table_cloth` |
| 关节家具 | 2 | `ds_cabinet`（抽屉 hinge GS）、`ds_toy_cabinet` |
| 仅孤立 GS | 36 | `ds_gs_*`；仅外观，`stewardImport: false` |

`import.sh` 导入标记为可导入的自由体物体（跳过会倾倒的 banana、关节柜，以及全部 `ds_gs_*`）。每个物体已是带 free joint 的自包含 MuJoCo 模型；不要把原始 DISCOVERSE 的 `<mujocoinclude>` 片段直接交给 `import-mjcf`。`objects/` 已被 gitignore，导入前需在本机恢复。

## EmbodiedGen（MJCF + 3DGS）

[`embodiedgen/`](embodiedgen/) 保存同时具备 `mjcf/*.xml` 与 `mesh/*_gs.ply` 的 EmbodiedGen 资产（见 [`embodiedgen/SOURCES.txt`](embodiedgen/SOURCES.txt) 与 [`embodiedgen/catalog.json`](embodiedgen/catalog.json)）。每条为 `embodiedgen/objects/<id>/{object.xml,assets/,gaussians.ply,metadata.json}`，GS 从 glTF Y-up 经 Rx(+90°) 转到 MuJoCo Z-up，并与视觉 mesh 做包围盒对齐。稳定别名：`eg_pot`、`eg_pawn`；其余为 `eg_<uuid>`。

大体量 `embodiedgen/objects/` 约 11 GB，已被 gitignore（与 `robocasa/archives/` 相同）。`catalog.json` 与 `SOURCES.txt` 仍纳入版本库。恢复方式：运行 `build_library.py --embodiedgen-only`，再把 `objects/eg_*` 放到 `embodiedgen/objects/`。

## 许可

LIBERO 与 RoboCasa 文件均为 CC BY 4.0。再分发或派生资产时须保留以下署名：

- LIBERO 资产：[lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets)，来自 LIBERO（Liu et al., 2023），包括 Google Scanned Objects 和 TurboSquid 模型。
- RoboCasa 资产：[RoboCasa](https://robocasa.ai)（Nasiriany et al., 2024），从镜像 [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets) 下载。

DISCOVERSE 文件为 MIT。再分发或派生资产时须保留以下署名：

- DISCOVERSE：[discoverse-dev/DISCOVERSE](https://github.com/discoverse-dev/DISCOVERSE)（TATP-233），MIT；3DGS 快照 [tatp/DISCOVERSE-models](https://huggingface.co/tatp/DISCOVERSE-models)。
- EmbodiedGen：[HorizonRobotics/EmbodiedGenData](https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData)，Apache-2.0。
