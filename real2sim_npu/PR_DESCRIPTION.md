# Real2Sim v6（75 场景 · 8 机型）

用新版 `real2sim_npu/`（v6）替换旧版（仅支持 2 种桌面臂、6 个场景），提供「视频建场 → 视觉自修与物理升级（G1 二指夹爪 / 物理滚筒传送带 / 轮式移动底座） → 按机型拆分控制（教师 + Steward Universal Lite 零真值端口） → 统一物理复验」完整流水线。

- **教师模式基准**：**65/75（86.7%，较旧版 11/75 = 14.7% 提升 +72.0 pp）**，其中盲测留出集 **10/12（83.3%）**、新增轮式底座与单/双臂扩展 **13/13（100.0%）**。
- **Steward Universal Lite（`2f3e8358`）零真值实测**：覆盖全部 **34 个兼容场景**（32 场产出动作、2 场感知超时 `R6_08`/`R6_09` 计失败，0 崩溃），严格物理通过 **4/34（11.8%）**（轮式 `robocasa` **3/3 = 100.0%**，`n=3`；ALOHA 双臂 `A05` 通过），XY 接近代理（`<= 40 mm` 历史锁存或严格通过）**7/34（20.6%）**，有效移动 **16/34（47.1%）**。
- **共享盘大文件资产**：完整 75 场景与 34 场学生数据已同步至 `/mnt/sfs_steward/real2sim_npu_v6/`（`7,002` 校验文件 + 2 份索引共 `7,004` 文件、`2.37 GiB`，双机 `sha256sum -c` 100% 通过）。

![8 种机器人与 7 大场景评测总览](docs/media/fig1_benchmark_overview.jpg)

![全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、核心效果演示

> 每条动图均为三视角对比（实拍场景左列为实拍原视频；新增扩展场景为仿真三视角；Universal Lite 零真值学生动图 `M06` / `M07` / `A05` 左列为教师参考，中/右列为学生主视角与第三视角）。

- **轮式双臂 Cobot Magic（`M01`）** · 底盘驶近灶台移煎锅（穿透 `1.75 mm`）：
![轮式双臂 M01](docs/media/demo_13_mobile_M01_cobot.gif)

- **Mobile Panda 轮式单臂 · Steward 零真值学生（`M06`）** · 纯 RGB-D + SAM3 + 触觉入盘（误差 `2.75 mm`，穿透 `1.82 mm`）：
![Mobile Panda M06 零真值学生](docs/media/demo_15_mobile_M06_ulite_student.gif)

- **ALOHA 固定双臂 · Steward 零真值学生（`A05`）** · 零真值蓝件入灰盒（位移 `172.1 mm`，穿透 `4.35 mm`）：
![ALOHA A05 零真值学生](docs/media/demo_19_dual_A05_ulite_student.gif)

- **单臂机械臂 · Franka（`A01`）& SO-101 盲测（`U11`）**：
![Franka A01](docs/media/demo_17_single_A01_franka.gif)
![SO-101 U11](docs/media/demo_08_unseen_U11_so101.gif)

- **双臂机械臂 · Piper 双臂装配（`A04`）**：
![Piper 双臂 A04](docs/media/demo_18_dual_A04_piper.gif)

- **Unitree G1 人形 · 物理滚筒传送带（`L02`，106 根实转滚筒）& 移动货架（`FM2`）**：
![G1 传送带 L02](docs/media/demo_02_conveyor_L02_rollers.gif)
![G1 移动货架 FM2](docs/media/demo_03_factory_FM2_walk.gif)

<details>
<summary>展开查看其余 11 条分构型演示（M04 / M07 / ep091 / U09 / U08 / E04 / R6_10 / ep052 / piper_pink / K02 / HM1）</summary>

- Cobot Magic 推椅（`M04`）：![M04](docs/media/demo_14_mobile_M04_chair.gif)
- Mobile Panda 零真值学生（`M07`，误差 `2.25 mm`）：![M07](docs/media/demo_16_mobile_M07_ulite_student.gif)
- Franka 桌面（`ep091`）：![ep091](docs/media/demo_05_tabletop_ep091_franka.gif)
- Franka 水槽（`ep052`）：![ep052](docs/media/demo_09_single_ep052_franka.gif)
- Piper 单臂盲测（`U09`）：![U09](docs/media/demo_10_single_U09_piper.gif)
- Piper 桌面（`piper_pink`）：![piper_pink](docs/media/demo_06_tabletop_piper_pink.gif)
- ALOHA 盲测（`U08`）：![U08](docs/media/demo_07_unseen_U08_aloha.gif)
- ALOHA 厨房（`E04`）：![E04](docs/media/demo_11_dual_E04_aloha.gif)
- Piper 双臂（`R6_10`）：![R6_10](docs/media/demo_12_dual_R6_10_piper.gif)
- G1 厨房二指夹爪（`K02`）：![K02](docs/media/demo_01_kitchen_K02_dex1.gif)
- G1 移动家务（`HM1`）：![HM1](docs/media/demo_04_home_HM1_shoe.gif)

</details>

---

## 二、实测成绩总览

### 1. 教师模式基准（75 场景 · 锁死 `isolated_verify.py` 独立复验）

| 机器人类型 | 场景数 | 旧版基线 | 本版通过 | 专属控制模块 |
|---|---:|---:|---:|---|
| Franka 7 轴单臂 | 12 | 3/12 (25.0%) | 10/12 (83.3%, +58.3 pp) | `franka_panda.py` |
| AgileX Piper 6 轴单臂 | 5 | 0/5 (0.0%) | 5/5 (100.0%, +100.0 pp) | `six_dof_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 5/5 (100.0%, +60.0 pp) | `six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 3 | 1/3 (33.3%) | 3/3 (100.0%, +66.7 pp) | `dual_arm.py` |
| ALOHA 固定双臂 | 6 | 0/6 (0.0%) | 5/6 (83.3%, +83.3 pp) | `dual_arm.py` |
| AgileX Cobot Magic 轮式双臂（新增） | 5 | 0/5 (0.0%) | 5/5 (100.0%, +100.0 pp) | `mobile_base.py` |
| Mobile Panda 轮式单臂（新增） | 3 | 0/3 (0.0%) | 3/3 (100.0%, +100.0 pp) | `mobile_base.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 29/36 (80.6%, +66.7 pp) | `g1_humanoid.py` |
| **合计（7 大类，含盲测 12 场）** | **75** | **11/75 (14.7%)** | **65/75 (86.7%, +72.0 pp)** | 默认配置直过 59/75 |

> 按 7 大场景明细与逐场记录见 `docs/benchmark_scoreboard_75.json` 及 `real2sim_npu/README.md`。

### 2. Steward Universal Lite（`2f3e8358`）全 34 兼容场景零真值实测

通过 `real2sim serve-lite`（`universal_lite_bridge.py`）直连未修改的 Steward Universal Lite（零真值、无真值早停，其余 41 场为 G1 双足与轮式双臂待上游支持）：

| 协议 / 机型 | 场数（出动作） | 有效移动 (`>=15mm`) | XY 接近代理 | 严格通过 | 简评 |
|---|---:|---:|---:|---:|---|
| `robocasa` · Mobile Panda | 3 (3) | 3/3 (100.0%) | 3/3 (100.0%) | **3/3 (100.0%)** | `M06`/`M07`/`M08` 全通（`n=3`） |
| `robotwin` · ALOHA + Piper 双臂 | 9 (7) | 3/9 (33.3%) | 1/9 (11.1%) | **1/9 (11.1%)** | `A05` 通过；Piper 双臂 TCP 轴错位；2 场感知超时 |
| `libero` · Franka / Piper / SO-101 | 22 (22) | 10/22 (45.5%) | 3/22 (13.6%) | **0/22 (0.0%)** | Franka 硬闭穿透 `7.8–10.6mm`；SO-101 5-DoF 过约束 |
| **合计** | **34 (32)** | **16/34 (47.1%)** | **7/34 (20.6%)** | **4/34 (11.8%)** | 明细见 `docs/universal_lite_student_eval.json` |

---

## 三、改动范围、验证与后续计划

- **目录整理**：重构为 `services/`（NPU 感知）、`stage1_builder/`（视频建场）、`src/real2sim/`（建场升级 / 8 机型控制 / Universal Lite 桥接 / 锁死校验 / `cli.py`）与 `tests/`，改动仅限 `real2sim_npu/`。
- **测试验证**：本地 x86 与 Ascend ARM64 全量 **31/31** 零跳过测试通过（独立离线 CI 下核心 27 项通过、4 项外部夹具/跨仓用例显式跳过），`isolated_verify.py` 逐字节未改动，多轮独立安全审查 0 阻塞。
- **下一阶段**：接入 MuJoCo `flexcomp` 支持布料/被子/线缆等软体场景，并补齐固定单/双臂在 Universal Lite 下的 TCP 轴对齐、5-DoF 姿态松弛与力控闭合。
