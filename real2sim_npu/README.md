# Steward Real2Sim v6（`real2sim_npu/`）

用于替换旧版 `real2sim_npu/`（仅支持 2 种桌面臂、6 个场景）。新版统一支持 **8 种机器人（含轮式可移动底座单双臂）、7 大真实场景类别、共 75 个场景**，并原生打通 **Steward Universal Lite（`2f3e8358`）零真值在线学生控制端口**（已完成全部 34/34 兼容场景零真值实测），把「视频建 3D 场景 -> 自动修画面与提亮 -> 替换真实夹爪/物理滚筒传送带 -> 按机器人拆分的专属控制（教师模式 + Universal Lite 零真值学生模式） -> 统一物理复验与三视角渲染」串成一条干净流水线。

![按 8 种机器人类型与 7 大场景分类评测对比](docs/media/fig1_benchmark_overview.jpg)

![8 种机器人与全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、分构型实拍 vs 仿真动态演示

每条对比视频均为三联画面（教师模式场景左：实拍原视频｜中：仿真主视角｜右：仿真第三视角或机器人随身视角；Universal Lite 学生模式 `M06`/`M07`/`A05` 三条动图左：教师参考视角｜中：学生主视角｜右：学生第三视角），按 **轮式可移动底座（含 Universal Lite 零真值学生）/ 单臂 / 双臂 / 双足人形** 清晰分组：

### 1. 轮式可移动底座与 Steward Universal Lite 零真值在线控制（新增）
- AgileX Cobot Magic 轮式双臂 · 灶台移黑煎锅（`M01` 轮式底座跨地面驶近灶台 + 随身头部视角，穿透 `1.75 mm`）：
![轮式双臂 Cobot Magic M01 演示](docs/media/demo_13_mobile_M01_cobot.gif)

- AgileX Cobot Magic 轮式双臂 · 餐厅推椅入桌下（`M04` 轮式底座驶近餐椅并归位桌下，穿透 `0.51 mm`）：
![轮式双臂 Cobot Magic M04 演示](docs/media/demo_14_mobile_M04_chair.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite（`2f3e8358`）零真值在线学生控制**（`M06` 冰箱旁绿盒装入托盘，仅靠 RGB-D + SAM3 + 腕部触觉完成，误差 `2.75 mm`、穿透 `1.82 mm`）：
![Mobile Panda M06 Universal Lite 零真值学生演示](docs/media/demo_15_mobile_M06_ulite_student.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite（`2f3e8358`）零真值在线学生控制**（`M07` 灶台红块从白盘移放木托盘，误差 `2.25 mm`、穿透 `2.19 mm`）：
![Mobile Panda M07 Universal Lite 零真值学生演示](docs/media/demo_16_mobile_M07_ulite_student.gif)

- ALOHA 固定双臂 · **Steward Universal Lite（`2f3e8358`）零真值在线学生控制**（`A05` 零真值跨臂夹取蓝色机械件放入灰色料盒并撤臂静置，位移 `172.1 mm`、穿透 `4.35 mm`、3s 漂移 `0.00 mm`）：
![ALOHA 双臂 A05 Universal Lite 零真值学生演示](docs/media/demo_19_dual_A05_ulite_student.gif)

### 2. 单臂机械臂（Franka / Piper / SO-101）
- Franka 7 轴 · 厨房灶台提水壶（`A01` 抓提青色水壶移至水槽台面，误差 `2.38 mm`、穿透 `0.90 mm`）：
![Franka 单臂 A01 演示](docs/media/demo_17_single_A01_franka.gif)

- Franka 7 轴 · 桌面抓取（`ep091` 积木入蓝杯 + 随身腕部视角）：
![Franka 单臂 ep091 演示](docs/media/demo_05_tabletop_ep091_franka.gif)

- AgileX Piper 6 轴 · 盲测分拣（`U09` 双绿瓶依次放入纸箱，穿透 `1.09 mm`）：
![Piper 单臂 U09 演示](docs/media/demo_10_single_U09_piper.gif)

- SO-101 5 轴 · 盲测餐具（`U11` 抓香蕉放蓝盘，误差 `0.13 mm`）：
![SO-101 机械臂 U11 演示](docs/media/demo_08_unseen_U11_so101.gif)

### 3. 双臂机械臂（ALOHA / Piper 双臂）
- AgileX Piper 6 轴双臂 · 工业装配工位（`A04` 黄色装配块入蓝色夹具，穿透 `2.03 mm`）：
![Piper 双臂 A04 演示](docs/media/demo_18_dual_A04_piper.gif)

- ALOHA 固定双臂 · 盲测餐具（`U08` 移白碗到粉垫，穿透 `1.91 mm`）：
![ALOHA 双臂 U08 演示](docs/media/demo_07_unseen_U08_aloha.gif)

- ALOHA 固定双臂 · 厨房桌面（`E04` 抓放花纹水杯，穿透 `1.03 mm`）：
![ALOHA 双臂 E04 演示](docs/media/demo_11_dual_E04_aloha.gif)

- AgileX Piper 6 轴双臂 · 桌面抓取（`R6_10` 桌面红块抓取，静置漂移 `0.00 mm`）：
![Piper 双臂 R6_10 演示](docs/media/demo_12_dual_R6_10_piper.gif)

### 4. 双足人形与产线操作（Unitree G1）
- Unitree G1 二指夹爪 · 产线物理传送带（`L02` 106 根滚筒实转运鞋装箱，穿透 `2.64 mm`）：
![Unitree G1 产线传送带 L02 演示](docs/media/demo_02_conveyor_L02_rollers.gif)

- Unitree G1 移动人形 · 移动工厂（`FM2` 走到货架前上层取银罐放中层，穿透 `2.18 mm`）：
![Unitree G1 移动工厂 FM2 演示](docs/media/demo_03_factory_FM2_walk.gif)

<details>
<summary>展开查看更多实测演示（Franka ep052 / Piper 桌面 piper_pink / G1 厨房 K02 / G1 移动家务 HM1）</summary>

- Franka 7 轴 · 厨房水槽 `ep052`（水槽取银勺放沥水架，穿透 `1.04 mm`）：
![Franka 单臂 ep052 演示](docs/media/demo_09_single_ep052_franka.gif)

- AgileX Piper 桌面分拣 `piper_pink`（紫盘取粉块 + 随身腕部视角）：
![Piper 机械臂 piper_pink 演示](docs/media/demo_06_tabletop_piper_pink.gif)

- 厨房二指夹爪 `K02`（换装官方 Dex1 二指平行夹爪，绕开主相机不遮挡，时长 `31.0s`，穿透 `2.87 mm`）：
![厨房 K02 演示](docs/media/demo_01_kitchen_K02_dex1.gif)

- 移动家务 `HM1`（G1 跨步到鞋架移鞋入下层 + 第三视角防穿墙，穿透 `1.79 mm`）：
![移动家务 HM1 演示](docs/media/demo_04_home_HM1_shoe.gif)

</details>

---

## 二、75 个场景分类与实测结果

全部通过结果均在 Ascend ARM64（`aarch64` · MuJoCo 4.1.0）上由同一份锁死的物理校验器 `isolated_verify.py` 独立复验（穿透 `<= 5 mm`、放手静置 3 秒漂移 `<= 3 mm`、末尾不粘手），完整逐条清单见 `docs/benchmark_scoreboard_75.json`。

- **总计（教师模式基准）**：**65/75（86.7%，较旧版 11/75 = 14.7% 提升 +72.0 pp）**；其中不改任务配置直接通过 **59/75（78.7%）**，另 6 个既有开发场景修正有误的目标高度/绑定点后通过。
- **分区表现**：既有开发集 **42/50（84.0%，+70.0 pp）**；未见盲测留出集 **10/12（83.3%，+50.0 pp，零修改）**；新增轮式移动底座与单/双臂扩展集 **13/13（100.0%，+100.0 pp，全零修改）**。

### 2.1 按 7 大真实应用场景分类

| 场景类别 | 场景数（含盲测） | 旧版基线 | 本版通过 | 未通过场景 |
|---|---:|---:|---:|---|
| 桌面抓取与分拣 | 25（含盲测 8） | 7/25 (28.0%) | 22/25 (88.0%, +60.0 pp) | `R6_04, E03, U07` |
| 厨房与餐具操作 | 19（含盲测 3） | 2/19 (10.5%) | 16/19 (84.2%, +73.7 pp) | `K03, K06, R6_06` |
| **轮式移动底座操作（新增）** | **8（M01–M08）** | **0/8 (0.0%)** | **8/8 (100.0%, +100.0 pp)** | 无 |
| 双足人形移动跨步（货架 + 家居） | 6（FM1–FM3, HM1–HM3） | 0/6 (0.0%) | 6/6 (100.0%, +100.0 pp) | 无 |
| 工业工厂工位 | 6（含新增 A04） | 2/6 (33.3%) | 6/6 (100.0%, +66.7 pp) | 无 |
| 产线物理传送带 | 5（含盲测 0） | 0/5 (0.0%) | 4/5 (80.0%, +80.0 pp) | `L01` |
| 居家日常整理 | 6（含盲测 1） | 0/6 (0.0%) | 3/6 (50.0%, +50.0 pp) | `H02, H03, U02` |
| **合计** | **75（含盲测 12）** | **11/75 (14.7%)** | **65/75 (86.7%, +72.0 pp)** | **共 10 例** |

### 2.2 按 8 种机器人类型分类

| 机器人类型 | 场景数 | 旧版基线 | 本版（默认配置） | 本版总通过 | 专属控制模块 |
|---|---:|---:|---:|---:|---|
| Franka 7 轴单臂 | 12 | 3/12 (25.0%) | 9/12 (75.0%) | 10/12 (83.3%, +58.3 pp) | `franka_panda.py` |
| AgileX Piper 6 轴单臂 | 5 | 0/5 (0.0%) | 5/5 (100.0%) | 5/5 (100.0%, +100.0 pp) | `six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 3 | 1/3 (33.3%) | 3/3 (100.0%) | 3/3 (100.0%, +66.7 pp) | `dual_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 4/5 (80.0%) | 5/5 (100.0%, +60.0 pp) | `six_dof_arm.py` |
| ALOHA 固定双臂 | 6 | 0/6 (0.0%) | 5/6 (83.3%) | 5/6 (83.3%, +83.3 pp) | `dual_arm.py` |
| **AgileX Cobot Magic 轮式双臂（新增）** | **5** | **0/5 (0.0%)** | **5/5 (100.0%)** | **5/5 (100.0%, +100.0 pp)** | `mobile_base.py` |
| **Mobile Panda 轮式单臂（新增）** | **3** | **0/3 (0.0%)** | **3/3 (100.0%)** | **3/3 (100.0%, +100.0 pp)** | `mobile_base.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 25/36 (69.4%) | 29/36 (80.6%, +66.7 pp) | `g1_humanoid.py` |

---

## 三、Steward Universal Lite（`2f3e8358`）全 34 个兼容场景零真值在线学生模式实测

除用于验证场景可完成性与产出示范轨迹的真值教师模式外，`src/real2sim/control/universal_lite_bridge.py` 提供零侵入、零真值泄漏的 HTTP RobotPort 桥接器（支持 `robocasa` 轮式底座+6-DoF SE(3)+纯物理 `ee_contact` 触觉、`libero` 固定单臂、`robotwin` 固定双臂三大协议，并自动导出基于真实运动学可达网格的 Steward 构型文件：轮式移动底座仅导出机载相机、固定底座导出主/侧+腕部相机，在初态与底盘/关节大幅运动后均与 MuJoCo 相机外参对齐至 `< 1e-6 m`）。

直接对接未修改的 Steward Universal Lite 升级分支（`feat/robocasa-se3-bridge-lite` @ `2f3e8358`，`STEWARD_EGO_ENGINE=universal_lite`、`STEWARD_ASSEMBLY_PROFILE=off`、`STEWARD_RUNTIME_PLUGINS=1`），在 **全部 34/34 个协议兼容的 Real2Sim 场景**（覆盖 6 种机器人；其余 41 场为 Unitree G1 双足人形 36 场与 Cobot Magic 轮式双臂 5 场，待上游 Steward 新增对应原生协议）上完全**零真值、无真值早停**实跑，并经同一份锁死 `isolated_verify.py` 独立复验（完整逐条明细见 `docs/universal_lite_student_eval.json`）：

- **总体结果（34 次实跑、0 基础设施崩溃；其中 32/34 执行物理动作并产出轨迹复验，2 场 `R6_08`/`R6_09` 在感知脚本试错阶段超时未输出动作、均计作失败）**：锁死物理校验器严格通过 **4/34（11.8%）**（`M06`, `M07`, `M08`, `A05`）；端口 XY 接近代理指标（`<= 40 mm` 历史锁存）或严格通过 **7/34（20.6%）**（另含 `A01`, `ep091`, `E03`，仅作接近度参考、非完整物理通过）；目标物体有效移动（`>= 15 mm`）**16/34（47.1%）**。

### 3.1 按 Steward 协议分组

| Steward 协议 | 兼容场景数 | 实跑 / 产出动作 | 目标有效移动（`>= 15 mm`） | XY 接近代理（含严格） | 锁死物理校验器严格通过 | 代表场景 |
|---|---:|---:|---:|---:|---:|---|
| `robocasa`（轮式单臂） | 3 | 3 / 3 | 3/3 (100.0%) | 3/3 (100.0%) | **3/3 (100.0%)** | `M06` (`2.75 mm`, 穿透 `1.82 mm`), `M07` (`2.25 mm`, 穿透 `2.19 mm`), `M08` (`33.64 mm`, 穿透 `1.12 mm`)（`n=3` 小样本） |
| `robotwin`（固定双臂） | 9 | 9 / 7 | 3/9 (33.3%) | 1/9 (11.1%) | **1/9 (11.1%)** | `A05` ALOHA 严格通过（位移 `172.1 mm`, 穿透 `4.35 mm`, `c=0`）；`R6_08`/`R6_09` 感知试错超时 |
| `libero`（固定单臂） | 22 | 22 / 22 | 10/22 (45.5%) | 3/22 (13.6%) | **0/22 (0.0%)** | `A01` (`12.50 mm`, 穿透 `8.05 mm`), `ep091` (`17.33 mm`, 穿透 `7.79 mm`), `E03` (`15.38 mm`, 穿透 `10.56 mm`) |
| **合计** | **34** | **34 / 32** | **16/34 (47.1%)** | **7/34 (20.6%)** | **4/34 (11.8%)** | 4 严格通过 + 3 XY 接近未过 5mm 穿透/容器内壁门禁 |

### 3.2 按 6 种兼容机器人类型分组

| 机器人类型 | 协议 | 场景数 | 有效移动（`>= 15 mm`） | XY 接近代理 | 严格通过 | 关键诊断 |
|---|---|---:|---:|---:|---:|---|
| Mobile Panda 轮式单臂 | `robocasa` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | **3/3 (100.0%)** | 车轮底盘+6-DoF SE(3)+纯物理 `ee_contact` 开箱即用 |
| ALOHA 固定双臂 | `robotwin` | 6 | 3/6 (50.0%) | 1/6 (16.7%) | **1/6 (16.7%)** | `A05` 严格通过；杂乱场景下感知脚本反复试错耗尽超时 |
| Franka 7 轴单臂 | `libero` | 12 | 7/12 (58.3%) | 3/12 (25.0%) | 0/12 (0.0%) | 能抓放至 `12–17 mm` 内但夹爪一步闭合无力控，峰值穿透 `7.8–10.6 mm` |
| SO-101 5 轴机械臂 | `libero` | 5 | 2/5 (40.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 5-DoF 机械臂被固定单臂协议按 6-DoF Panda 姿态过约束 |
| AgileX Piper 6 轴单臂 | `libero` | 5 | 1/5 (20.0%) | 0/5 (0.0%) | 0/5 (0.0%) | 默认套用 Panda 指南与工具轴，夹爪闭合存在夹点偏移 |
| AgileX Piper 6 轴双臂 | `robotwin` | 3 | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) | 双臂 `+Z` 实测 TCP 站点与 `robotwin` 局部 `+X` 轴约定正交错位 |

- **相机说明**：所有场景均自带机器人原生相机与场景主/侧视角相机（Cobot Magic 自带 `head_cam` + 左右腕部相机；Mobile Panda 自带 `robot0_agentview_left/right` + `robot0_eye_in_hand`；单/双臂自带 `main_cam` + `wrist_cam`，缺省腕部相机的旧场景由桥接器按零物理变动自动挂载）。

---

## 四、目录结构与快速运行

```text
real2sim_npu/
├── services/                 # NPU 感知服务（SAM3 分割 + Hunyuan3D / 深度 / 分类）
├── stage1_builder/           # 从实拍视频建 3D 场景的工具链
├── src/real2sim/
│   ├── scene/                # 视觉自修、轮式移动机器人资产（Cobot Magic / Mobile Panda）、二指夹爪替换、物理滚筒传送带、提亮
│   ├── perception/           # 自动提取目标位置与任务检查
│   ├── control/              # 按 8 种机器人拆分的专属控制（含 mobile_base.py）+ Steward Universal Lite 零真值端口桥接（universal_lite_bridge.py）
│   ├── eval/                 # 统一物理复验器（isolated_verify.py）与三视角渲染器
│   ├── rsi/                  # 轨迹诊断与防篡改校验
│   ├── pipeline/run_e2e.py   # 一键端到端主流程
│   └── cli.py                # 命令行入口 `real2sim`（含 `serve-lite`）
├── docs/                     # 演示动图、75 场景结果清单与 Universal Lite 零真值学生实测报告
└── tests/                    # 31 条自动化单元测试与集成测试（Python 3.10+）
```

```bash
# 可选安装（如需完整视频建场依赖，先安装同仓父包 steward）：
# pip install -e steward && pip install -e "real2sim_npu[stage1]"

cd real2sim_npu

# 1. 运行全部 31 条单元测试与集成测试
#    - 独立离线环境自动跑通全部 27 条核心测试（缺少外部场景夹具与 Steward 源码时显式跳过 2 项真实场景夹具测试 + 2 项跨仓联调测试）；
#    - 发布门禁零跳过模式（强制 31/31 全跑、任何跳过直接报错）：
#      REAL2SIM_BENCH_FIXTURE_ROOT=/mnt/sfs_steward/real2sim_npu_v6/benchmark_fixtures_8 \
#      REAL2SIM_REQUIRE_BENCH_FIXTURES=1 \
#      STEWARD_SRC=/path/to/steward/src \
#      REAL2SIM_REQUIRE_STEWARD_INTEROP=1 \
#      REAL2SIM_EXPECTED_STEWARD_COMMIT=2d42f422 \
#      PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v
PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v

# 2. 检查任意 Real2Sim 场景的机器人构型、可用相机与可行性
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli inspect /path/to/scene.xml

# 3. 将任意 Real2Sim 场景暴露给 Steward Universal Lite 零真值学生控制
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli serve-lite \
  --scene-xml /path/to/scene.xml \
  --vision-json /path/to/vision_spec.json \
  --group auto --port 18888 --out /tmp/ulite_out \
  --write-profile-dir /path/to/steward/embodiments/generated

# 4. 对任意输出轨迹运行锁死物理校验与三视角录屏
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli verify \
  /path/to/scene.xml /path/to/ctrl.npz /tmp/verify_out \
  --vision-json /path/to/vision_spec.json --robot-eye
```

---

## 五、共享盘大文件资产与已知限制

- **共享盘资产包**：完整 75 场景模型、网格、任务说明、65 条通过轨迹与三视角视频、8 构型测试夹具（含轮式双臂/轮式单臂）、Unitree G1 Dex1 与 Stage-1 机械臂资产，以及全 34 场 Universal Lite 零真值学生轨迹、独立复验报告与关键展示录屏，已按团队共享盘规范打包至 `/mnt/sfs_steward/real2sim_npu_v6/`（共 `7,002` 份清单校验文件 + 2 份清单索引共 `7,004` 份常规文件、`2.37 GiB`，75/75 ARM64 MuJoCo 4.1.0 编译通过、`sha256sum -c manifest.sha256` 双机 100% 校验通过）。
- **下一阶段计划**：当前剩余 10 例未通过场景主要来自上游硬体建场几何限制（未挖空滚筒 `H03`、无铰链门 `U02`、过窄槽位 `L01/K03/R6_06`）与软体对象（被子 `H02`、线缆 `E03`、软玩偶 `R6_04`）；布料折叠与软体仿真（MuJoCo `flexcomp`）将在下一阶段统一接入。
