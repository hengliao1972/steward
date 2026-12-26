# 主流具身模型参考基准

> 交互筛选 / 切换「论文原版 vs 测试集对齐」见同目录单文件网页：[`baselines.html`](baselines.html)

| 模型 / 系统 | 类型 | 训练方式 | 开源 | RoboCasa365 (50) | RoboTwin 2.0 (50 Hard) | LIBERO-PRO | LIBERO-Plus | SimplerEnv | VLABench | CALVIN | ALOHA-sim |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Steward** | Agentic | 零样本通用 | ✓ 自研 | | | | | | | | |
| **TinyAstral-4B** | Agentic | 框架通用 · 0专家演示 | ✓ 非商 | – | 62.8% | 78.3% | – | 66.6% | 41.2% | – | – |
| **SenseNova-RoboRSI-27B** | Agentic | 开源框架RSI | ✓ 开源 | – | – | 70.3% | – | – | – | – | – |
| **PyRUA-Lean-4B** | Agentic+VLA | 框架+微调VLA | ✓ 开源 | – | 52.4% | 17.7% | – | – | – | – | – |
| **π0** | VLA | 各库单独 SFT | ✓ 开源 | 15.0% | 16.3% | 44.0% | 53.6% | 70.1% | 29.4% | – | – |
| **π0.5** | VLA | 各库单独 SFT | ✓ 开源 | 16.9% | 46.0% | 53.0% | – | – | – | – | – |
| **OpenVLA-OFT** | VLA | 分 suite 单独 SFT | ✓ 开源 | – | – | 52.0% | 69.6% | – | – | – | – |
| **GR00T N1.6** | VLA | 各库单独 SFT | ✓ 开源 | 21.9% | – | – | – | – | – | – | – |
| **RLDX-1** | VLA | 单库单独 SFT | ✓ 非商 | 36.0% | – | – | – | – | – | – | – |
| **SpatialVLA** | VLA | OXE / 单库 SFT | ✓ 开源 | – | – | – | – | 75.1% | – | – | – |
| **Awomo-0.5I** | WAM | 各库单独 SFT | ✓ 非商 | 64.4% | – | – | – | – | – | – | – |
| **UniWAM** | WAM | 单库单独 SFT | ✓ Apache | – | 67.6% | – | – | – | – | – | – |
| **UniVLA** | WAM | 各库单独 SFT | ✓ 开源 | – | – | – | 42.9% | – | – | 95.5% | – |
| **Cosmos-Policy** | WAM | 各库单独 SFT | ✓ 开源 | 67.1% *(24题)* | – | – | – | – | – | – | – |
| **ACT** | IL | 单任务从头训 | ✓ 开源 | – | 1.7% | – | – | – | – | – | 59.0% |

<details>
<summary>展开查看：闭源及更多版本/模型（RoboDawn / WorldSketch / Awomo-0.6 / GR00T N1.5 &amp; N1.7 / RDT / DP 等）</summary>

| 模型 / 系统 | 类型 | 开源 | RoboCasa365 | RoboTwin 2.0 (50 Hard) | LIBERO-PRO | SimplerEnv | VLABench |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoboDawn (GPT-6 Astra)** | Agentic | ✕ 闭源LLM | – | 53.2% *(1-shot 73.6%)* | – | – | – |
| **WorldSketch** | Agentic | ✕ 闭源LLM | 91.0% *(30题)* | – | 97.3% *(3组子集)* | – | – |
| **PyRUA-Lean (GPT-6 Astra)** | Agentic+VLA | ✕ 闭源LLM | – | 69.2% | 53.0% *(Flash)* | – | – |
| **HarnessVLA (GPT-5.5)** | Agentic+VLA | ✕ 闭源LLM | – | 62.4% | – | – | – |
| **Awomo-0.6** | WAM | 待核权重 | – | 84.8% | – | – | – |
| **GR00T N1.5 / N1.7** | VLA | ✓ 开源 | 20.0% *(N1.5)* | 20.7% *(N1.7)* | – | – | – |
| **Guava-4B / CaP-X / SoFar** | Agentic | △ 框开/4B | 33.0% *(CaP-X)* | – | 41.0% *(Guava-4B)* | 74.9% *(SoFar)* | – |
| **SHAPER / Embodied-R1** | Agentic | ✓ 开源 | – | – | – | 56.2% *(WidowX)* | 34.5% |
| **RDT / DP / DP3 / WorldVLA** | VLA/IL/WAM | ✓ 开源 | 6.1% *(DP)* | 13.7% *(RDT)* | – | – | 15.4% *(RDT)* |

</details>

<details>
<summary>展开查看：Steward 测试集对齐要点 &amp; 论文出处链接</summary>

- **RoboCasa365（50 题）**：与官方 50-Task Target 100% 同题（未见 16 题：π0 0.7%、π0.5 1.2%、GR00T N1.5 4.4%、GR00T N1.6 1.7%、Awomo-0.5I 45.2%；RLDX-1 技术报告旧版 horizon 为 32.1%）。
- **RoboTwin 2.0（10 种测试任务对齐 Hard）**：ACT 0.4%、π0 17.0%、π0.5 32.7%、UniWAM 60.7%、Awomo-0.6 87.0%、TinyAstral-4B 59.0%（同任务）。
- **LIBERO-PRO（15 组 150 题对齐）**：π0 48.3%、OpenVLA-OFT 50.7%、π0.5 55.5%（UniVLA 仅单报 4 组 Pos 5% / Task 0%）。
- **SimplerEnv（540 题对齐）**：SpatialVLA 82.4%、π0 84.6%、TinyAstral-4B 85.6%（终态）。
- **参考链接**：
  - RoboTwin 2.0：https://robotwin-platform.github.io/data/robotwin_leaderboard.json | https://arxiv.org/abs/2506.18088
  - RoboCasa365：https://arxiv.org/abs/2603.04356 | https://robocasa.ai
  - Awomo-0.5 / UniWAM / RLDX-1 / Cosmos-Policy：https://arxiv.org/abs/2609.25961 | https://huggingface.co/chenpyyy/UniWAM-robotwin-clean | https://arxiv.org/abs/2605.03269 | https://arxiv.org/abs/2601.16163
  - LIBERO-PRO / LIBERO-Plus：https://arxiv.org/abs/2510.03827 | https://arxiv.org/abs/2510.13626
  - RoboDawn / WorldSketch / CaP-X：https://arxiv.org/abs/2609.22966 | https://arxiv.org/abs/2611.00513 | https://arxiv.org/abs/2603.22435
  - SpatialVLA / UniVLA / WorldVLA / VLABench / ACT：https://arxiv.org/abs/2501.15830 | https://arxiv.org/abs/2505.06111 | https://arxiv.org/abs/2506.21539 | https://arxiv.org/abs/2412.18194 | https://arxiv.org/abs/2304.13705

</details>
