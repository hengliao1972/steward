# Universal RSI

[English](README.md) | 中文

Universal RSI 统一管理经验演练、基准评测和策略演化。原有 `steward-rsi` 命令继续可用。`evolve` 直接使用 [agentic](../experiments/agentic/README.zh.md) 中的三角色执行代码。

## `evolve` 的三个角色与认证

运行 `python -m steward_rsi evolve` 时，控制器负责分配任务、保存证据和执行晋升规则。以下三个角色分别负责执行、修改和评审。

| 角色 | 做什么 | 模型与认证 |
| --- | --- | --- |
| **Explorer（探索者）** | 在机器人上执行任务，在线写 Python，记录观测和动作。 | 在每台执行机的本地环境中设置 `DEEPSEEK_API_KEY`，由 Ego Harness 使用。 |
| **Evolver（演化者）** | 分析公开回合，提出修改，根据评审意见修订候选版本。 | 默认使用控制器上的 Codex 登录态。用 `RSI_EVOLVER_MODEL` 指定模型，未设置时沿用 `RSI_CODEX_MODEL`。仅 Evolver 可通过 `RSI_EVOLVER_AUTH=api_key` 和 `RSI_EVOLVER_KEY_FILE` 指定独立的密钥文件。 |
| **Verifier（验证者）** | 试跑前审核候选和验证方案，试跑后评估效果，进入全量评测后复核公开结果。 | 每次评审在控制器上新开独立的 Codex 会话。使用 `RSI_CODEX_MODEL`，未设置时使用 CLI 默认模型。 |

Evolver 和 Verifier 可使用同一模型，评审会话彼此独立。`evolve` 不读取 `rsi.toml` 中的 `[advisor]` 配置。Verifier 只审查公开证据，控制器另行执行 12 项终审，按[晋升规则](../experiments/agentic/RSI.md)决定是否接受候选。

## 启动 Universal RSI

在仓库根目录使用 Python 3.11 或更高版本。离线预检会核对公开任务、策略和实验协议，不创建实验目录，也无需 SSH、机器人、模型或计算卡。

```bash
python -m pip install -e "steward/rsi[evolution]"
python -m steward_rsi evolve --profile research --rounds 3 --controls 3 --memory v0 --state-dir ./runs/first --dry-run
python -m steward_rsi evolve --profile research --controls 3 --memory v0 --worker-env
```

在两类 worker 准备任务前，将打印的开关写入各自受信任的本地配置。按 [worker 配置](../experiments/agentic/RSI.md) 和[研究模式说明](../experiments/agentic/RESEARCH.md) 设置本地路径、模型、镜像、SSH 和设备分配。在控制器上去掉第一条 `evolve` 命令的 `--dry-run` 即可启动，用相同参数恢复。新批次可通过 `--baseline /absolute/path/to/approved.json` 选择已批准的策略，并在两类 worker 上用 `RSI_BASELINE` 指向同一文件的本地副本。

| 命令 | 用途 |
| --- | --- |
| `evolve` | Explorer、Evolver 和 Verifier 共用固定基线，运行 1 至 99 轮。可选 `research`（默认，支持代码编辑的瘦身 Lite）、`lite`（双向 Lite）和 `bridge`。 |
| `round` 和 `rehearse` | 按现有配置运行基准或装配迭代，查看逐局得分，演练 World-ICL 经验。 |
| `replay TAG CELL [--packet CELL]` | 将公开回合中记录的 Explorer 程序和传感器数据交给研究 worker 的隔离环境，检验代码对历史输入的响应。回放不推进仿真。 |
| `report ./runs/first` | 在本地读取公开汇总。未完成完整公开评测的轮次不显示成功率。 |

默认 `--backend broker` 使用控制器原有研究工具。`--backend native` 需要研究模式、显式配置的 Evolver 模型和固定的研发镜像。默认 `--memory off`。`--memory v0` 将基准运行器使用的内置 World-ICL 经验检索接入每次配对的 Explorer 提示。控制器固定检索代码和经验库摘要，worker 记录所选经验卡并在结束时复核提示。经验演练的更新不会改变进行中的批次。

`--controls 3` 默认对每个公开任务独立测三次基线，按预定顺序选取首个与多数一致的有效回合作为证据。`--controls 1` 保留原来的单次对照。48 项公开任务与终审的 12 项任务分开统计。仅对结果发生变化的任务复测候选。`first_net` 表示首测成功数之差，`stable_net` 表示确认改动生效后，复现的新增成功数减去复现的退步数。经验证的正确性修复也可以晋升，成功率可能没有提高。两条路径均受[晋升规则](../experiments/agentic/RSI.md)约束。

## 用 `round` 运行装配任务

本节仅适用于 `python -m steward_rsi round` 的装配示例。运行三角色 `evolve` 时可跳过本节。装配任务按零件、孔位和螺丝分阶段计分，支持从中间状态验证改动，再运行整局回归。

### 选择装配任务

1. **复现拼飞机。** 默认任务。在 GPU 上从头开局，四颗螺丝全进大约是 100 局里 6 到 7 局，所以按批来跑：8 卡机器跑 8、32、64 局，就能拿到成功的局来看。
2. **继续迭代。** 每一轮找出最弱的环节并改进它，做法见[一轮迭代怎么做](#one-improvement-iteration)。下一个要攻的环节是起落架的孔位对准。
3. **试小车，或其他任务。** 小车就在同一场景的第二张桌子上：把 `[task].name` 改成 `"car"`，用同一套流程跑。
4. **做成通用的。** 把多个任务一起放进这个流程，只保留对所有任务都有帮助的改动。能适配多个任务的技能，就是通用的技能。同时留出一部分没见过的任务不参与迭代，只用来检验。

### 装配示例的模型配置

这个示例中，`controller` 驱动机器人，`advisor` 在整批任务结束后给出改进建议。`round --no-review` 可跳过这一步。默认控制者使用 [第 2 步](#step-2-controller-key-and-model) 的 DeepSeek 配置。指导者按 [第 3 步](#step-3-advisor-key) 从 `rsi.toml` 或 `api_key_env` 指定的环境变量读取凭据。若两者共用 DeepSeek 密钥，在运行 `round` 的终端中也要设置 `DEEPSEEK_API_KEY`，因为指导者不会读取 `steward/.env`。

### 前提

- 一台多卡的 Linux 机器（示例配置按 8 卡写，卡号在 `[machine].devices` 里改）：支持 EGL 渲染的 NVIDIA GPU，或在仿真环境中装好可选包 [`steward-npu`](../npu/README.zh.md) 的昇腾 NPU。
- Steward 自身依赖（见[自行运行 toy 装配评测](../docs/assembly-profile.md)（[中文版](../docs/assembly-profile.zh.md)））：Python 3.11+、`uv`、Node.js 和 pnpm、能渲染的 MuJoCo 环境。
- 自己部署、可访问的分割/感知服务（SAM 3），在 `steward/config/perception-services.toml` 和 `steward/config/segmentation.toml` 中配置；仓库不提供托管推理。多卡时可用 `[machine].segmentation_configs` 给每张卡指定各自的服务。
- 控制者用的 DeepSeek 密钥，以及所选指导者的密钥。
- 时间：每局默认墙钟上限 75 分钟（`[machine].wall_minutes`），资产构建和启动另计。

下面所有命令都从仓库根目录开始执行，所有路径都相对于仓库根目录。需要切换目录的代码块会写明，并在结尾回到根目录。

### 第 1 步：安装 Steward

```sh
cd steward
uv sync
./scripts/setup-dsh-profiles.sh     # builds the Harness plugins and creates the robot and world profiles
uv run steward services             # checks that your perception services are reachable
cd ..                               # back to the repository root
```

`setup-dsh-profiles.sh` 会创建机器人 Harness 目录 `steward/var/dsh/robot-1`，其中 profile 名为 `ego`（若设置了 `STEWARD_DSH_VAR`，则在 `$STEWARD_DSH_VAR/robot-1`）。

<a id="step-2-controller-key-and-model"></a>

### 第 2 步：控制者密钥和模型

1. 密钥。新建 `steward/.env`（已被 Git 忽略），写入：

   ```sh
   DEEPSEEK_API_KEY=sk-...
   ```

   `steward up` 给机器人派任务、启动 Harness 时读取这个文件。Harness 的 DeepSeek provider 使用 Anthropic Messages 协议，默认把请求发到 `https://api.deepseek.com/anthropic`。要改用另一个同样支持 Messages 协议的端点，在同一文件加 `DEEPSEEK_BASE_URL=...`。

2. 模型。随仓库提供的 Harness profile 默认使用 provider `deepseek-official`、模型 `deepseek-flash`。要换模型，在 `steward/var/dsh/robot-1/profiles/ego/cordis.patch.yml`（没有就新建）中加入：

   ```yaml
   - id: agent-default-model
     config:
       provider: deepseek-official
       model: deepseek-flash
       # reasoningEffort: high   # optional; omitted means the provider default
   ```

   机器人反思插件每一步的推理强度在 `steward/dsh/packages/dsh-bundle-doro/cordis.patch.yml`（`steward-ego-reflection` → `effort`，出厂全部为 `low`）。

`python -m steward_rsi check` 会报告 `steward/.env` 里是否有控制者密钥、`ego` profile 是否存在、是否覆盖了模型；不会打印密钥。

<a id="step-3-advisor-key"></a>

### 第 3 步：指导者密钥

```sh
cp steward/rsi/rsi.example.toml steward/rsi/rsi.toml    # rsi.toml is git-ignored
```

在 `rsi.toml` 里把 `[advisor].provider` 设为 `"claude"`、`"openai"` 或 `"deepseek"`，再填对应小节。每家二选一：把密钥直接写进 `api_key`；或保持 `api_key = ""`，导出 `api_key_env` 指定的环境变量（默认分别是 `ANTHROPIC_API_KEY`、`OPENAI_API_KEY`、`DEEPSEEK_API_KEY`）。文件里填了就优先用文件里的。密钥不会写进日志、提示词或报错信息。

| Provider | 请求 | 发送的字段 |
| --- | --- | --- |
| `claude` | `POST {base_url}/v1/messages`（Anthropic Messages API） | `model`、`max_tokens`、`system`、含 base64 `image` 块的 `messages`、`output_config.effort`、可选 `thinking: {type: "adaptive"}` |
| `openai` | `POST {base_url}/chat/completions` | `model`、含 `image_url` data URL 的 `messages`、`max_completion_tokens`、`reasoning_effort` |
| `deepseek` | `POST {base_url}/chat/completions`（OpenAI 兼容） | `model`、含 `image_url` data URL 的 `messages`、`max_tokens`、`reasoning_effort` |

`rsi.example.toml` 里的模型名是占位：`claude-opus-5-5`、`REPLACE_WITH_OPENAI_MODEL`、`deepseek-flash`，请换成你的账号可用的模型。`base_url` 可指向任何支持表中请求格式的网关。推理 token 也计入 `max_tokens`。模型拒答、回复为空或回复被 token 上限截断时，`review` 报错并写明原因，不生成 `advice.md`；被截断时调大 `max_tokens` 或调低 `effort`。

`rsi.toml` 里的相对路径（`output_dir`、`start_state_dir` 等）相对于文件所在目录 `steward/rsi/` 解析。同时设置 `[machine]`（后端、卡号、每卡并行局数、每局墙钟上限、仿真环境的 Python）和 `[task]`（`name = "airplane"` 或 `"car"`、种子；种子个数就是这一批的局数）。

### 第 4 步：安装本包

任意 Python 3.11+ 环境（用仿真环境即可）：

```sh
python -m pip install --no-deps -e steward/rsi
# or, without installing:  export PYTHONPATH=$PWD/steward/rsi/src
```

### 五分钟上手：check，然后跑一轮

`STEWARD_RSI_CONFIG` 为之后的每条命令指定配置文件（单条命令也可以用 `--config`）：

```sh
export STEWARD_RSI_CONFIG=$PWD/steward/rsi/rsi.toml
python -m steward_rsi check --offline   # configuration, Steward, controller key and profile, advisor key
python -m steward_rsi check             # also sends one short request to the advisor
python -m steward_rsi round --dry-run   # prints every command and environment variable; starts nothing
python -m steward_rsi round --name baseline
```

`round` 依次执行 `run`、`score`、`review`，结果在 `steward/rsi/runs/baseline/`。每一轮用一个新的 `--name`；轮次目录里已有局数据时，`run` 和 `round` 会拒绝执行。

```
steward/rsi/runs/baseline/
  plan.json, pids.jsonl                 what was started (every process group the runner owns)
  ep000-seed0/
    episode.json                        seed, device, ports, end reason, robot error/end messages, wall time
    world_initial.json, world_state.json, truth_samples.jsonl   World State snapshots
    frames/*.jpg                        rendered views for the advisor
    receipts/                           skill receipts and assembly-session events (STEWARD_RECEIPT_LOG_DIR)
    logs/build.log, up.log, runner.log
    root/, dsh/robot-1/                 this episode's own data root and Harness home
  score/funnel.md, score/score.json     funnel and per-episode results
  score/review_prompt.md, score/advice.md   exactly what the advisor saw, and its answer
```

`run` 对每一局：在独立数据根目录构建 toy 装配资产；复制一份机器人 Harness 目录，避免会话和已保存能力在局间串扰；用 `--no-dispatch-task`、独立端口和指定的卡（`CUDA_VISIBLE_DEVICES`/`MUJOCO_EGL_DEVICE_ID`，或 `NPU_DEVICE`）启动 `python -m steward.cli up`（GPU）或 `python -m steward_npu up`（NPU）；通过控制台对话把任务文件发给机器人；每 30 秒采一次 World State；机器人这一轮结束（控制台已接受任务，之后报告机器人不忙）、世界进程退出或到达墙钟上限时结束本局；这一轮里控制台上机器人的错误和系统消息写进 `episode.json` 的 `endMessages`；然后保存终态，并停掉本局自己启动的进程组。不会向不是它启动的进程发信号。Ctrl-C 或 SIGTERM 会结束所有正在运行的局，包括还在构建资产的局。`--dry-run` 的输出和 `plan.json` 里，`[machine].env` 中名字含 `KEY`、`TOKEN`、`SECRET` 或 `PASSWORD` 的变量值显示为 `<redacted>`；各局进程拿到的是真实值。

<a id="one-improvement-iteration"></a>

### 一轮迭代怎么做

1. **基线。** 从头跑一轮（不设 `start_state_dir`），看 `score/funnel.md` 和 `score/advice.md`。
2. **只选一处改动。** 建议固定回答四个问题：最差环节及计数、最可能的原因、只改一处应该改什么以及改在哪里（任务文本、操作说明、技能参数或 `STEWARD_*` 设置）、怎么用中间状态开局验证。只做这一处改动。
3. **导出最差环节之前的状态。** `score.json` 里每局都有每个孔第一次装上螺丝的时间（`holeFirstSeatedWallS`）。选一局、选失败环节之前不久的时间点导出：

   ```sh
   python -m steward_rsi save-start steward/rsi/runs/baseline/ep003-seed3 --at 1500 --out steward/rsi/states/before-gear
   ```

   它按 `[task].seeds`（或 `--seeds 0,1,2`）为每个种子写一个 `<seed>.json`，格式就是 `STEWARD_START_STATE_DIR` 读取的格式。`--with-robot` 会同时保存机器人底盘位姿和关节值。那一刻机器人手里拿着的东西不会被重新抓住，命令会给出提醒。
4. **从这个状态验证。** 设 `[task].start_state_dir = "states/before-gear"`（相对于 `steward/rsi/`），跑一小轮（例如 4–8 局、调短 `wall_minutes`），只和改动前同一起点的结果比较最差环节的计数。
5. **回归。** 清空 `start_state_dir`，跑一轮整局。只有完成数没有下降、也没有新增对另一套玩具的干扰时才保留改动。中间状态开局的结果和从头开局的结果分开报告，不要混算。

### 打分规则

打分全部从场景定义推出，同一套代码给小车和飞机打分：

- 用 `ast` 读取 `steward/src/steward/authoring/service.py` 里的目标 `toy_assembly_goal()`（源码不在时用包内副本）。目标约束连成若干组，每组是一套玩具，约束的锚点就是该套的主体（`w:car-body`、`w:plane-fuselage`）。
- 螺丝孔来自 World State 里的 `screw-hole` 可供性。每个主体孔对应的零件资产，取目标偏移量离该孔（主体坐标系）最近的那条约束（小车：`wheel_0`…`wheel_3` → `car-wheel`；四个轮子可以互换）。
- 同一文件里的场景定义 `toy_assembly_spec()`（同样用 `ast` 读取，也有包内副本）写明每个实体放在（`on`）哪个支撑物上。该套的桌子是主体所放的那张桌子；授权螺丝是放在这张桌子上的螺丝。因此从装到一半导出的中间状态开局，得到的套件和从头开局相同。

每个主体孔：**placed**（正确零件的某个孔在目标位置容差 4 cm 内，且它的轴线与主体孔轴线同向、夹角 ≤ 20°，这也是仿真器把两个孔连上前要求的方向）、**aligned**（另外横向偏差 ≤ `threshold_mm`）、**seated**（另外有螺丝把这两个孔连上）。一局 **complete** 要求：每个孔都 seated（因而也满足 placed 和 aligned）且由授权螺丝装上、横向偏差 ≤ `threshold_mm`（默认 20 mm）、装配体经支撑关系落在自己的桌子上、机器人没有拿着它、没有用另一套的螺丝装它，并且在终态快照和所有 World State 采样中都没有看到另一套玩具的零件或螺丝被移动（> 2 cm 或 10°）或被机器人拿着。始终同时报告 `strict_mm`（6 mm）的严格结果。没有快照的局算基础设施故障，不进分母。

### 手工跑整局

也可以不用 `run`，按[自行运行 toy 装配评测](../docs/assembly-profile.md)（[中文版](../docs/assembly-profile.zh.md)）逐局手工运行，并收集 `score` 需要的文件。第一个终端，从仓库根目录：

```sh
EP=$PWD/steward/rsi/runs/manual/ep000-seed0
mkdir -p "$EP/receipts"
export STEWARD_ASSEMBLY_PROFILE=toy STEWARD_FASTEN_MODE=seat STEWARD_NOSLIP=5
export STEWARD_RECEIPT_LOG_DIR=$EP/receipts
(cd steward && uv run steward --root ./var/ep0 build-toy-assembly \
  && uv run steward --root ./var/ep0 up --scenario toy-assembly --phase phase1-sam --seed 0 --no-dispatch-task)
```

控制台起来后，在第二个终端从仓库根目录执行（世界端口默认 7400）：

```sh
EP=$PWD/steward/rsi/runs/manual/ep000-seed0
curl -s localhost:7400/wca/scene > "$EP/world_initial.json"
python3 -c 'import json,sys; print(json.dumps({"agent":"robot","message":open(sys.argv[1]).read()}))' \
  steward/rsi/src/steward_rsi/tasks/airplane.md | curl -s -H 'Content-Type: application/json' -d @- localhost:7400/console/chat
# when the robot's turn has ended or your time limit is reached:
curl -s localhost:7400/wca/scene > "$EP/world_state.json"
```

然后仍在仓库根目录、按上文设好 `STEWARD_RSI_CONFIG`，执行 `python -m steward_rsi score steward/rsi/runs/manual` 和 `python -m steward_rsi review steward/rsi/runs/manual/score`。可选：`truth_samples.jsonl`（每行一个 `{"elapsed_s": ..., "state": <scene>}`）可以算里程碑和全程干扰检查；`frames/final-kit.jpg` 给指导者一张图（`/wca/render?camera=overview&format=jpeg`）。

### 任务说明

任务文本随包提供，在 `steward/rsi/src/steward_rsi/tasks/`。`airplane.md` 是仓库里的[操作说明](../docs/toy-assembly-operator-notes.md)加上一段飞机任务描述。`car.md` 按同样规则改写为小车（轮毂孔对车身侧面孔、用小车桌上的四颗螺丝、不做螺丝刀动作、`finalPose: "as_is"`）。文件原样作为操作员消息发出，控制台会自动加上机器人的标准简介。

### 说明

- 每局结束时 runner 先向本局 `steward up` 的进程组发 SIGTERM，60 秒后仍未退出则发 SIGKILL。Steward 会把机器人 Harness 放在单独的进程组里启动，正常情况下收到 SIGTERM 时会一并停掉；如果 `steward up` 被强杀，Harness 进程可能残留。中断过的轮次请检查 `pids.jsonl` 和 `logs/`。
- 目标里小车轮子的偏移量是在平面上围着车身摆的；打分器只用它把孔对应到零件资产，不把它当成功判据。
- 每局各自构建资产，启动慢一些，但各局相互独立。
- 打分器读取 World State 快照，这是机器人看不到的真值；它是评测器，不是机器人的输入。
- 对另一套玩具的干扰按终态快照和每 `[run].sample_every_s` 秒一次的采样判断；在两次采样之间拿起又放回的零件不会出现在这些快照里。
- 每局的 `dsh/robot-1/` 是机器人 Harness 目录的副本，包括其中的凭据文件。指向 Harness 目录之外的相对软链接，在副本中保存为绝对链接。

## 基准评测、配对验收和 SFT 导出

在不改动 `steward/dsh/` 且 100% 保持原有 `toy-assembly` 搭飞机/小车行为兼容的前提下，`steward_rsi` 现已支持：

- **模型无关 OpenAI 兼容控制器（`[controller]`、`proxy`）**：设置 `[controller].provider = "openai_compat"` 及 `base_url` / `model`（可接本地昇腾 NPU/GPU 上 `sglang`/`vllm` 部署的 4B / 180B 模型或任意 OpenAI 兼容 API）。Harness 的 `llm-pi-ai` provider（`api: openai-completions`）本身就能直连 OpenAI Chat Completions，不需要协议转换。`steward_rsi` 为每局在 `base_url` 前启动一个记录代理（`openai_bridge.py`），并让 Harness 指向它：`toy-assembly` 轮次把 home 级 `cordis.patch.yml` 写进该局的 Harness 副本（需要 `[run].isolate_harness = true`）；benchmark 任务通过 `STEWARD_RSI_MODEL_PATCH` 指向的文件拿到同样的配置，另有 `STEWARD_RSI_BRIDGE_URL`。上游密钥只留在代理里，Harness 拿到的是占位值。`record_traces = true` 时代理写 `trace.jsonl`，每次调用一行增量记录（只存比上次多出的消息，保留思考链与工具调用）。也可独立运行：`python -m steward_rsi proxy --upstream http://127.0.0.1:8396/v1 --model local-4b --print-patch`。
- **通用多 Benchmark 跑批与打分（`[task].backend = "benchmark"`）**：通过 `[[benchmark.jobs]]` 在多卡 GPU/NPU 上并发调度任意 benchmark（自动注入 `NPU_DEVICE` / `STEWARD_BENCH_RENDERER=auto|native|cpu|t2|t3|t4` / 隔离端口与目录），统一汇总 `eval.json` 生成 `score.json` 与 `funnel.md`，无缝衔接现有 `review` 出改进建议。
- **配对验收（`gate`）** 使用程序检查受保护的代码和同种子 A/B 结果，不调用 `evolve` 的 Verifier。
  ```sh
  python -m steward_rsi gate --diff-base origin/main --diff-head HEAD \
    --baseline steward/rsi/runs/base --candidate steward/rsi/runs/cand
  ```
  自动拦截对受保护目录的修改、删除和改名（`steward/dsh/`、`steward/benchmarks/`、世界/场景/authoring 代码；`[gate].protected_paths` 只能追加、不能去掉这些）、读取真值（`w:`、`world_state.json`）及按题名/种子分支。随后把基线的每个有效局与候选中 `(benchmark, task, seed, renderer)` 相同的局配对，候选缺局或无效局按失败计；再检查留出集隔离、净增量与单组最大回退。评分以端口自己的 `success` 为准（没有 `success` 时才看 `success_ever`），缺 `official_comparable` 字段的记录只有原生渲染器才算可比。
- **Teacher 成功轨迹导出 SFT（`export-sft`）**：
  ```sh
  python -m steward_rsi export-sft steward/rsi/runs/r1 --out steward/rsi/runs/sft_r1.jsonl
  ```
  仅从官方通过且不在留出集中的回合提取多轮对话（保留 `reasoning_content` 思考文本与 `tool_calls`，按内容哈希去重），导出标准 OpenAI SFT JSONL。
- **World-ICL 记忆**。RSI 默认使用 V0 经验卡。在 `[world_icl]` 中设置 `enabled = false` 可同时关闭经验检索、提示注入和 Ego 局内记录。默认的 `inject_only` 模式不会自动演练。若需在评审后自动演练，可设置 `mode = "full"`。省略 `mode` 时，旧配置 `learn = true` 仍会选择该模式。预演、`round --no-review` 和 `round --no-rehearse` 均会跳过自动演练。
- **8 卡昇腾 NPU 模板与卡健康体检**：见 [`SERVING_NPU.md`](SERVING_NPU.md) 与 `profiles/npu_8card_{4b,180b_quant,api}.toml`；在 NPU 主机上运行 `check` 会自动检查 `npu-smi info`，拦截处于 `Alarm` 异常状态的卡号。

## Universal 在 v2.1 上的评测

[Universal（#130）](https://github.com/hengliao1972/steward/pull/130) 按 SimplerEnv 停止时的环境判定（`SuccessWithSimplerSnapshot`）统计，验证集和测试集合计成功 **634/1,728（36.69%）**。[逐局 CSV](universal-v21.csv) 收录全部计划项，每项只计一次。任务取自 [v2.1 清单](../src/steward/benchmark-splits.v2.1.json)。这次全量评测使用原生渲染、SAM3、World-ICL 经验检索和 DeepSeek Flash，控制推理强度为 `medium`，视觉推理强度为 `low`。单局时限为 1,800 秒，LIBERO 测试集为 720 秒。

| 评测基准 | 划分 | 取样方式 | [#104](https://github.com/hengliao1972/steward/pull/104) | Universal |
|---|---|---|---:|---:|
| MetaWorld | 验证 | 9 项任务 × 变体 10–14 | 16/45（35.56%） | 29/45（64.44%） |
| MetaWorld | 测试 | 5 项任务 × 变体 0–9 | 10/50（20.00%） | 10/50（20.00%） |
| RoboTwin | 验证 | 8 项任务 × key 10–14 | 22/40（55.00%） | 29/40（72.50%） |
| RoboTwin | 测试 | 10 项任务 × key 0–4 | 11/50（22.00%） | 28/50（56.00%） |
| LIBERO | 验证 | 26 项任务 × `init` 0–2，640×480 | 21/78（26.92%） | 55/78（70.51%） |
| LIBERO | 测试 | PRO 150 项 + Plus 200 项，`init=0`，128×128 | 106/350（30.29%） | 130/350（37.14%） |
| RoboCasa | 验证 | 53 项 `pretrain` 任务 × 种子 100–104 | — | 31/265（11.70%） |
| RoboCasa | 测试 | 50 项 `target` 任务 × 种子 200–204 | 13/250（5.20%） | 22/250（8.80%） |
| Steward 内置 | 验证 | 6 个场景 × 种子 100–104 | — | 1/30（3.33%） |
| Steward 内置 | 测试 | 6 个场景 × 种子 200–204 | — | 3/30（10.00%） |
| SimplerEnv | 测试 | 每组 `key` 和 `idx` 运行一次，取停止时的最后一次观测 | — | **296/540（54.81%）** |
| SimplerEnv | 测试 | 同一批样例的第 80 步结果 | — | 26/540（4.81%） |

**统计范围。** 有历史成绩的七行按局合计，#104 为 199/863（23.06%），Universal 为 303/863（35.11%）。横线表示未公布成绩。原五个集合全部计入后，Universal 为 338/1,188（28.45%）。RoboCasa 的 `pretrain` 表示任务来源，所有集合均只取验证集和测试集。RoboTwin 的 key 指向 clean-50 演示种子表中的位置，指令采用未见过的表述，成绩不能与 RoboTwin 官方分数比较。与 #104 对照时还需考虑初态和模型输出的差异。

**SimplerEnv。** 两行来自同一批 540 局，控制频率为 3 Hz。采用停止时的判定，全体基准的验证集为 145/458（31.66%），测试集为 489/1,270（38.50%）。CSV 的 `Success` 在 SimplerEnv 上只计入实测第 80 步达标的局数。228 局跑到第 80 步，其中 26/228（11.40%）达标。另有 312 局提前结束，第 80 步结果未知。按这一口径，测试集为 219/1,270（17.24%），全量为 364/1,728（21.06%）。

[36 局 CI 检查](../ci/README.zh.md)中的六个 SimplerEnv 样例在第 1 至 80 步内首次获得官方成功判定即停止。历史两列均未逐步记录中间结果，无法据此还原 CI 口径的成绩。

**计数规则。** `Index` 和 `Rep` 从 0 开始，`Attempt` 从 1 开始。仅 5 个计划项因 8 次基础设施故障重试。568 条 `State=agent_done` 记录中，270 局 SimplerEnv 在停止时已达标。其余 298 局主动结束、295 局达到步数或仿真上限和 501 局超时均计为失败，其中 1 局 Steward 在超时停止时已满足目标。1,712/1,728 局（99.07%）的日志同时记录了成功调用 SAM 的在线 Python 程序、插件安装和三种实际回调。

## Steward 性能基线 V0

自进化后保留了 [15 张经验卡](src/steward_rsi/data/world_icl_v2_unified.json)，记录可复用的操作步骤、检查方法和失败后的调整建议。例如，把物品放入抽屉时，先检查开口，再确认是否抓稳，松手后复查物品的位置。Universal Ego 在 `shadow` 模式下记录尝试并提醒重复失败，不拦截动作。每局仍由评测环境判分。

### 数据集 v2.1 上的表现

[v2.1 清单](../src/steward/benchmark-splits.v2.1.json)仅重新定义了 LIBERO 测试集，固定为 LIBERO-PRO 的 150 项和 LIBERO-Plus 的 200 项，每项使用初态 `init=0`。其余任务和划分沿用 v2。

V0 选取下表中的五个集合，共 930 项任务，计划运行 1,789 局。其中训练 407 项、601 局，验证 102 项、458 局，测试 421 项、730 局。每项运行的局数按表执行。后续性能对比可复用此表，保持任务和每任务局数一致。待补行没有已报告的成绩，不计作零分。

| 评测基准 | 数据划分 v2.1 | 任务数 | 每任务局数 | 计划局数 | 成功局数 / 总局数（成功率） |
|---|---|---:|---:|---:|---:|
| MetaWorld | 训练 | 36 | 2 | 72 | 待补 |
| MetaWorld | 验证 | 9 | 5 | 45 | 16/45（35.6%） |
| MetaWorld | 测试 | 5 | 10 | 50 | 10/50（20.0%） |
| RoboTwin | 训练 | 32 | 2 | 64 | 待补 |
| RoboTwin | 验证 | 8 | 5 | 40 | 22/40（55.0%） |
| RoboTwin | 测试 | 10 | 5 | 50 | 11/50（22.0%） |
| LIBERO 系列 | 训练 | 104 | 2 | 208 | 待补 |
| LIBERO 系列 | 验证 | 26 | 3 | 78 | 21/78（26.92%） |
| LIBERO 系列 | 测试 | 350 | 1 | 350 | 106/350（30.29%） |
| RoboCasa | 训练 | 213 | 1 | 213 | 待补 |
| RoboCasa | 验证 | 53 | 5 | 265 | 待补 |
| RoboCasa | 测试 | 50 | 5 | 250 | 13/250（5.20%） |
| Steward 内置 | 训练 | 22 | 2 | 44 | 待补 |
| Steward 内置 | 验证 | 6 | 5 | 30 | 待补 |
| Steward 内置 | 测试 | 6 | 5 | 30 | 待补 |
| **合计** | — | **930** | — | **1,789** | — |

### 复现 #96 的 18 项验证结果

版本 `f574966895ca24dd1ff0c43309281e5f427a4639` 在 [#96 的 18 个验证任务](https://github.com/hengliao1972/steward/pull/96)上每个任务运行一局，成功 **11/18（61.1%）**。RoboTwin 和 LIBERO 各 4/6，RoboCasa 为 3/6。详见[逐局结果](baseline-v0.csv)。这 18 局单独报告，未计入上表。

在 Linux 仓库根目录执行以下命令。准备 Python 3.11 及以上版本、Steward、已构建且有 Ego 配置的 DSH、可用的 SAM 服务和已安装的 v2 评测环境。将 `STEWARD_BENCH_ROOT` 指向评测根目录，在环境中设置 `DEEPSEEK_API_KEY`。若模板不在 `steward/var/dsh/robot-1`，用 `DSH_HOME` 指定其位置。每次运行使用新输出目录。正式运行会消耗模型和仿真资源。

```sh
export PYTHONPATH="$PWD/steward/src:$PWD/steward/rsi/src${PYTHONPATH:+:$PYTHONPATH}"
python -m steward_rsi.baseline --bench-root "$STEWARD_BENCH_ROOT" --renderer native --out runs/v0 --dry-run
python -m steward_rsi.baseline --bench-root "$STEWARD_BENCH_ROOT" --renderer native --out runs/v0
```

评测命令先校验任务划分和经验库的哈希值，再根据每局环境给出的指令检索经验。18 局全部取得有效判分后，命令写出 `summary.json`。评测使用原生渲染、Universal Ego 和 DeepSeek Flash。控制模型推理强度为 medium，视觉模型为 low，控制模型上下文为 1,048,576 个 Token，单次输出上限为 32,768 个 Token。每次启动等待上限为 240 秒，智能体每局有 1,800 秒。基础设施错误会中止评测。如需关闭记忆做对照，在评测命令前加 `STEWARD_WORLD_ICL=0` 并更换输出目录。

核验 T4、T5 和 T6 时查看 `eval.json` 的 `renderer_pipeline` 和 `renderer_verified`。MuJoCo 按相机、分辨率、着色、覆盖和采样汇总工作进程回执，存入 `renderer_runtime.camera_profiles`。各组次数之和必须等于实际渲染次数，缓存命中单独计数。RoboTwin 要求使用 Ascend C 并关闭阴影。固定基线在 `auto` 选中 NPU 后同样拒绝 CPU 回退和证据缺失的结果。普通自动模式可继续运行并标记 `renderer_verified=false`。

对比渲染管线时，在评测命令末尾加 `--renderer native`、`--renderer t2`、`--renderer t3`、`--renderer t4`、`--renderer t5` 或 `--renderer t6`，每次使用新的输出目录。这些选项使用当前检出的适配器，解释器和资源仍取自评测目录。分配昇腾卡后，`auto` 对八套支持的 MuJoCo 基准优先使用 T5，RoboTwin 保留 T4，回退 CPU 时告警。显式使用 T5 进行验证时请选择 `--benchmark libero` 或 `--benchmark robocasa`。`--renderer cpu` 强制软件渲染。自进化可在 `[task]` 或单个作业中设置 `renderer = "t3"`。详见[版本沿革与实测](../npu/validation/T4-GL8.md)。加 `--benchmark robotwin`、`--benchmark libero` 或 `--benchmark robocasa` 可单独跑一组 6 局。训练入口支持 `--renderer`，不接受 `--benchmark`。预演会打印适配器模式，不启动渲染进程。实际运行 T2 至 T6 时，用 `NPU_DEVICE` 指定一张物理卡，并按 [NPU 指南](../npu/README.zh.md) 配置工作进程、CANN 和算子目录。

T2 使用无光照的贴图渲染。RoboTwin 对比统一关闭阴影，Native 用原生光栅化，T3 用融合前的 PyTorch 着色与进程通信实现，T4 用融合的 Ascend C PBR。若使用浅克隆，可在完整克隆中用 `git cat-file blob 7fda47e98f670c5a66c9ac16325af780fb6c9462 > t3.py` 导出源文件，然后将 `STEWARD_T3_SOURCE` 指向该文件，适配器会校验文件摘要。对比入口之外的 `tex_lit` 仍允许自动选择着色实现。LIBERO 和 RoboCasa 的 T3 使用 NPU 上的 MuJoCo PyTorch 子进程（`LB_SIDE_PY`），实验性的 T4 对 T2 可见性结果执行融合着色。上述在线对比不加载 USD。

在 Linux 上，`--renderer t4` 会在首个 MuJoCo 任务前启动工作进程。串行运行的 LIBERO 和 RoboCasa 任务在卡号、解释器、库路径和 NPU 配置一致时复用该进程。每个任务独占通信通道和输出缓冲区。控制器退出时关闭工作进程。分开执行的评测命令只共享磁盘缓存。RoboTwin 仍使用自己的渲染器。

MuJoCo T4 默认采用逐顶点 Blinn–Phong 光照和 Gouraud 插值。导出器按 MuJoCo 的规则处理网格法线，细分箱体表面和平面，再由 T2 光栅化。固定世界光和相机头灯分别贡献环境光、漫反射和镜面高光。聚光灯保留方向、截止角、指数和距离衰减。着色器先将顶点颜色限制到 [0, 1]，再插值并乘贴图。设置 `STEWARD_MUJOCO_SHADING=ggx` 可复现此前的单次渲染实验。

可见的透明层和首个反射平面或箱体各增加一次颜色渲染。工作进程记录 `shading`、`feature_flags` 和 `color_passes`。深度和几何 ID 始终来自前景，基准端口仅返回 RGB 和深度。Gouraud 路径近似处理一层透明和一个平面反射，立方体贴图按三角形中心选面，暂不支持多重采样。阴影渲染及其开销见 [NPU 指南](../npu/README.zh.md)。

MuJoCo 2.x 环境请通过 `LB_SIDE_PY` 将 XML 传给 MuJoCo 3.x 解释器。直接导出场景包需要 MuJoCo 3.x。用 `STEWARD_NPU_TEX_PYTHON` 指定昇腾工作进程的解释器。请同步重新构建 `SapienBatchPbrShade`（标志位 32 对应扩展灯光参数，64 对应贴图调制，128 对应 Gouraud）。工作进程无法确认按指定模式执行融合算子时，T4 会报错。

只测渲染时，四种模式各运行一次 `steward/npu/benchmarks/robotwin_bench.py`，保持任务、种子和相机一致，设置 `--warmup 5 --steps 30 --action-steps 0 --save-snapshot reports/MODE --out reports/MODE/result.json`，另指定 `--robotwin-root`、`--renderer` 和单个 `--tasks` 值。将 `MODE` 换成对应的小写模式名。执行 `python steward/npu/benchmarks/compare_renderers.py reports` 校验配对的物理状态，汇总首尾帧各视角的 RGB 和深度误差。观测耗时包括渲染更新和相机读回。任务成功率需另跑验证集。

单臂将物体放到支撑面后，即使仿真时间没有推进，Universal Ego 也会根据动作结束后这次相机观测确认物体的位置。`verified=true` 表示放置已确认。若 `requires_reobserve=true`，请重新观察场景再判断是否放好。`position_source` 标明 `placed_pos` 是观测值还是估计值。

### 在训练集上继续自进化

[示例配置](v0-train.toml)选取两个 LIBERO 客厅训练任务，每个任务运行两个初始状态。训练和验证都按评测任务表中的房间选择相机安装位置。按机器调整设备和后端，依次运行、评分和演练。演练会复测失败局与已通过的对照局，通过验收后将新经验写入 `steward/rsi/runs/v0-train/wicl/`。内置卡片和模型权重保持不变。这组命令从 V0 继续演练。生成这 15 张卡的完整历史训练记录尚未提供。

```sh
cfg=steward/rsi/v0-train.toml
run=steward/rsi/runs/v0-train/train
python -m steward_rsi --config "$cfg" run --name train
python -m steward_rsi --config "$cfg" score "$run"
python -m steward_rsi --config "$cfg" rehearse "$run"
```

## 运行单次基准评测

安装 RSI 后，在仓库根目录运行 `python -m steward_rsi bench-driver`。下例预览机器人端口和 Ego 的启动命令，无需启动仿真器或调用模型。

```sh
python -m steward_rsi bench-driver --bench robotwin --task place_empty_cup --seed 0 --port 20971 --out steward/rsi/runs/cup-0 --dry-run
```

实际执行时，在 Linux 上准备 Python 3.11 或更高版本、基准环境依赖、Steward、已构建的 DSH 和配置好的机器人 Harness 模板，去掉 `--dry-run`。可用 `--port-python` 和 `--steward-python` 分别指定两个环境。每次运行使用新的输出目录。执行器启动机器人端口，在下一个端口连接 Ego，并在独立的 Harness 副本中运行 DSH。RoboTwin 将 `--seed` 映射为通过筛选的回合编号 `--key`。内置场景如 `--bench steward_bot --task screw-board` 通过 `steward.cli up --batch-report` 运行，占用三个连续端口。

执行器写入 `eval.json` 和 `logs/`。外部基准还会生成记录结束原因和退出码的 `driver.json`，内置场景保留 `steward_report.json`。退出码 0 表示回合可评分，包括有判定结果的任务失败和超时。基础设施故障返回 1，取消返回 130。外部端口模式下，两次启动等待各默认最多 240 秒，启动后智能体默认有 1,800 秒。批量运行器的 `wall_minutes` 包含启动和清理时间。批量配置示例见 [API 配置](profiles/npu_8card_api.toml)。

评分器从 `successRate` 中排除取消、基础设施故障和缺少判定结果的回合，用 `infraFailures` 记录无效回合数。`successRateAll` 的分母包含全部回合。配对验收时，基线有效而候选无效的回合仍按候选失败计算。

## 测试

```sh
PYTHONPATH=steward/rsi/src python -m unittest discover -s steward/rsi/tests -v
```

测试覆盖配置、运行计划（`--dry-run`）、Harness 目录复制、对模拟控制台对话的单局控制、在一局真实成功的飞机记录上的打分（从头开局和以它自己的终态作开局两种）、提示词组装，以及三家接口的请求和回复处理；不需要加速卡、网络或安装 Steward（有两个测试比对包内的目标副本、场景定义副本和仓库源码，源码不在时跳过）。
