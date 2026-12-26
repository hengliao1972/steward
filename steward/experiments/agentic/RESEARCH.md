# 在独立工作区研究和修改 Steward

这条路径由 `RSI_RESEARCH=1` 开启。使用 [roles96.py](roles96.py) 原来的三角色控制器、[campaign96.py](campaign96.py) 的选题、复测和留出终审，底层为瘦身 Universal Lite。默认关闭，旧 Bridge 和原生规则模式仍可运行。

## 一轮是如何进行的

1. **Explorer** 每局用新的 DeepSeek 会话跑任务。保留 RGB-D、在线 Python、SAM、三插件、显式路点和原子动作，按部署情况使用 `ego_locate`。独立端口给出任务分数。
2. **Evolver 调查**。先读真实实现和公开训练记录，查找任务信息在哪一层丢失、默认值是否多余、下层是否已有上层用不到的能力。可以搜索、跳转、取帧、画图、写脚本、运行 Python 和复查异常。模型通过 [research_session.py](research_session.py) 请求动作，控制器执行并把结果送回下一轮。每个推理调用都是独立会话，文件、笔记、图片和测量由控制器承接。
3. **先做减法审查**。初稿和退回改稿都要分别考虑删除、简化、收窄触发条件、保留和必要的新增。写出被移除的保护、可替代的证据、反例、恢复办法和可证伪预测。审查完成前只能写临时文件。没有证据时可以保留父版。
4. **Evolver 开发**。可跨多个机器人端文件解决一个问题。用同一脚本、同一批公开帧对照父版和修改版。提交源码前必须至少有一次对当前版本通过的离线执行。程序正常退出仅表示诊断跑通，Verifier 还要判断用例是否实际覆盖修改、断言是否有效。修改后原诊断不再作为新版本的证据。
5. **开发试跑**。历史记录不足以判断改动是否有效时，Evolver 可提出最小可逆修改，说明能观察到的触发条件、预期行为、推翻假设的结果，以及行为应保持不变的负对照。先在当前版本上成功运行离线诊断，再用 `explore` 选择公开训练任务。Verifier 独立审核安全性、差异和诊断后，Explorer 才能执行。无需预先证明收益。每稿最多可授权两次，用第二次检验负对照。编号 `xNNAS` 使用轮次 NN、改稿序号 A 和槽位 S。正式配对试验和晋升都不计入这些试跑。
6. **独立审核**。Verifier 收到相对轮次父版和冻结基线的两份完整差异、诊断程序及输出，检查抽象程度、可迁移性、实际效果和可能丢失的保护。可以退回修改，也可以自选反例。沿用 [transfer-v3](promotion96.py)，unknown 本身不否决晋升。增益和退步都要复测。共享基线要求公开配对复现净增益为正，净收益跨至少两种技能或平台，且至少一个复现增益在原始样例之外。独立留出终审要求复现净收益非负。每批最多开启一次终审。

## 退修时保留当前轮次

Verifier 的 `revise` 会把具体意见交回 Evolver，继续用原始样本、父版、冻结对照和当前草稿。每次修订都会重新审查可删内容、重做诊断并复核。若 Verifier 判定违规，丢弃违规代码，仍可从本轮父版重新研究。审核通过才进入正常的试验和晋升流程。

首稿、首次改稿、再次改稿分别保存在 `rNN-draft`、`rNN-rewrite`、`rNN-rewrite-02`。退修后如果 Evolver 选择保留父版或回滚，控制器会单独请求它决定方向并记录证据和理由。在线启用试跑时，`next_round` 结束这条研究问题，`revise_once` 让 Evolver 指定一项新实验并同意在下一稿仍无改动时转入下一轮。若提交实质变化，条件自动清除，Verifier 重新独立审核。断点会保存这项决定。离线模式仍可选择 `revise` 继续调查，选择结束时只记录决定。

默认不限制同轮改稿次数。可以用 `RSI_RESEARCH_REVISIONS` 设置同一轮最多进行几次改稿。额度用完时在本轮停止，保留断点，不把退修算成新轮次。提高或取消该上限后重启控制器即可继续。

## 权限和执行证据

- [research_workspace.py](research_workspace.py) 投影公开机器人源码、工具接口和配置。可以修改允许的感知、状态、规划和执行模块，或新增同级 Python 模块。身份、停止、回执、关键控制方法和控制器受保护。保留原生三函数、guidance、helpers、guards 这条较小的修改路径。一次候选只选一个方向，源码补丁与策略层变更分开测。
- DSH、计分器、调度器及容器宿主代码不可改。需要改变 Explorer 工具入参时，用 [research_tool_schema.py](research_tool_schema.py) 允许的声明式 `config/ego_research_tools.json` 增加最多四个可选字段，并在候选的机器人端处理。允许有界字符串、数字和布尔值。既有参数不能覆盖。DSH 进程不加载模型编写的 JavaScript。
- `fetch` 从已完局、通过版本和样本核验的公开记录提取单元索引、动作记录、程序与结果、经过筛选的相机数据、已有的分割结果和诊断图。每次可选最多六个单元，序号从 1 开始。失败信息只返回筛选后的异常尾行。缺失数据仍标注缺失。
- `run` 在隔离 CPU 容器里运行模型写的 `scratch/*.py`，可导入当前投影里的机器人模块。可用 `old=parent` 或 `old=frozen` 切换源码。用 `print` 返回数值，写 `/tmp/diagnostic.png` 返回图像。每次重新建立只读源码与指定证据的投影，临时文件不跨容器共享。普通诊断不访问模型、机器人、网络、宿主凭据或评测标签。
- `replay(tag, frames=[N])` 把第 N 次执行的原始源码和该次使用的全部公开帧交给独立的 Python worker。程序可再生成诊断图。可用 `frames=[A,B]` 让 A 的程序读取 B 的输入，或用 `path="scratch/probe.py"` 提交自写反例。这两种操作都不计为原程序复现。重放不执行机器人动作，不重新提交状态写入。
- 正式候选与冻结对照都通过 [research_runtime.py](research_runtime.py) 以相同容器方式启动。机器人服务经私有套接字和固定路径代理访问公开的传感器、运动、SAM 和可选定位服务。在线 Python 和插件复用宿主代理的独立 CPU worker，容器不挂载 Docker 控制接口或机密环境。任务结果仍由外部端口读取。
- [research_trace.py](research_trace.py) 记录修改语句的执行。源码候选的变化样本需要两次命中同一修改函数。对于纯删除，冻结对照必须执行过被删的具体语句，而且两次候选都进入了保留下来的对应函数。仅导入模块、仅加载配置、整段函数被删且没有可比执行证据的情形不会因此获得晋升。命中也不能单独说明动作改善由代码造成。

### 如何核对一次 Explorer 调用

1. 调用 `fetch(tag, frames=[N])`。从 `evidence/TAG/index.json` 的 `cells[N-1].tool_seq` 找到 `tool_clocks.json` 中同一 `seq` 的记录。每行对应一次调用，按照发起顺序排列。时钟来自实际回包的顶层 `trialClock`，仅保留剩余秒数、物理步数、步数上限与可选的 `clockTicks`。Python 自己打印的时钟和返回值内的同名键不算。
2. 仅 `clock_status=recorded` 有读数。`absent` 表示返回了 JSON 但未附时钟，`non_json`、`truncated`、`invalid`、`unpaired` 和 `no_reply` 均不能推断预算。不要用 `stamp`、动作次数或最终步数填充。DSH 摘要截断时，归档器从同一 v4 会话中查找已经追加的工具回复，核验会话 ID、调用 ID、文本前缀，再提取字段。新试验在结束时保存精简版 `tool_clocks.json` 及其摘要，迁移时与 `result.json`、`cells.jsonl` 一起保留。老记录可以从原始日志重新导出。仅有旧版精简包时无法恢复缺失字段。
3. 打开 `frames/N/program.py`。当前帧是 `f0.npz`，最多四个历史帧保留原顺序和文件名。原始文件逐个核验摘要，缺包时停止重放且不挪动其他帧。读取前检查 `npz.files`。可用 `json.loads(str(f['robot_json']))` 取得该帧的公开关节、夹爪、里程计和末端位姿。`packets` 中的 `present`、`filtered`、`invalid`、`missing` 分别表示保留、筛选、无效和缺失。原程序引用 `native_objects_json` 时只保留 Estimator 的公开物体估计，不提供仿真真值、原始提示词或隐含标签。
4. 调用 `replay` 后读 `stdout`。先检查 `cell_ok`、`program_sha256`、`input_coverage` 和 `worker_image_match`。再看 `comparison.status`、数值最大绝对误差及可用时的 `view_pixels_match`。原始程序报错时可比对 `original_exception`。原任务还可能在执行 Python 后拒绝写入，故 `original_cell_ok` 与本次 `cell_ok` 可以不同。结果一致只说明该次计算可重现，不能证明执行成功或给候选晋升加分。

## 启动和恢复

先按 [RSI.md](RSI.md) 准备新的控制器状态目录和两个独立 worker 目录。可以在一台 Linux 服务器使用两个逻辑角色。三端使用同一份源码，包含工具包 TypeScript 源码和 `experiments/agentic`。按 [TOOLS.md](TOOLS.md) 编译并注入本版 DSH。在两类 worker 的受信任 `agentic.local.sh` 和控制器中设置以下环境，旧技能开关保持关闭。

```bash
export STEWARD_EGO_ENGINE=universal_lite
export RSI_LITE_BIDIRECTIONAL=1
export RSI_NATIVE_CORE=1
export RSI_RESEARCH=1
```

控制器为每份草稿和每次改稿分别分配调查与开发额度。调查默认允许调用 Evolver 48 次，开发默认 112 次，每次最多提交 24 个有序动作。满足证据要求即可提前结束。探测默认 1 次，上限 2 次，0 表示禁用。Verifier 使用独立会话及 `RSI_CODEX_MODEL` 或本地默认模型。

### 批量研究与恢复

- 调查时可一次请求多处源码搜索、读取、取证和运行诊断。开发时可合并多处精确编辑、父版及当前版对照和 `diff`。需要先看新结果才能作出决策时，等下一次调用。阶段之间保留独立的减法审查。
- `run(path="scratch/check.py",text=脚本,old="parent")` 可以同时保存并运行脚本。随后用同一路径、空的 `text` 和 `old` 在修改版上复用。取帧每次仍限 6 个单元。上下文保留最近 72 项操作摘要和最多 3 张近期图片，可用 `recall(path="develop-0-3")` 取回该稿已记录的输出和图片，无需重跑。
- 每个执行结果按动作编号单独保存。若写入失败，同批后续写操作、诊断和重放暂停，仍可读取并检查差异。若前置操作出错或诊断明确失败，同批的试跑和修改提交会被拦截。拦截的试跑不占额度。下次调用可查看错误、修正并重测。恢复时会从已保存的操作重建阻断状态。
- 额度按模型请求计数。提高额度后从原断点续跑，已记录的批次仍计入总数。用尽额度时控制器在 `progress.json` 写明阶段和可调参数。机器人动作预算、正式复测和晋升标准保持不变。
- 每稿首次调查在没有图片、源码错误且仍有后续额度时，使用 `RSI_EVOLVER_FAST_MODEL`（可选，默认关闭）批量检索与取证。设置为空字符串可关闭分流。该请求只允许读取类动作和 `ready`，调用失败或响应不符合约定时，整批交回主模型。后续分析、诊断、改写和减法审查使用 `RSI_EVOLVER_MODEL`。Verifier 独立选模。
- 同一轮改稿会读取上一稿的提交与日志，核对输入策略和公开证据。每稿最多带入 12 条调查笔记、72 条可回读的历史输出、4 条匹配上一稿版本的成功诊断或回放摘要、4 份重新校验的公开归档。按 `previous_investigation.observations` 给出的完整键调用 `recall(path="previous/investigate-0-0")`。复用归档时以各自最新的 `index.json` 为准。历史结果只供参考，改动后须重新诊断。
- 新稿在 `handoff.json` 记录输入摘要，历史输出独立保存在 `previous-observations.json`。明确拒绝、版本不匹配或缺少有效提交时跳过继承。恢复已开始的旧稿时保持原调查记录。继承不复制上一稿的临时脚本、动作日志或试跑额度。

```bash
export RSI_EVOLVER_MODEL=""  # 留空使用控制器默认模型，或填入可用的开发模型
export RSI_EVOLVER_FAST_MODEL=""  # 可选，填入有权限使用的只读调查模型
export RSI_RESEARCH_PROBES=1
export RSI_RESEARCH_INSPECT=48
export RSI_RESEARCH_TURNS=112
export RSI_STATE_DIR=/absolute/path/to/new-state
```

按需使用 [VLM 与 SAM 定位服务](../../npu/POINT_SAM.md) 时，在对应 worker 设置 `STEWARD_POINT_SAM_PORT`。其余角色、SSH、NPU、SAM 和启动入口沿用原来的设置。用 `campaign96.py` 运行在线迭代。同一批 48 项基线只运行一次，收到首个有效成功和失败样本就可以启动研究，其他基线继续执行。开发试跑在当前局结束后优先于尚未领取的基线任务。新模式的对照执行路径发生变化，旧批次的测分记录不能直接作为新模式的配对基线。

每个工作区保存在 `$RSI_STATE_DIR/research/rNN-draft` 或 `rNN-rewrite`。检查 `work/scratch`、`log.json`、每轮动作 JSON、`change.diff` 和 `submission.json`。重启同一命令可复用已完成动作、补丁和试跑编号。源码或父版本不一致时拒绝恢复。调查或开发额度用完后可调高相应上限再继续。

### 离线验收

配置 SSH 和公开训练样本目录后，从本目录调用。仅使用归档与 CPU 容器，无需启动 lane、NPU、SAM 或模型定位服务。诊断工具可在已设置 DRAIN 的研究专用目录运行。离线流程固定关闭开发试跑和晋升，结果保存到新目录。

```bash
python -B offline_lab.py /path/to/public/r02-evidence.json /path/to/new-offline-lab
python -B -m unittest discover -s . -p 'test*.py'
RSI_LIVE_CPU=1 bash boot.sh -m unittest test_research_broker_live test_research_runtime test_original_replay test_research_evidence test_research_robot
```

最后一条需要 Linux、可用的 Docker 和本地已准备好的 `steward-perception-python:1` 镜像。模拟端口只在本机提供传感器输入，真实运行修改后的 Lite、HTTP 代理、Python 单元和插件。它无法替代 NPU 仿真任务成功率实验。
