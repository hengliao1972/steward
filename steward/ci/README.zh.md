# Steward CI 服务器

[English](README.md) | 中文

服务器接收带签名的 GitHub Webhook，运行[必需测试](../README.zh.md)，再写入 `steward checks passed` 提交状态。自动门禁无需启用 Actions、注册运行器或配置仓库密钥。

## 接入仓库

1. 合并切换前，仓库管理员在 [Webhook 设置](https://github.com/hengliao1972/steward/settings/hooks)添加并启用 `https://linxlab-research.com/steward_data/ci/webhook`。选择 `application/json`，启用 SSL 验证，订阅 **Pull requests**。在服务器私密终端中读取 `/etc/steward-ci/webhook-secret` 并填入密钥栏。带签名的 ping 应返回 HTTP 200 和 `pong`。
2. 创建仅限本仓库的 GitHub 细粒度令牌，将 **Commit statuses** 设为 **Read and write**。在服务器交互终端执行 `sudo python3 /opt/steward-ci/configure_status.py`，在隐藏输入提示中粘贴令牌。该命令替换仅 root 可读的凭据并重启回写服务。两项凭据都不得写入命令参数、日志或 PR。
3. 确认[健康检查](https://linxlab-research.com/steward_data/ci/health)返回 worker 为 `ok`、reporter 为 `ready`。这只验证进程可用性。更新一个 PR，确认最新 SHA 出现提交状态，才能验证写入权限。在 `master` 保留必需状态 `steward checks passed`，允许回写账号作为来源。避免同时要求来自 GitHub Actions 的同名检查。

如果要启用合并队列，请先配置具有合并队列读取权限的 [GitHub App Webhook](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group)，将 `merge_group` 事件发送到同一地址。单独使用仓库 Webhook 可覆盖 PR。

## 可选的在线验证

每次收到带签名的 PR 事件，[Steward extensions](optional.py) 独立运行 [36 个 v2.2 样例](validation36.json)。分支保护仍只要求 `steward checks passed`，扩展检查保持可选。

前五组各取 6 条验证样例。SimplerEnv 只有测试集，列出的 6 条用作公开回归样例，后续评测时应注明这些样例已公开使用。36 项均沿用 v2.1 的索引和任务参数，索引从零计数。执行前，[校验器](cases.py)核对受信清单、[v2.2 划分](../src/steward/benchmark-splits.v2.2.json)的版本和摘要、任务参数及 [v2.1 场景分类](../src/steward/world/scene_taxonomy.json)。历史任务和成绩按原版本归档。

| 数据集 | 划分索引 | 主相机（宽×高，像素） | 覆盖范围 |
| --- | --- | --- | --- |
| RoboTwin | 0、1、2、3、6、7 | 640×480 | 按铃、双臂交接麦克风、同时提起双瓶、将汉堡和薯条摆上托盘、按颜色匹配鼠标垫、水平摇瓶。覆盖全部五类任务。 |
| LIBERO | 1、10、11、21、22、24 | 640×480 | 移放两把摩卡壶、收纳黄油并关抽屉、将平底锅放上柜顶、开炉灶、选取牛奶、按相对位置选碗。六类任务覆盖全部五个子套件。 |
| RoboCasa | 6、9、11、16、41、48 | 640×480 | 按大小选量杯、关冰箱抽屉、取咖啡杯、清洗沥水、使用锅铲、推拉烤架。六个区域使用不同的厨房布局，种子依次为 0、1、6、10、2、4。 |
| MetaWorld | 0、3、5、6、7、8 | 480×480 | 使用变体 10，按场景指令完成按键、关抽屉、越障搬放、到达、踢球和清扫。 |
| Internal TestBench（`steward`） | 0–5 | 2560×1920 | 六个内置验证场景各使用种子 100，通过 `steward up` 运行，读取任务报告和目标计数。 |
| SimplerEnv 测试 | 0、1、2、3、96、459 | 640×512 | 三种罐体姿态各取第 0 项，另取 `move_near` 的第 0、160、80 项。 |

在服务器的私密终端执行 `sudo python3 /opt/steward-ci/configure_status.py --deepseek`，输入专用 DeepSeek API 密钥。命令会重启扩展服务。缺少密钥时扩展检查会报错，配置完成后更新或重新打开 PR。来自复刻仓库的 PR 也会产生 API 费用。[转发服务](relay.py)原样转发项目配置的 DeepSeek Flash 输出和推理词元预算。每局同时只处理一个模型请求，流式响应沿用提供方的 300 秒空闲超时。CI 不额外限制词元预算、请求间隔、流总时长或单局请求次数。SAM 沿用项目的超时、并发和批量配置。

**托管评测。** 正式受信部署默认对六个基准全部使用 NPU 渲染。RoboTwin 和 Internal TestBench 用 T4，LIBERO、RoboCasa 和 MetaWorld 用 T5。SimplerEnv 的 Google Robot 用 T3（`tex_lit`），与官方原生渲染器不同。这些成绩用于 CI 回归检查。

**独立评测。** 本仓库的[串行执行脚本](episode.sh)为每个样例启动独立容器，使用 CPU 原生渲染。密钥只保留在主机上，容器使用占位密钥。分割请求转发至本机 SAM 服务。[CI 适配器](driver.py)将 v2.2 参数交给[评测执行器](../rsi/src/steward_rsi/bench_driver.py)。RoboTwin、LIBERO 和 RoboCasa 的评测结果中，`camera_size` 必须为 `[640, 480]`。外部模拟器和 Ego 各有最多 240 秒启动时间，智能体执行时限为 1,800 秒。内置场景的 1,800 秒包含启动。容器另设 45 分钟保护时限，超时按基础设施故障处理。

[Python 执行代理](../experiments/agentic/research_cells.py)接收的 RGB-D 数据单帧上限为 32 MiB，整组观测上限为 160 MiB。大帧传输时，若 `f0.npz` 和主相机的数据相同，只传一次，计算总大小时仍计两份。小帧沿用原有 JSON 格式。

通过 `GET /steward_data/ci/jobs/<id>/extensions` 查看当前任务、两种服务的响应次数、模拟器步数及官方步数上限。只有官方判定成功且两种服务均有响应才通过。模拟器结束或步数耗尽（`horizon_done`）、智能体自行结束（`agent_done`）、智能体用时耗尽（`timeout`）时，尚未成功的样例记为任务未完成。缺少响应、启动失败和进程崩溃单独记为错误。详细日志保存在 `/var/cache/steward-ci/extensions` 下。新投递 ID 会重新执行，重复投递相同 ID 会复用结果。

CI 为 SimplerEnv 的 Google Robot 显式设置 `SX_STOP_ON_SUCCESS=1`，每个样例只执行一次。在第 1 至 80 步内，官方环境首次判定成功即结束本局。`success_within_80` 记录按此规则及上述服务响应要求判定的通过结果。超时、崩溃或执行零步均无法通过。

`port_snapshot` 记录停止时的环境判定。终局记录中的动作和仿真步数必须一致。`end_at_80` 表示两者均达到 80，`success_at_80` 则要求在第 80 步通过 CI。提前成功的样例可以通过 CI，第 80 步的结果仍未知。[Universal 历史全量评测](../rsi/README.zh.md)分别报告停止时和第 80 步的结果。

## 运行与恢复

[HTTP 服务](api.py)校验原始请求体的 SHA-256 签名、仓库名和数字 ID。它接收面向 master 的 PR 新建、同步、重新打开、转为可审查事件，以及合并队列的 `checks_requested` 事件。PR 测试头提交，合并队列测试合成提交。同一投递 ID 只入 SQLite 队列一次。HTTP 失败后可从 GitHub 重新投递。需要重新测试时可重新打开或更新 PR。

[执行服务](worker.py)从固定的公开仓库下载源码归档。任务串行运行，最多再排队 12 个。容器限制为 8 个 CPU、16 GiB 内存，使用只读根文件系统、临时存储与回环网络，不挂载凭据或加速卡。测试最长运行 120 分钟，任务总预算 140 分钟。执行服务重启会把中断的任务标记为错误。

[测试脚本](run.sh)在 ARM64 上使用 Mesa，通过用户态 x86-64 模拟运行完整 USD 测试文件，其余核心用例、toy 套件和 CPU 纹理测试原生运行。执行服务为每个任务向扩展检查使用的同一个本地 SAM 实例发送一次固定图片。容器内的 PR 客户端必须构造相同请求，解码本次实时响应，并通过掩码断言。服务故障或依赖文件不匹配会使任务失败。

[回写服务](report.py)将等待状态和最终结果发送到 GitHub 提交状态接口。每个 SHA 只有最新任务能更新对应回写记录。写入失败时逐步延长重试间隔。必需检查自投递起最多重试一天，扩展检查自最近一次进度更新起最多重试三天。可查看 `steward-ci-api`、`steward-ci-worker` 和 `steward-ci-report` 的系统日志。执行服务记录任务 ID。状态链接展示摘要，测试输出保存在 `/var/cache/steward-ci/<id>.log`。后续任务清理超过七天的记录和日志，保留排队中和运行中的扩展记录。

## 服务器维护

受信任代码放在 `/opt/steward-ci`。HTTP 服务使用安装了[固定依赖](api.lock)的虚拟环境。四个 systemd 单元通过 `steward-ci` 组共享 `/var/lib/steward-ci`。仅两个执行服务可访问 Docker 及其私有缓存。[Nginx 配置](steward-ci.location.conf)把 CI 前缀转发到回环地址，并复用现有数据服务的连接数限制。数据下载路径保持只读。

依赖变更经审查后，在执行服务空闲时进入可信 CI 目录运行 `bash build.sh /path/to/reviewed/steward`。Linux ARM64 主机需要 Docker、Python 3.11 slim 镜像、curl、tar 和 xz。构建过程校验 Node 24 和锁定的安装包，准备 USD 动态库链接并生成 SAM 输入。禁止直接用未经审查的 PR 重建镜像。在已审核源码的 `steward/ci` 目录运行 `/opt/steward-ci/venv/bin/python -B -m unittest -v test_api test_report test_sam test_optional test_prepare test_relay` 可用临时数据库测试接入和回写逻辑，期间不会写入 GitHub。

构建必需检查的镜像后，在启动 `steward-ci-extensions.service` 前运行 `bash build-extensions.sh /path/to/reviewed/steward`。它使用 `/mnt/sfs_steward/steward-benchmarks` 下受信任的 ARM64 运行库和锁定的数据压缩包。重建时保持扩展执行服务空闲。SimplerEnv 的 SAPIEN 2 单独使用 NumPy 1.26.4。更换运行库后，单独做一次 80 步兼容性检查并核对终局记录，首帧渲染无法覆盖逆运动学运算。每个任务用离线依赖编译提交的 Harness。锁定依赖有变更时，需经审查后重建。
