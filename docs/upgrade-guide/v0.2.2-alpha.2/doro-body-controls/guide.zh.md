---
kind: upgrade-guide
description: "已保存的 Doro 策略需向 Execute 提交本体动作，并使用 Reflect 反思执行反馈。"
---

# Doro 本体控制

[English](guide.md) | 中文

## 变更

Steward 的 Doro 配置在 Plan 和 Execute 中接收有序的本体动作数组。使用抓取或放置回执或调用 Summarize 的已有策略需要更新。

## 迁移

1. 在传给 `--doro-policy` 的文件中将 `Summarize` 改为 `Reflect`。Reflect 默认读取最近一次 Execute 的结果。
2. 把抓取和放置的方法写在策略或只读的 `--doro-experience` 文件中。让模型从当前实例 `GET /ego/body` 返回的动作中选择。例如，Cobot Magic 实例可执行 `Execute({"actions":[{"action":"gripper","arm":"R","mode":"open"}]})`。
3. 可在 Plan 中添加 `verify` 检查。Execute 执行同一有序动作序列时会沿用该检查。动作结束后核对 `evidence.status`、实测夹取点和手部反馈。目标被遮挡或缺少接触信号时可能返回 `unknown`。
4. 启动一局新的 Doro 任务，在 Execute 反馈中检查已完成的动作数，并用 Observe 核对本体状态。参见 [Doro 控制器](../../../../steward/README.zh.md)。
