---
kind: upgrade-guide
description: "RoboTwin 默认使用 RSI v11，评测器判定成功后结束当前动作块。"
---

# RoboTwin 默认使用 RSI v11

[English](guide.md) | 中文

## 变更

在 Steward 中使用 RSI 控制 `robotwin-aloha-agilex` 时，未指定版本的用户此前使用 v9。现在默认使用 v11，沿用双臂策略和经验。在 Agent 基准中，RoboTwin 判定成功后，即使机械臂尚未到达目标位置，当前动作块也会结束。下一步由 Agent 自行调用 `Exit`，将原因设为 `completed`。

## 迁移

1. 如需复现原有行为，在启动 Steward 的环境中设置 `RSI_VERSION=v9`。如需使用 v11，删除环境和 `steward/.env` 中的旧版本设置，或设置 `RSI_VERSION=v11`。
2. 启动新回合，查看 RSI Memory 任务记录中的 `version`。读取 v11 的 `Execute` 结果时，先检查 `postcondition.taskCompleted`，再判断动作计数未满是否意味着失败。
