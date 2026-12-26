---
kind: upgrade-guide
description: "DeepSeek 轨迹对话只保存原生消息和初始工具定义，按请求导出时再生成监督目标。"
---

# DeepSeek 轨迹对话

[English](guide.md) | 中文

## 变更

RSI 的 `conversation.json` 只包含 `messages` 和 `tools`。助手的 `content` 按顺序保存可见的 `text` 和 `tool_use` 块。工具参数原文直接写入 `input`。工具返回中的图片使用回合相对路径。数据集读取程序仍支持旧版对话。

## 迁移

1. 通过 `messages` 和 `tools` 两个顶层字段识别新版对话。读取每个 `tool_use` 的 `id`、`name` 和 `input`，按 `tool_use_id` 关联 `tool_result`。
2. 将 `conversation.json` 的路径传给 `steward.trajectory.deepseek.samples`。导出器根据回合日志生成监督目标，并用 `observations/requests.jsonl` 还原每次请求的图片和工具范围。用 `observation_id` 关联深度与掩码。新回合省略附件 ID、文件校验和与分割缓存键。
3. 在 Steward 环境中运行 `python -m steward.trajectory.dataset select --multimodal-sft`，确认新版每行最后一条消息都是要监督的助手回复。新版的两种 SFT 导出均按可训练目标逐行生成。
