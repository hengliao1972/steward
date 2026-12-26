---
kind: upgrade-guide
description: "Steward 不再提供以 `-open` 结尾的配对场景名。"
---

# Steward 每个内置场景只保留一个名称

[English](guide.md) | 中文

## 变更

Steward 过去额外列出 34 个带 `-open` 后缀的配对场景。使用这些名称的脚本现在会报错。以 `open-` 开头的三个独立任务仍然可用。磁盘上的已有文件会保留。

## 迁移

1. 去掉配对场景参数末尾的 `-open`。例如，将 `--scenario cobot-kitchen-open` 改为 `--scenario cobot-kitchen`。使用基准测试命令时保留 `bench:` 前缀。
2. 运行 `steward up --scenario cobot-kitchen --no-dispatch-task`，在控制台核对场景和指令。运行 `steward benchmark list` 核对批处理脚本中的场景名。
