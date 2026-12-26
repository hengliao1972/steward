---
kind: upgrade-guide
description: "Steward 的默认划分改为 v2.1，LIBERO 测试集的范围和编号发生变化。"
---

# Steward 在 v2.1 中调整 benchmark 场景编号

[English](guide.md) | 中文

## 变更

已发布目录和挂载官方 v2 清单的主机默认在 `--split` 和控制台使用 v2.1。v1 的编号可能指向其他任务。例如，MetaWorld 的 `bin-picking-v3` 从训练集第 25 号移到测试集第 0 号。v2.1 沿用 v2 的训练集和验证集，将 LIBERO-PRO 的 150 项与 LIBERO-Plus 的 10,030 项中的固定 200 项合为 LIBERO 测试集。自定义 v2 和只有 v1 的目录沿用原划分。

## 迁移

1. 复现旧实验时，在 `steward benchmark list` 和 `steward up` 中都加上原来的 `--split-version v1` 或 `--split-version v2`。例如，`steward benchmark list --split-version v2 --split test --benchmark libero-plus` 仍列出 10,030 项。核对 `manifestSha256` 是否与已保存的结果一致。
2. 运行 `steward benchmark list --split-version v2.1 --split test --benchmark libero`，确认有 350 项。按套件和任务名找到对应条目，再使用新编号。刷新控制台目录后，按子集编号选场景。例如，LIBERO 第 150 号对应 `libero-plus` 第 0 号。
3. 报告留出集成绩前，请用新测试集核查之前使用过的训练样本。切换划分无法消除已参与模型训练的任务对结果的影响。
