---
kind: upgrade-guide
description: "Steward RSI 默认启用 World-ICL，并将新演练结果保存为配对快照。"
---

# Steward RSI 默认加载 World-ICL

[English](guide.md) | 中文

## 变更

此前 RSI 需要显式开启记忆。现在省略配置时，会启用 V0 经验提示和局内操作记录。单独运行 Universal 评测执行器时也默认启用 V0。演练将清单和快照写入输出目录。新版不会自动导入 `wicl/versions/N`，也不再使用 `restore-world-icl N`。

## 迁移

1. 如需保持关闭，在 RSI 的 TOML 文件中将 `[world_icl]` 下的 `enabled` 设为 `false`。单独运行评测时设置 `STEWARD_WORLD_ICL=0`。
2. 如需沿用旧版本，将同一个 `wicl/versions/N` 目录中的 `playbook.json` 和 `library.json` 复制到新实验目录。在 `[world_icl]` 下将 `playbook_path` 和 `library_path` 指向这两份副本。将原件与演练输出分开保存。
3. 运行 `python -m steward_rsi --config rsi.toml check` 并检查 World-ICL 一行。使用新版时，一起保留 `wicl/wicl_manifest.json` 和对应快照。如需选择旧版本，将保存的清单指向的两份快照复制到新的输出目录并指定路径。
