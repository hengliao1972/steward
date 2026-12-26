---
kind: upgrade-guide
description: "Steward 将两个机器人 bundle 合并为 @steward/dsh-bundle-rsi，原生工具配置改名为 rsi。"
---

# Steward 统一使用 RSI bundle

[English](guide.md) | 中文

## 变更

`rsi` 配置提供原生决策工具，`ego` 配置保留程序化工具调用。两者都加载 `@steward/dsh-bundle-rsi`。新原生回合将控制器记为 `rsi`，终局决策写入 `rsiOutcome`。历史回合文件保持原样。

## 迁移

1. 运行 `steward/scripts/setup-dsh-profiles.sh` 或对应的 PowerShell 脚本。原生模式使用 Steward 下的 `var/dsh/rsi`，请在该目录重新应用自定义配置。做冻结版本对比时保留旧安装及其配套源码。
2. 将 `--controller doro-bot` 改为 `--controller rsi`，将 `--doro-*` 参数和 `DORO_*` 设置分别改为 `--rsi-*` 和 `RSI_*`。控制台客户端改用 `/console/rsi/` 和 `rsiContext`。
3. 在新主目录下运行 `dsh --profile rsi --dump-config`，确认配置包含 `rsi-tools`。程序化任务仍在原机器人主目录使用 `--profile ego`。在新录制的首条决策轨迹中核对配置名。
