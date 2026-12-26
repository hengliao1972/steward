---
description: "在已安装的 ManiSkill 3 Panda 基准上隔离运行一轮 RSI 8.3.1，并检查控制记录。"
---

# 在 ManiSkill 3 上运行 RSI 8.3.1

[English](README.md) | 中文

## 摘要

本实验用独立的 RSI v8 配置运行已发布划分中的一个任务。模型根据 RGB-D 测量结果选择动作，也可以直接指定基座坐标系下的位姿。执行器在指令之间核验夹持状态和剩余步数。基准环境判定成败。

## 运行一个回合

在 Steward 目录中操作，使用已安装的 RSI 配置、Node.js 24、GNU patch 和 ManiSkill 3 基准环境。宿主 Python 需要 Steward、NumPy、SciPy 和 Pillow。将 `STEWARD_MANISKILL3_PYTHON` 指向模拟器解释器。`sources.json` 中的哈希标识安装器在输出目录中修改的四个文件。

```sh
export PATH="$PWD/var/runtime/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/rsi/src"
D=rsi/experiments/maniskill3_v83
node --test "$D/tabletop.test.mjs"
python "$D/run.py" --split train --index 3 --output var/rua/check-profile --prepare-only
node "$D/replay.mjs" var/rua/check-profile
```

准备检查不需要模型密钥。正式运行前，配置 Steward 的 DeepSeek 凭据并指定新输出目录。程序拒绝覆盖已有目录。

```sh
python "$D/run.py" --split train --index 3 --output var/rua/pull-cube
```

`train` 可选索引 0–4，`validation` 可选 0–1，`test` 只可选 0。每次按清单种子运行一轮，使用 `deepseek-flash`、低推理强度，最多请求模型 100 次。模拟器对训练和验证任务开放 50 个控制步，侧插任务为 100 步。

## 检查回合

查看 `eval.json` 中的环境评分、`result.json` 中的模型请求次数和 `camera-diagnostic.json` 中的初始视觉测量。`steps.jsonl` 第 0 行记录重置状态。后续每行包含一个七维归一化动作、执行后的关节读数和仿真判定。行号与 `frames/` 下的 RGB 和深度文件一一对应。运行目录包含本地 DSH 会话，请妥善保管。

控制器使用编码器反馈、基座相机、标定和步数。评分、奖励和记录的轨迹不进入规划输入。环境判定成功时，即使最后一条指令还有路径点，执行也会结束。训练和验证都参与了修订，包括可见托盘上方的释放间隙。每个任务只用一个种子，结果只反映这些初态的表现。
