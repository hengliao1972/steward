---
title: Steward 与 System 1 指令集
subtitle: |
  Steward and System 1 Instruction Set\
  [github.com/hengliao1972/steward](https://github.com/hengliao1972/steward)
author: Liao Heng
date: 2026 年 12 月 25 日
lang: zh-CN
---

## Steward 系统架构

![机器人读不到 GT · 智能体负责意图，实时进程负责执行 · 对 DeepSeek Harness 零侵入](figures/architecture.png)

## 主要构成部分

| 组成 | 所属 | 职责 |
|---------|------|--------------------|
| WSim 与 Sensor Renderer | Steward 平面 | 推进世界物理，是 GT 的唯一来源；为每个机器人渲染带噪声的 RGB-D 与编码器读数，执行机器人发出的动作 |
| World Harness（WH） | Steward 平面 | 每个世界一个 DSH 实例；构建资产、编排场景、在运行中注入扰动；经 WCA 操作世界，不进入物理回路 |
| Observer 与 Recorder | Steward 平面 | 只读对比 GT 与各机器人的 Ego-State，度量覆盖缺失、估计误差和过时状态；记录轨迹与会话日志 |
| Ego Harness（EH） | Ego 系统 | 每个机器人一个 DSH 实例；理解任务、做长时规划和技能编排；只能经 Ego API 感知和行动 |
| Ego Runtime（ER） | Ego 系统 | 实时部分，不含 LLM；感知与状态估计维护 Ego-State，ESim 预测动作后果，运动规划、技能执行和安全监督 |
| Embodiments 与 Benchmark | 本体与评测 | steward-bot、cobot-magic、agilex-usd 等本体定义；LIBERO、RoboCasa、RoboTwin 等外部场景适配；Doro 控制器与 RSI 迭代 |

## Ego 系统的三层角色

| 层 | 角色 | 在 Steward 中的对应 |
|--------|-------------|----------|
| **System 2 · 大脑** | 理解任务意图并做长时规划，把意图转换为指令序列；依据闭环结果调整后续指令 | Ego Harness、Doro 控制器；LLM / VLM 驱动，以秒计 |
| ↕ 指令集 | System 2 与 System 1 之间的接口，本文主题 | 已有 navigate、pick、place 等技能动词 |
| **System 1 · 小脑** | 执行指令：把每条指令及其多模态参数转换为连续动作；采用 World Action Model 或 VLA 这类架构 | Ego Runtime 的运动规划与技能执行 |
| ↕ Sensor / Actuator 接口 | System 1 与 System 0 之间的接口 | Sensor HAL、Actuator HAL、机器人端口 |
| **System 0 · 机器** | 提供底层 sensor、actuator 接口，机器人本体的基本组件，以及本体整体的定义描述和仿真建模 | embodiments/\*.yaml 本体定义；MJCF / USD 模型；WSim 仿真 |

## System 1 指令集：System 2 与 System 1 的接口

- **一条指令 = 操作码 + 多模态参数**，操作码来自一个有限、最小的指令集合
- **参数**包括且不限于：坐标、速度、力、几何信息，操作对象的图像、segmentation mask，代表预期接触力的触觉传感器图像
- **Steward 现状**：各本体的 control_face 已声明 verbs 和 primitives，可作为指令集设计的起点

| 类比 CPU | Ego 系统 | 说明 |
|------|------|---------|
| 程序与编译器 | System 2 · 大脑 | 把意图转换为指令序列 |
| 指令集（ISA） | System 1 指令集 | 有限指令 + 多模态参数 |
| 处理器实现 | System 1 模型 | World Action Model / VLA |
| 硬件电路 | System 0 · 机器 | sensor、actuator 与本体 |

## 指令集的六个设计假设

- **A 最小集合**：指令是一个有限的最小集合，不是完全开放的无限集合，例如不接受任意的自然语言描述
- **B 多模态参数**：每条指令可带丰富的参数，包括坐标、速度、力、几何信息，以及 System 1 所需的对象图像、segmentation mask、触觉图像
- **C 表达力与完备性**：类比图灵完备，指令序列可表达机器物理能力范围内的全部动作；物理能力具备时，应能表达梅西在球场、李宁在体操比赛中的动作序列
- **D 可反向映射**：给定一段视频，例如梅西的足球比赛，可通过视觉算法反向生成完成其中动作的指令序列
- **E 可单独验证**：针对有限指令集搜集、生成数据，持续强化训练 System 1；用成功率和精度度量 System 1 当前的水平
- **F 支撑 System 2 训练**：指引大脑模型把意图转换为指令序列；System 2 也可被强化训练，增强全系统闭环后达成的能力

## 连接方式：隐空间连接与 decoder head

- 显式指令未必是 System 2 与 System 1 之间唯一的连接方式，两者很可能采用隐空间（latent space）连接
- 即使采用 latent space 连接，也要引入 decoder head，把 latent space 的信息解码为显式指令
- 显式指令使指令序列可以被检查；反向映射、单独验证和 System 2 训练（性质 D、E、F）都建立在它之上

![](figures/latent-decoder.png)

## 分层设计的目的：化繁为简，分而治之

- **限定范围**：System 1 需要建立的能力限定在有限的指令集内
- **独立演进**：System 0、1、2 的能力可以相对独立地演进
- **单独评价**：每一层的能力指标都可以单独评价

| Steward 现有的支撑 | 内容 |
|-----|-------------|
| 本体定义 | embodiments/\*.yaml 描述机械、传感器、自模型和 control_face |
| 仿真闭环 | WSim 推进物理，World 按 World State 独立判定任务结果 |
| 轨迹数据 | 可录制各相机视频、动作和标注，汇成轨迹数据集 |
| Benchmark | 已划分训练 407、验证 102、测试 3,545 个场景条目 |
| Doro RSI | Verifier 从任务轨迹和 World 评分提炼策略与经验 |
