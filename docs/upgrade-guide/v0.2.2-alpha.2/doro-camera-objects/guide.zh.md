---
kind: upgrade-guide
description: "RSI 的相机观测统一使用 objects，替代分开的检测与几何列表。"
---

# RSI 相机观测

[English](guide.md) | 中文

## 变更

RSI 策略和调用 `POST /body/camera`、`POST /body/camera/refresh` 的客户端现在每次观测收到一份 `objects` 数组。返回结果移除了 `visible`、`surfaceLandmarks.regions` 和 `rgbdInBase`。已有记录保留原字段。

## 迁移

1. 在 `--rsi-policy` 文件和相机读取程序中，从同一物体读取 `category`、`centerM`、`sizeM`、`yawDeg` 和 `topM`。使用坐标前先检查 `frame`。支撑面高度由可选字段 `surfaceZ` 提供。
2. 仅在同一相机的同一次曝光中使用 `id`。可用非空的 `maskId` 在保存的 `ego_mask` 中查找对应像素。仅通过深度发现的物体可能具有空的 `maskId` 和未知类别。
3. 启动新回合，用 `Observe` 指定相机。确认 `objects` 包含测量值，且支持图像的模型仍会收到随工具结果发送的 JPEG。
