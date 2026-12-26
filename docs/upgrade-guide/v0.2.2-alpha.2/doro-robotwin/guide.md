---
kind: upgrade-guide
description: "RoboTwin uses RSI v11 by default and ends the action block when the evaluator reports success."
---

# RSI v11 becomes the default for RoboTwin

English | [中文](guide.zh.md)

## Change

Steward users running RSI on `robotwin-aloha-agilex` without a version override previously got v9. The v11 default keeps the dual-arm policy and experience. In agent benchmarks a successful RoboTwin verdict ends the current action block even if the arm has yet to reach its target. The next decision is an agent-authored `Exit` with reason `completed`.

## Migration

1. To reproduce the earlier behavior, set `RSI_VERSION=v9` in the environment that launches Steward. To use v11, remove the old override from the environment and `steward/.env` or set `RSI_VERSION=v11`.
2. Start a new episode and check `version` in the RSI Memory task record. For v11, consumers of `Execute` should check `postcondition.taskCompleted` before interpreting a partial action count as a failure.
