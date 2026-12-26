---
kind: upgrade-guide
description: "DeepSeek trajectory conversations contain only native messages and initial tools. Per-request export derives training targets."
---

# DeepSeek trajectory conversations

English | [中文](guide.zh.md)

## Change

RSI writes only `messages` and `tools` to `conversation.json`. Assistant content contains ordered visible `text` and `tool_use` blocks. The exporter writes the original argument JSON directly into `input`. Images in tool results use episode-relative paths. The dataset reader still accepts earlier conversations.

## Migration

1. Identify the new format by its two top-level fields, `messages` and `tools`. Read each `tool_use` block’s `id`, `name` and `input`. Link the `tool_result` by `tool_use_id`.
2. Pass the `conversation.json` path to `steward.trajectory.deepseek.samples`. It derives training targets from episode logs and restores per-request images and tools from `observations/requests.jsonl`. Join depth and masks by `observation_id`. New episodes omit attachment IDs, checksums and segmentation cache keys.
3. Run `python -m steward.trajectory.dataset select --multimodal-sft` in the Steward environment. Check that each new-format row ends with its supervised assistant reply. Both SFT exports produce one row per eligible target for this format.
