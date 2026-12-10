---
kind: upgrade-guide
description: "Saved Doro policies must submit body actions to Execute and use Reflect to review execution feedback."
---

# Doro body controls

English | [中文](guide.zh.md)

## Change

The Steward Doro profile accepts an ordered array of body actions in Plan and Execute. Saved policies that request a pick or place receipt or call Summarize need updating.

## Migration

1. In the file passed to `--doro-policy`, replace `Summarize` with `Reflect`. Reflect uses the latest Execute result by default.
2. Express grasp and placement strategies in the policy or the read-only `--doro-experience` file. Have the model choose actions from the connected instance’s `GET /ego/body` response. For example, a Cobot Magic instance can accept `Execute({"actions":[{"action":"gripper","arm":"R","mode":"open"}]})`.
3. Add an optional `verify` check to Plan. Execute inherits it for the same ordered actions. Inspect `evidence.status`, the measured pinch point and hand feedback after motion. Occluded targets and missing contact signals can produce `unknown`.
4. Start a new Doro episode. Check the Execute feedback for the completed action count and use Observe to confirm the body state. See the [Doro controller](../../../../steward/README.md).
