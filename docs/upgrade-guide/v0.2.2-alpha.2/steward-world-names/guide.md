---
kind: upgrade-guide
description: "Steward removes paired World names ending in `-open` from scenario selection."
---

# Steward uses one name per built-in World

English | [中文](guide.zh.md)

## Change

Steward previously listed 34 additional versions of built-in Worlds with a trailing `-open`. Scripts that select these names now fail. The three standalone tasks with an `open-` prefix remain available. Existing files stay on disk.

## Migration

1. Remove the trailing `-open` in each paired scenario argument. For example, replace `--scenario cobot-kitchen-open` with `--scenario cobot-kitchen`. Keep the `bench:` prefix for benchmark commands.
2. Run `steward up --scenario cobot-kitchen --no-dispatch-task` and check the scene and task in the console. Use `steward benchmark list` to verify the names used by batch jobs.
