---
kind: upgrade-guide
description: "Steward defaults to v2.1, changing which LIBERO tests run and how they are numbered."
---

# Steward benchmark indices change in v2.1

English | [中文](guide.zh.md)

## Change

The published catalog and hosts with the official v2 manifest default to v2.1 for `--split` and the console. An index from v1 can select another task. For example, MetaWorld’s `bin-picking-v3` moves from train index 25 to test index 0. V2.1 keeps the v2 training and validation tasks. It combines all 150 LIBERO-PRO tasks with a fixed 200 of the 10,030 LIBERO-Plus tasks into one LIBERO test set. Custom v2 and v1-only installations keep their previous split.

## Migration

1. To replay an experiment, pass the original `--split-version v1` or `--split-version v2` to both `steward benchmark list` and `steward up`. For example, `steward benchmark list --split-version v2 --split test --benchmark libero-plus` still lists 10,030 entries. Check that `manifestSha256` matches the saved result.
2. Run `steward benchmark list --split-version v2.1 --split test --benchmark libero` and confirm that it lists 350 entries. Match the suite and task name before using a new index. Refresh the console catalog and select by subset index. For example, LIBERO index 150 is `libero-plus` index 0.
3. Check any previous training examples against the new test set before reporting a held-out score. Changing the split does not remove tasks already used to train a model.
