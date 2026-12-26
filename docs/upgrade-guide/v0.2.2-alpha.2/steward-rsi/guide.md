---
kind: upgrade-guide
description: "Steward replaces its two robot bundles with @steward/dsh-bundle-rsi and renames the native profile to rsi."
---

# Steward uses one RSI bundle

English | [中文](guide.zh.md)

## Change

The `rsi` profile exposes native decisions. The `ego` profile retains programmatic tool calling. Both load `@steward/dsh-bundle-rsi`. New native runs identify the controller as `rsi` and store the terminal decision in `rsiOutcome`. Existing episode files remain unchanged.

## Migration

1. Run `steward/scripts/setup-dsh-profiles.sh` or its PowerShell counterpart. Use `var/dsh/rsi` under Steward for the native home. Reapply custom profile overrides there. Keep old installations with their original source checkout for frozen comparisons.
2. Change `--controller doro-bot` to `--controller rsi`, `--doro-*` flags to `--rsi-*` and `DORO_*` settings to `RSI_*`. Update console clients to use `/console/rsi/` and `rsiContext`.
3. Check `dsh --profile rsi --dump-config` in the new home for `rsi-tools`. Use `--profile ego` in the existing robot home for programmatic tasks. Check the recorded profile on the first new decision trace.
