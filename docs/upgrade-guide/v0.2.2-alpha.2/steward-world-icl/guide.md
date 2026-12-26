---
kind: upgrade-guide
description: "Steward RSI enables World-ICL by default and uses paired snapshots for new rehearsal results."
---

# Steward RSI loads World-ICL by default

English | [中文](guide.zh.md)

## Change

RSI previously required an explicit opt-in. Omitted settings now enable V0 guidance and advisory action history. The standalone Universal benchmark driver also uses V0 by default. Rehearsal writes a manifest and snapshots under the output directory. The new reader does not automatically import `wicl/versions/N` or use `restore-world-icl N`.

## Migration

1. To keep memory off, set `enabled = false` under `[world_icl]` in the RSI TOML file. For standalone benchmark runs, set `STEWARD_WORLD_ICL=0`.
2. To reuse an old revision, copy both `playbook.json` and `library.json` from the same `wicl/versions/N` directory to a new experiment directory. Set `playbook_path` and `library_path` to those copies under `[world_icl]`. Keep the originals separate from rehearsal output.
3. Run `python -m steward_rsi --config rsi.toml check` and inspect the World-ICL line. For the new layout, keep `wicl/wicl_manifest.json` with its matching snapshots. To select an earlier pair, use copies of both files identified by the saved manifest in a fresh output directory.
