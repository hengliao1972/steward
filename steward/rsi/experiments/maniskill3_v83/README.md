---
description: "Run an isolated RSI 8.3.1 episode on the installed ManiSkill 3 Panda benchmark and inspect the recorded controls."
---

# RSI 8.3.1 on ManiSkill 3

English | [中文](README.zh.md)

## Summary

This experiment runs one published split entry under a private RSI v8 profile. The model selects a motion from RGB-D measurements or proposes base-frame poses. The executor checks the grasp and remaining steps between commands. The benchmark supplies the verdict.

## Run one episode

Use the Steward directory with its installed RSI profile, Node.js 24, GNU patch and the ManiSkill 3 benchmark environment. Use a host Python with Steward, NumPy, SciPy and Pillow. Point `STEWARD_MANISKILL3_PYTHON` to the simulator interpreter. The source hashes in `sources.json` identify the four files the installer patches in the output directory.

```sh
export PATH="$PWD/var/runtime/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/rsi/src"
D=rsi/experiments/maniskill3_v83
node --test "$D/tabletop.test.mjs"
python "$D/run.py" --split train --index 3 --output var/rua/check-profile --prepare-only
node "$D/replay.mjs" var/rua/check-profile
```

The preparation check needs no model key. For a live run, configure Steward's DeepSeek credentials and use a fresh output directory. The runner refuses to overwrite an existing directory.

```sh
python "$D/run.py" --split train --index 3 --output var/rua/pull-cube
```

Use indices 0–4 for `train`, 0–1 for `validation` and 0 for `test`. Each invocation runs the selected manifest seed once with `deepseek-flash`, low reasoning effort and at most 100 model requests. The simulator allows 50 control steps for the training and validation tasks and 100 for side insertion.

## Inspect an episode

Read `eval.json` for the environment score, `result.json` for the model request count and `camera-diagnostic.json` for initial visual measurements. Row zero in `steps.jsonl` records the reset. Each following row includes a seven-component normalized action, resulting joint readings and the simulator verdict. Match each row number to its RGB and depth files in `frames/`. Keep the run directory private because it includes the local DSH session.

The controller uses encoder feedback, the base camera, calibration and the step clock. Scores, rewards and recorded trajectories stay outside the planning inputs. Success stops execution even if the last command has remaining waypoints. Training and validation informed the revisions, including the release clearance above a visible tray. A single seed per task only measures performance on these starts.
