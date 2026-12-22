# Bridge and Universal Lite with online Python

English | [中文](README.zh.md)

Bridge and Universal Lite share public Robot Port sensors, independent scoring and the Python sandbox. The experiment launcher `boot.sh` defaults to `bridge`. Steward keeps its usual default outside these experiments.

| Experiment | Selection | Motion and perception |
| --- | --- | --- |
| [Bridge](hooks/bridge.py) | `STEWARD_EGO_ENGINE=bridge` | The agent writes RGB-D and SAM 3 estimation code, then plans via explicit waypoints or a current `program_id`. Bridge serves its own HTTP API. |
| [Universal Lite](../../src/steward/ego/universal_lite.py) | `STEWARD_EGO_ENGINE=universal_lite` | Native perception with explicit waypoints, TCP adjustments, gripper and base actions. Set `STEWARD_LITE_LEGACY_SKILLS=1` to restore the previous skills and prompt. |

## Run a validation episode

Use an isolated Linux checkout. Follow the [tool instructions](TOOLS.md) to build DSH and run `install_dsh.py` after each build. Follow [NPU and SAM setup](NPU.md) for the image, models, data, virtual environments, `profile/` and local `agentic.local.sh`. Supply `DEEPSEEK_API_KEY` through a trusted environment.

Run these examples here with device 0 allocated and ports 37220 and 37221 available. Validation uses the [18 pinned v2 selectors](validation_cases.py) from PR #96. Leave engine selection out of the local configuration so each command can choose its own engine.

```bash
bash boot.sh port96.py check
bash sam/serve.sh start 0
bash sam/serve.sh probe 0
STEWARD_EGO_ENGINE=bridge bash boot.sh trial.py libero 1 0 37220 bridge-lb1
STEWARD_EGO_ENGINE=universal_lite bash boot.sh trial.py libero 1 0 37220 lite-lb1
bash sam/serve.sh stop 0
```

The [launcher](trial.py) takes a benchmark, split index, physical device, first port and unique tag. Each episode has its own directory, a 1,800-second model budget and a physical step limit.

## Review results

* In `runs/<tag>/result.json`, `official_success` comes from the independent port. The `success` field also requires valid run evidence, a successful SAM Python cell and recorded calls to `on_estimate`, `on_plan` and `on_motion`. A clean process exit alone cannot establish success. Custom NPU rendering results do not qualify for official leaderboards.
* [Online programs](../../src/steward/ego/perception_python.py) can process only the data provided to the sandbox. [Callbacks](../../src/steward/ego/plus_bench_hooks.py) participate in estimation, planning and motion. Bridge and Lite revoke previous waypoints and receipts before reusing source, even if the new run fails or returns no waypoints.
* Bridge and Lite share the [motion implementation](../../src/steward/ego/lite_port_motion.py). The `sources` entry in `policy.json` records its SHA-256 digest.

## Offline checks

From the repository's `steward/` directory, use Python 3.11 or later with Steward, RSI and test dependencies installed. These tests use simulated ports and synthetic records without starting training, SAM or NPU services.

```bash
export STEWARD_SOURCE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
python -B -m pytest -q experiments/agentic
```

Track code, prompts, validation selectors in Git. Keep weights, datasets, credentials, device settings, and logs local.
