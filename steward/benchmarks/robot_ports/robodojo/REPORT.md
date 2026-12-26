# RoboDojo dual X5 stacking experiment

[中文](REPORT.zh.md)

**0/10 successes (0%).** Both free stacking and stacking in a specified color order scored 0/5, averaging 1,484.1 and 1,471.4 seconds respectively. All ten episodes executed actions and none were invalid. These results cover two tasks in the MuJoCo CPU development environment. The run excluded Isaac Sim, RTX and NPU rendering and contributes to neither official scores nor Steward v2.1 totals.

## Episodes

| Task | Layout | Success | Steps | Time (s) | End reason | Wrist limit mentions | Vision timeouts |
|---|---:|---|---:|---:|---|---:|---:|
| `stack_blocks` | 1 | No | 471/550 | 780.8 | agent_done | 17 | 4 |
| `stack_blocks` | 2 | No | 271/550 | 1873.3 | timeout | 5 | 15 |
| `stack_blocks` | 3 | No | 139/550 | 1035.1 | agent_done | 6 | 6 |
| `stack_blocks` | 4 | No | 224/550 | 1859.1 | timeout | 7 | 6 |
| `stack_blocks` | 5 | No | 255/550 | 1872.4 | timeout | 1 | 11 |
| `stack_blocks_by_language` | 1 | No | 400/400 | 1824.3 | horizon_done | 6 | 7 |
| `stack_blocks_by_language` | 2 | No | 309/400 | 1857.9 | timeout | 0 | 6 |
| `stack_blocks_by_language` | 3 | No | 57/400 | 808.9 | agent_done | 0 | 5 |
| `stack_blocks_by_language` | 4 | No | 400/400 | 993.8 | horizon_done | 13 | 1 |
| `stack_blocks_by_language` | 5 | No | 372/400 | 1872.3 | timeout | 6 | 25 |

## Protocol

The run used Universal Ego, DeepSeek Flash (medium), online coding and V0 World ICL from [#104](https://github.com/hengliao1972/steward/pull/104). That suite excludes RoboDojo. We adopted its five runs per RoboTwin task, selecting seed 0 and layouts 1–5. Layout 0 was reserved for debugging. Each run used a separate session and ports, with no RSI iterations or retries of valid failures.

The evaluated build combined the final head of PR #104 and the X5 adapter with MuJoCo 4.1.0, three RGB-D feeds and two SAM3 services on a 910B host. The 15-card library SHA-256 was `912cf54d0d0d627386bb0e2e260a23c050cf52e2e23d014eafcea78a464b0ea4`. The agent had 1,800 seconds. Times include startup and teardown. Five runs timed out, three ended at the model’s request and two exhausted their step budget.

The free task sorts by height and the language task uses the instructed order. Adjacent centers must fall within the layout’s horizontal tolerance and rise by at least 5 mm. Both arms must return within their initial pose tolerances. There is no separate release or dwell test. A CPU success requires both `development_success` and `done`. Official `success` stays false.

## Failure analysis

Offline replay checked layout hashes, step counts, gripper readings and outcomes across 2,898 steps. No run achieved the three-block geometry. Only one ended with an aligned pair. In five runs, a block center finished more than 10 cm below its initial height. Replay data was used only for retrospective analysis.

Across eight runs, 61 tool responses mentioned wrist limits. The general inverse kinematics solver limits each increment but omits a final check against joint six’s ±3.14 radian range. The port rejects out-of-range targets. Responses can repeat previous errors, so the count does not measure unique rejections.

The agent called `run_code` 781 times and received 32 error responses. Visual grounding logged 86 timeouts. Two runs logged 31 attempts to write to closed connections. The driver retained these runs because the individual request errors did not invalidate the episodes. These factors may overlap.

## Reproduction

On Linux, follow the [asset instructions](README.md) and [V0 setup](../../../rsi/README.md) for DSH, model credentials and local SAM3. Preview one episode from `steward/` and remove `--dry-run` to execute it. Select indices 0–9 from the [CSV](results.csv), using a new directory and two adjacent free ports per run.

```sh
PYTHONPATH=src:rsi/src python benchmarks/robot_ports/robodojo/v0.py --assets /path/to/Assets --index 0 --port 27890 --out ./dojo-0 --dry-run
```

The launcher explicitly enables the CPU port’s `--settle-gripper`. After a substantial gripper target change, up to three extra actions let the opening settle. Each counts against the budget. Commands go to `commands.jsonl`. A gap above 4 mm with a close target only estimates contact. Check infrastructure flags in `driver.json` and the development verdict in `eval.json`.
