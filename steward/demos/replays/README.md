# Offline Steward Console Replay (10-Benchmark HQ Passing Demos)

Inspect all 10 passing pure-`deepseek-flash` benchmark episodes (595 frames total, complete-ending captures) offline in Steward's unmodified `src/steward/world/console.html` with a single command — no live simulator, GPU/NPU, or API key required.

## Quick Start

From the `steward/` directory:

```bash
python3 tools/replay_console.py --port 8765
```

Then open [http://127.0.0.1:8765/console](http://127.0.0.1:8765/console) in your browser.

Use the top scenario dropdown to switch across all 10 benchmarks, adjust playback speed (`0.5×`–`max`), pause/resume, reset, inspect Ego State 3D bounding boxes, camera feeds, and step-by-step reasoning traces.

### CLI Options

- `--host`: Bind host (default: `127.0.0.1`)
- `--port`: Bind port (default: `8765`)
- `--replays-dir`: Path to replay bundles directory containing `manifest.json` (default: `steward/demos/replays`)
- `--console-html`: Path to unmodified `console.html` (default: `steward/src/steward/world/console.html`)
- `--speed`: Initial playback speed multiplier, positive float or `max` (default: `1.0`)

## Included Passing Episodes (10 / 10 PASS · 595 Frames)

| # | Key | Benchmark | Engine / Body | Model | Task Goal | Calls | Frames | Sim Time | Checks |
|---:|---|---|---|---|---|---:|---:|---:|---:|
| 1 | `steward_bot` | Steward-Bot (Home) | MuJoCo / `steward-bot` | `deepseek-flash` | 从抽屉取出红碗 | 16 | 25 | 12.65s | 6/6 |
| 2 | `metaworld` | MetaWorld (`bin-picking-v3`) | MuJoCo 3.3.2 / `metaworld-sawyer` | `deepseek-flash` | pick up the green cube and place it in the blue bin | 9 | 21 | 2.80s | 1/1 |
| 3 | `robocasa` | RoboCasa (`OpenDrawer`) | MuJoCo 3.x / `robocasa-panda-omron` | `deepseek-flash` | Open the left drawer. | 17 | 158 | 16.15s | 1/1 |
| 4 | `calvin` | CALVIN (`lift_red_block_table`) | PyBullet / `calvin-panda` | `deepseek-flash` | grasp and lift the red block | 9 | 13 | 1.17s | 1/1 |
| 5 | `simplerenv` | SimplerEnv (`Pick Coke Can`) | SAPIEN 2.2.2 / `simplerenv-google-robot` | `deepseek-flash` | pick coke can | 12 | 29 | 9.33s | 1/1 |
| 6 | `libero_spatial` | LIBERO-Spatial | MuJoCo 2.3.7 / `libero-mounted-panda` | `deepseek-flash` | pick up the black bowl between the plate and the ramekin and place it on the plate | 12 | 96 | 8.35s | 1/1 |
| 7 | `libero_pro` | LIBERO-PRO (Object) | MuJoCo 2.3.7 / `libero-mounted-panda` | `deepseek-flash` | Pick the cream cheese and place it in the basket | 9 | 88 | 7.42s | 1/1 |
| 8 | `libero_plus` | LIBERO-Plus (Object) | MuJoCo 2.3.7 / `libero-mounted-panda` | `deepseek-flash` | pick the alphabet soup and place it in the basket | 10 | 92 | 7.72s | 1/1 |
| 9 | `vlabench` | VLABench (`select_toy`) | MuJoCo 3.2.2 / `vlabench-franka` | `deepseek-flash` | Put the ironman into the giftbox_seen | 17 | 56 | 7.50s | 1/1 |
| 10 | `maniskill3` | ManiSkill3 (`StackCube`) | SAPIEN 3.0.3 / `maniskill3-panda` | `deepseek-flash` | pick up the red cube and stack it on the green cube | 12 | 17 | 1.60s | 1/1 |
