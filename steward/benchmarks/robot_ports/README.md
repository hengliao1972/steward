# Steward robot ports

English | [中文](README.zh.md)

Each port starts one official episode of its benchmark and serves Steward's robot-port HTTP API (`/identity`, `/sensors`, `/sensors/kinematics`, `/sensors/rgbd`, `/command`, `/clock/wait`, ...) on top of it. Scene, robot, physics, controller, cameras, tasks and success check are the benchmark's.

| Benchmark | Port | Body (`steward ego --body`) | Episode | Observation (official) | Action (official) |
|---|---|---|---|---|---|
| CALVIN (env D) | `calvin_port.py` | `calvin-panda` | `--jobs jobs.json --job <task>__r<k>` (`task_D_D` validation start states) | `static` 200x200 | absolute TCP pose + gripper (`robot.apply_action`), official per-step limits |
| LIBERO | `libero_port.py` | `libero-mounted-panda` (`libero-mounted-panda-floor` for `libero_object`) | `--suite --task-id --init` (official init states) | `agentview`, `robot0_eye_in_hand` 128x128 | `OSC_POSE` delta + gripper |
| LIBERO-Plus | `libero_plus_port.py` | `libero-mounted-panda` (`libero-mounted-panda-floor` for floor arenas) | `--suite --task-id --init` (official perturbation tasks & init states) | `agentview`, `robot0_eye_in_hand` 128x128 | `OSC_POSE` delta + gripper |
| LIBERO-PRO | `libero_pro_port.py` | `libero-mounted-panda` (`libero-mounted-panda-floor` for floor arenas) | `--suite --task-id --init` (`*_lan`, `*_object`, `*_swap`, `*_task`, `libero_pro`) | `agentview`, `robot0_eye_in_hand` 128x128 | `OSC_POSE` delta + gripper |
| VLABench | `vlabench_port.py` | `vlabench-franka` | `--track --task --episode` (evaluation track JSON) | `forward`, `left` 480x480 | grip-site pose through evaluator IK (`get_qpos_from_ee_pos`) to joint targets, finger targets |
| ManiSkill2 0.5 | `maniskill2_port.py` | `maniskill2-panda` | `--env LiftCube-v0\|StackCube-v0 --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + gripper |
| ManiSkill3 | `maniskill3_port.py` | `maniskill3-panda` | `--env PickCube-v1\|... --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + gripper |
| MetaWorld v3 | `metaworld_port.py` | `metaworld-sawyer` | `--task <name>-v3 --variant` | `corner`, `gripperPOV` 480x480 | mocap xyz delta + gripper |
| RoboTwin 2.0 | `robotwin_port.py` | `robotwin-aloha-agilex` | `--task <name> --key <k>` (official accepted seed `k`) | `head_camera`, `left_camera`, `right_camera` 320x240 | 14-DoF dual-arm `take_action(qpos)` (direct joint + gripper, no `planar_bridge.py`) |
| ALOHA (gym-aloha) | `aloha_port.py` | port only (`aloha-vx300s`)* | `--task transfer_cube\|insertion --seed` | `top` 640x480 | 14-DoF dual-arm joint + gripper targets (direct, no `planar_bridge.py`) |
| MolmoSpaces | `molmospaces_port.py` | `molmospaces-franka` | `--bench-dir <dir> --episode <k>` (official JSON benchmark) | official episode cameras (5 cameras, 624x352 in bench-v1) | 7-DoF Franka `joint_position` + gripper ctrl 0..255 (planar bridge via `planar_bridge.py`, or direct `joints`/`tcp`/`gripper`/`action`) |

\* ALOHA serves dual-arm ViperX 300s (`vx300s`) joints directly over the robot-port API. No generated Steward body profile is shipped for it yet because `steward/src/steward/assets/generated.py` and `steward/src/steward/ego/bodies.py` currently support single-arm `grid` bodies and dual-arm AgileX `piper` bodies only.

Success is the benchmark's own check after every step, written to `$STEWARD_EVAL_FD` (or `<out>/eval.json`), never to the robot port.

## Running

Start one of the nine single-arm ports through `planar_bridge.py`, then point Steward at it:

```sh
cd steward/benchmarks/robot_ports
STEWARD_BODY=calvin-panda STEWARD_PROFILE_PATH=../../embodiments/generated/calvin-panda.yaml \
  python planar_bridge.py calvin_port --jobs jobs.json --job lift_red_block_table__r00 --port 20951 --out run1
steward ego --body calvin-panda --robot-url http://127.0.0.1:20951 ...
```

Start a direct joint/gripper port (without `planar_bridge.py`):

```sh
cd steward/benchmarks/robot_ports
RT_ROBOTWIN_ROOT=/path/to/RoboTwin \
  python robotwin_port.py --task place_empty_cup --key 0 --port 20971 --out run_rt
steward ego --body robotwin-aloha-agilex --robot-url http://127.0.0.1:20971 ...

python aloha_port.py --task transfer_cube --seed 0 --port 21201 --out run_aloha

MLSPACES_ASSETS_DIR=/path/to/assets NLTK_DATA=/path/to/nltk_data \
  python molmospaces_port.py --bench-dir /path/to/json_benchmark --episode 0 --port 21890 --out run_ms
```

`run_smoke.sh BENCH [port args]` is a brain-free connection check for all 11 ports (identity, cameras, encoders, RGB-D frames, idle `/clock/wait` burning 0 benchmark steps, one arm command, a refused base translation with HTTP 400, and the evaluator record). `setup.md` lists the environment of each benchmark.

## Planar bridge

`planar_bridge.py` wraps the nine fixed-root single-arm ports and adds what Steward's Ego Runtime expects from a fixed-root generated body:

- Commands in planar terms (`lift`, `reach`, `wrist_yaw`, `wrist_roll`, `wrist_pitch`, and a heading-only `base` that turns the arm's plane about the profile's pivot) become the port's TCP pose command; wrist angle 0 is the tool pointing straight down. A base translation is refused with HTTP 400.
- Each planar command merges onto live virtual joints so an unreachable axis does not poison later commands; pure-base turns hold the turn-start planar pose across ramp ticks and report actual TCP/wrist heading progress in odometry.
- Finger-encoder holding state is derived from the benchmark's own finger joint encoders (commanded closed, fingers settled, remaining jaw gap above 4 mm) without touching simulator ground truth.
- Clock: the benchmark steps only while the robot moves (arm closing in on its commanded pose, gripper settling). While it stands still, `/clock/wait` does not step the benchmark and only Steward's clock advances. Every benchmark step counts against the official horizon; time spent observing and deciding does not.
- Each evaluator record is also sent to `$STEWARD_EVAL_FD` as one JSON line with `lang` and `success_ever`. Setting `STEWARD_BRIDGE_TRACE=1` writes per-command/wait traces to `<out>/cmd_trace.jsonl`.

## Bodies

The profiles in `steward/embodiments/generated/` are generated from each benchmark's own robot model files by `steward/tools/embodiment_from_model.py`; `generated.sources` records every file read and its sha256. The cameras are listed at the official observation size (`tools/camera_size.py`). Two profiles are narrowed by measurement:

- `calvin-panda`: CALVIN's own IK holds a lower ceiling than the URDF allows (at reach 0.35 m it holds lift 0.70 m, not 0.85 m). `tools/calvin_reach_probe.py` commands tool-down cells through the CALVIN port and `tools/mask_envelope.py` drops the envelope cells above the highest held lift at each reach (`arms[0].envelope.measured`).
- `metaworld-sawyer`: MetaWorld moves the hand by translation only (mocap). `tools/metaworld_planar_profile.py` gives the planar arm a pivot at the centre of the hand's box, a reach out to the largest circle inside the box, the box's lifts, and wrist angles 0 only; the root body and the cameras on it move with the pivot (the root sits at `-pivot` in the pivot frame).

`MEASURED.md` lists what the smoke checks and episodes with Steward reported.
