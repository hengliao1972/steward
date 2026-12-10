# Measured

Host: aarch64, CPU physics and native CPU rendering for every benchmark (MuJoCo through OSMesa, PyBullet, SAPIEN 2/3 through Mesa lavapipe). Observation sizes are the official ones listed in `README.md`.

## Connection check (`run_smoke.sh`, brain-free, 11/11 passing)

All 11 ports pass the brain-free smoke check: `/identity` matches the declared body, official cameras return valid RGB-D frames at official resolution, an idle `/clock/wait` burns 0 benchmark steps, one arm command moves the arm, a base translation returns HTTP 400, and the evaluator record (`eval.json`) is populated.

| Benchmark | Episode | Body | Cameras (official size) | Idle steps | Arm command (before -> after) | Base translation | Eval record | Result |
|---|---|---|---|---:|---|---|---|---|
| CALVIN | `lift_red_block_table__r00` | `calvin-panda` | `static` (200x200) | 0 | lift +0.05 m: `0.3313 -> 0.3809` (14 steps) | HTTP 400 | yes | pass |
| LIBERO | `libero_spatial` task 0 init 0 | `libero-mounted-panda` | `agentview`, `robot0_eye_in_hand` (128x128) | 0 | lift +0.05 m: `0.2623 -> 0.3079` (7 steps) | HTTP 400 | yes | pass |
| LIBERO-Plus | `libero_spatial` task 0 init 0 | `libero-mounted-panda` | `agentview`, `robot0_eye_in_hand` (128x128) | 0 | lift +0.05 m: `0.2623 -> 0.3079` (7 steps) | HTTP 400 | yes | pass |
| LIBERO-PRO | `libero_spatial_swap` task 0 init 0 | `libero-mounted-panda` | `agentview`, `robot0_eye_in_hand` (128x128) | 0 | lift +0.05 m: `0.2613 -> 0.3066` (7 steps) | HTTP 400 | yes | pass |
| VLABench | `select_toy` episode 0 | `vlabench-franka` | `forward`, `left` (480x480) | 0 | lift +0.05 m: `0.4319 -> 0.4783` (4 steps) | HTTP 400 | yes | pass |
| ManiSkill2 0.5 | `LiftCube-v0` seed 0 | `maniskill2-panda` | `base_camera` (128x128) | 0 | lift +0.05 m: `0.1689 -> 0.2176` (5 steps) | HTTP 400 | yes | pass |
| ManiSkill3 | `PickCube-v1` seed 0 | `maniskill3-panda` | `base_camera` (128x128) | 0 | lift +0.05 m: `0.1822 -> 0.2322` (28 steps) | HTTP 400 | yes | pass |
| MetaWorld v3 | `bin-picking-v3` variant 0 | `metaworld-sawyer` | `corner`, `gripperPOV` (480x480) | 0 | lift +0.05 m: `0.1501 -> 0.2012` (54 steps) | HTTP 400 | yes | pass |
| RoboTwin 2.0 | `place_empty_cup` key 0 | `robotwin-aloha-agilex` | `head_camera`, `left_camera`, `right_camera` (320x240) | 0 | `L_joint1` +0.15 rad (1 `take_action`) | HTTP 400 | yes | pass |
| ALOHA | `transfer_cube` seed 0 | `aloha-vx300s` (port only) | `top` (640x480) | 0 | `vx300s_right/waist` +0.15 rad: `0.0000 -> 0.1591` (16 steps) | HTTP 400 | yes | pass |
| MolmoSpaces | `FrankaPickHardBench` ep 10 (`"pick up the bowl."`) | `molmospaces-franka` | 5 official cameras (624x352) | 0 | `robot_0/fr3_joint1`: `-0.0485 -> 0.0957` (5 steps); gripper `0.9958 -> 0.0` | HTTP 400 (`base`/`lift`/`bad_joint`) | yes (`eval.json` + `$STEWARD_EVAL_FD`) | pass |

## NPU rendering acceleration operators T2 (`npu_tex`) and T3 (`tex_lit`): verification (13/13)

All 13 adapters (RoboCasa, SimplerEnv, and all 11 ports here) render live frames on an Ascend NPU host across all three modes (`native`, `npu_tex`, `tex_lit`) plus the `module:factory` plugin hook without external `ASCENDSIM_COMMON_LIB` overrides:

| Benchmark | Camera (official size) | `npu_tex` (T2) vs native PSNR | `tex_lit` (T3) vs native PSNR | T3 vs native depth MAE |
|---|---|---:|---:|---:|
| SimplerEnv | `overhead_camera` (640x512) | 28.56 dB | 57.96 dB | 2.286 mm |
| ManiSkill2 0.5 | `base_camera` (128x128) | 25.98 dB | 50.97 dB | 0.013 mm |
| RoboTwin 2.0 | `head_camera` (320x240) | 17.34 dB | 36.01 dB | 0.000 mm |
| ALOHA | `top` (640x480) | 19.07 dB | 35.79 dB | 0.683 mm |
| VLABench | `forward` (480x480) | 19.23 dB | 31.65 dB | 4.374 mm |
| LIBERO-Plus | `agentview` (128x128) | 22.13 dB | 29.90 dB | 8.137 mm |
| LIBERO | `agentview` (128x128) | 20.50 dB | 28.78 dB | 8.001 mm |
| LIBERO-PRO | `agentview` (128x128) | 20.38 dB | 28.60 dB | 6.532 mm |
| RoboCasa | `robot0_agentview_left` (256x256) | 12.80 dB | 26.03 dB | 11.357 mm |
| CALVIN | `static` (200x200) | 19.90 dB | 19.33 dB | 11.464 mm |
| MolmoSpaces | `droid_shoulder_light_randomization` (624x352) | 18.46 dB | 18.62 dB | 0.015 mm |
| ManiSkill3 | `base_camera` (128x128) | 20.13 dB | 18.03 dB | 0.490 mm |
| MetaWorld v3 | `corner` (480x480) | 9.72 dB | 10.23 dB (fg 32.44 dB; `gripperPOV` 34.70 dB) | 0.009 mm |

## Verification with unmodified Steward Ego after `planar_bridge.py` fixes

Four protocol-translation bugs in `planar_bridge.py` were fixed without changing Steward's skills, perception, or planner: merging planar updates onto live virtual joints so an unreachable axis does not poison later commands, holding the turn-start planar pose across pure-base ramp ticks, reporting actual TCP/wrist heading progress in odometry during turns, and deriving `gripper.holding` from settled official finger encoders.

Brain-free skill verification with unmodified Steward Ego (`ego_observe` -> `ego_predict` -> `skill_run`):

- **VLABench `select_toy` episode 0**: `pick` succeeded on the first probe in 60 steps (`holding e:4`); `place` onto the target box (`e:3`) predicted feasible (`risk 0.1`), then stopped during lowering with `joint lift did not reach 0.094 (at 0.107)` because physical contact stopped the arm 1.3 cm above the setpoint (`skills.py` `joint_tol = 0.01 m`).
- **CALVIN `lift_red_block_table__r00`**: reach unblocked from `0.334 m` to `0.619–0.636 m` (of commanded `0.651 m`); `pick` ran through 7 grasp probes before missing without hitting the prior reach-poisoning stall.

## Earlier full-brain baseline episodes with Steward

Steward from this branch (`steward ego --body <id>`) with its Ego Harness on a DeepSeek model (`effort low`), at most 12 or 30 model calls and 600 or 1200 s per episode, one official episode per run (recorded before the `planar_bridge.py` translation fixes above):

| Benchmark | Episodes | Successes | Where the episodes ended |
|---|---:|---:|---|
| CALVIN | 12 | 0 | `pick` stopped before its approach pose (reach held at `0.333-0.336 m` of commanded `0.366 m`; earlier runs asked for lift `0.85 m`, above CALVIN's measured ceiling) |
| LIBERO | 10 | 0 | `pick` asked for lifts below the table (`0.003 m`, `0.051 m`) due to `z = 0` floor-snapping on tabletop `robot0_base`; in other episodes no object was perceived at 128x128 |
| VLABench | 10 | 0 | `pick` asked for reach `0.360 m` while prior bridge state held `0.227-0.228 m`; playing cards were not perceived |
| ManiSkill2 | 7 | 0 | no object candidate at 128x128; no arm motion in 6 episodes |
| MetaWorld | 1 | 0 | the cube was perceived (`green_cube`); the call budget ended before a skill ran |

## Remaining upstream Steward blockers observed across these ports

- `MotionPolicyConfig.approach_floor = 0.85 m` (`motion_policy.py`) enters `max(...)` with the body's own working and stow lifts wherever the arm approaches, unfurls or works; `bodies._fixed_root_motion` lowers `working_lift` and `stow_lift` for a fixed-root grid body but not `approach_floor`, so the arm is still sent above its envelope ceiling (CALVIN holds about 0.70 m).
- `skills.py` place lowering requires `lift` within `joint_tol = 0.01 m`, failing when surface/container contact stops the arm slightly above setpoint.
- `esim.py` `z = 0` floor-snapping on tabletop robots (`robot0_base` on LIBERO).
- Low perception recall at official 128x128 resolution (ManiSkill2, LIBERO).
- TypeScript client tools (`ego_camera_calibration`, `ego_gripper_pose`, camera capture) hardcode `head_camera` (`sensor-packet.ts`, `camera-capture.ts`), failing on bodies that keep benchmark camera names.
- `segmenter.py` does not cap per-request prompt count at 32 for SAM 3.1 on multi-camera bodies (e.g., 3-camera RoboTwin returning HTTP 422).
- `generated.py` / `bodies.py` support single-arm `grid` and dual-arm AgileX `piper` bodies only, leaving ALOHA VX300s port-only.
