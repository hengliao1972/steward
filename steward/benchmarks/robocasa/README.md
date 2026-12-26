# Steward on RoboCasa

English | [中文](README.zh.md)

`robocasa_port.py` serves Steward's HTTP robot port on one official RoboCasa episode. It translates robot commands and observations. RoboCasa supplies the scene, robot, physics, controller, cameras, tasks, seeds and success check.

| Port endpoint | Benchmark side |
|---|---|
| `/identity` | the real robot: generated profile `robocasa-panda-omron` of RoboCasa's PandaOmron |
| `/sensors`, `/sensors/rgbd`, `/camera/rgb` | the official observation: `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` at `create_env`'s size (128x128), RGB and depth; depth is enabled through the official flag (`create_env(..., camera_depths=True)`) on the official cameras; nothing else changes |
| `/sensors/kinematics` | joint encoders and the official cameras' poses relative to the reference camera `robot0_agentview_left` (the profile's first camera), OpenCV axes |
| `/command` | RoboCasa's 12-D action (OSC delta pose, gripper, base velocity, torso, base mode), one `env.step` per control period (20 Hz); commands with no translation get HTTP 400 |
| `/clock/wait` | whole `env.step` calls; HTTP 409 at the official episode end: the horizon `get_task_horizon(task)` or the first success (`robocasa/utils/eval_utils.py`) |
| evaluator channel | `env._check_success()` after every step; episode success = success at a step within the horizon. Goes to `$STEWARD_EVAL_FD`, else `<out>/eval.json`, never to the robot port |

`../ADAPTER_AUDIT.md` lists each translation and the Steward-side gaps.

## Episodes

If a PandaOmron task finishes positioning fixtures and returns no observation from `reset()`, the port refreshes the sensors from the resulting simulation state. This captures the initial frame without another reset or a control step.

In every RSI v11 PandaOmron benchmark episode, the first success freezes the official `steps`, `success_step` and `sim_t` in `eval.json`. The port keeps the gripper command and sends zero arm and base deltas for 0.25 to 2 simulated seconds. It returns after three consecutive control intervals in which each body moves at most 1 mm and rotates at most 0.5 degrees. This requires no model calls or task-specific state. Reaching the time limit sets `settling_complete=false` and preserves the score. Invalid measurements abort export.

In a saved episode, `metadata.json` records the scored count in `evaluator_steps`, the additional count in `settling_steps` and their sum in `steps`. In `trajectory.npz`, `settling` marks the additional frames. Each row in `settling_motion` records the maximum translation in metres and rotation in radians during one additional interval. Use `action[:evaluator_steps]` to select only scored controls.

Official evaluation set: `--split target` with the target50 tasks (`TARGET_TASKS` in
`robocasa/utils/dataset_registry.py`: atomic_seen, composite_seen, composite_unseen). RoboCasa reports 50 sampled
scenarios per task and fixes no seeds; use `--seed 0..49`.

The same `--seed` can give different object placements in different processes (`MEASURED.md`). For runs that must
be compared, build each episode once and rebuild it everywhere with `--replay <run dir>`: every run writes the
realized episode the way RoboCasa's datasets store it (`ep_meta.json`, `model.xml`, `state0.npy`), and `--replay`
restores it with the steps of RoboCasa's `playback_dataset.reset_to`. An episode recorded on aarch64 and replayed on
x86_64 starts from a bit-identical state.

### Note to RoboCasa (upstream fix)

`robocasa/models/fixtures/counter.py:813` de-duplicates counter-top geoms with `valid_geoms = list(set(valid_geoms))`.
The elements are `xml.etree.ElementTree.Element` objects, hashed by identity (memory address), so the order of the
list, and with it the counter region the object sampler draws from, changes from process to process even with a
fixed `seed` and `PYTHONHASHSEED`. An order-preserving de-duplication fixes it:

```python
valid_geoms = list(dict.fromkeys(valid_geoms))
```

With this one-line change (applied to a copy, loaded in place of the installed module), `PickPlaceCounterToSink`
seed 0 gave the same placement in 12 of 12 processes on aarch64 and x86_64; without it, 4 of 12 differed.

## Run

```sh
MUJOCO_GL=egl python robocasa_port.py --task PickPlaceCounterToCabinet --split target --seed 0 --port 20941 --out runs/pp0
```

Then start Steward with the body `robocasa-panda-omron` against `http://127.0.0.1:20941`. For parallel runs, pass `--port 0` and use the address in the startup log.

| Variable | Default | Meaning |
|---|---|---|
| `STEWARD_BODY` | `robocasa-panda-omron` | profile id |
| `STEWARD_PROFILE_DIR` | found above this file | directory with `<id>.yaml` |
| `STEWARD_BENCH_RENDERER` | `native` | `native` or `npu_tex` |
| `STEWARD_EVAL_FD` | unset | evaluator pipe; unset writes `<out>/eval.json` |
| `RC_FRAME_DT` | `0.25` | sim seconds between evaluation frames (official cameras) in `<out>/frames`; `0` off |
| `RC_STEP_COUNT` | `all` | `all`: every `env.step` counts against the horizon, as in RoboCasa's rollout. `motion`: only the steps in which the robot is commanded to move count (Steward's runtime keeps the simulator running while the model thinks); results under it are marked `official_comparable: false` |
| `RC_CAMERA_SIZE` | unset (128) | square image size passed to `create_env` (`camera_widths`, `camera_heights`); the record states it |
| `MUJOCO_GL` | `egl` in `run_smoke.sh` | `egl` (GPU) or `osmesa` (CPU, NPU host) |

## Backends

| Host | Renderer |
|---|---|
| NVIDIA GPU | native MuJoCo, EGL |
| CPU only (x86_64, aarch64) | native MuJoCo, OSMesa |
| NPU host | native MuJoCo on the host CPU, or `STEWARD_BENCH_RENDERER=npu_tex` on the NPU |

`npu_tex` replaces only the pixels: the repository's own NPU renderer (`steward_npu.renderer_tex`, a
`mujoco.Renderer` drop-in) draws the model's own official
cameras (unlit, textured, with depth) from the live `MjModel`/`MjData`; robosuite's offscreen renderer is then not
created. Its images differ from native ones, so its scores are not official-comparable. The renderer project measured
a RoboCasa episode with it on one NPU at 84.47 s (fixed-action replay, whole episode, fresh process).
`RENDERER_INTERFACE.md` lists the calls the port makes into it.

## Smoke test

`./run_smoke.sh`: start the port, check `/identity`, read every official camera (RGB + depth), send one arm, one
wrist-pitch and one base command through the official action, check each moved, close the gripper on nothing and check
`holding` is false, check that an untranslatable command gets HTTP 400.
Installation: `setup.md`.
