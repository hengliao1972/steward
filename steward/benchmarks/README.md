# Steward benchmark adapters

> Reference baseline scores for mainstream embodied models: [BASELINES.md](BASELINES.md) (interactive standalone HTML: [baselines.html](baselines.html)).

English | [中文](README.zh.md)

This is an optional, additive directory, organized like `steward/npu` and `steward/rsi`. It holds robot-port
adapters that let Steward drive public manipulation benchmarks:

| Benchmark | Robot | Simulator | Adapter |
|---|---|---|---|
| RoboCasa | PandaOmron (mobile base, Panda arm) | MuJoCo (robosuite) | [`robocasa/`](robocasa/) |
| SimplerEnv | Google robot (fixed base, 7-DoF arm) | SAPIEN 2 (ManiSkill2 real2sim) | [`simplerenv/`](simplerenv/) |
| CALVIN (env D) | Franka Panda (table-mounted) | PyBullet | [`robot_ports/`](robot_ports/) |
| LIBERO | MountedPanda | MuJoCo (robosuite) | [`robot_ports/`](robot_ports/) |
| LIBERO-Plus | MountedPanda | MuJoCo (robosuite) | [`robot_ports/`](robot_ports/) |
| LIBERO-PRO | MountedPanda | MuJoCo (robosuite) | [`robot_ports/`](robot_ports/) |
| VLABench | Franka | MuJoCo (dm_control) | [`robot_ports/`](robot_ports/) |
| ManiSkill2 0.5 | Franka Panda | SAPIEN 2 | [`robot_ports/`](robot_ports/) |
| ManiSkill3 | Franka Panda | SAPIEN 3 | [`robot_ports/`](robot_ports/) |
| MetaWorld v3 | Sawyer (mocap hand) | MuJoCo | [`robot_ports/`](robot_ports/) |
| RoboDojo | Dual ARX X5 | MuJoCo CPU development scenes and experimental Isaac Sim adapter | [Setup](robot_ports/robodojo/README.md) |
| RoboTwin 2.0 | ALOHA AgileX (dual-arm Piper) | SAPIEN 3 | [`robot_ports/`](robot_ports/) |
| ALOHA (gym-aloha) | ViperX 300s (dual-arm, port only) | MuJoCo (dm_control) | [`robot_ports/`](robot_ports/) |
| MolmoSpaces | Franka FR3 | MuJoCo | [`robot_ports/`](robot_ports/) |

Each adapter starts the benchmark's own environment and serves Steward's robot-port HTTP API (`/identity`,
`/sensors`, `/command`, ...) on top of it, and reports the benchmark's own success signal. Outside teams run
Steward against that port and judge the results themselves.

## What is and is not changed

- Steward's skills, perception, planner rules and prompts are not changed; scene-specific rules already in Steward
  stay as they are. One commit lets `steward ego --body` load a body generated from a benchmark robot's own model
  files (`steward/src/steward/ego`, `embodiments.py`). This directory adds the adapters (robot ports), their setup
  and run scripts, an optional renderer and data files.
- Benchmark settings are the official ones across all 13 adapters: official scenes, task configs, initial states /
  evaluation splits, camera resolutions, controllers, horizons and success checks. The adapters do not tune scenes,
  seeds, control rates or success checks.
- Benchmark robots with a Steward body (12 of the 13 benchmarks; only ALOHA VX300s remains port-only because Steward's
  generated-body loader supports single-arm `grid` and dual-arm AgileX `piper` bodies) are added the way Steward adds a
  body: a profile generated from the benchmark's own model files, registered beside the existing bodies and selected
  with `steward ego --body`. No body number is typed by hand. Each adapter README states which body id its port presents.

## Backend matrix

For all 13 adapters (RoboCasa, SimplerEnv, and the 11 ports in [`robot_ports/`](robot_ports/)), physics runs on the CPU
and a unified `STEWARD_BENCH_RENDERER` selector switches between four renderer modes (see
[`robot_ports/setup.md`](robot_ports/setup.md) and [`robot_ports/MEASURED.md`](robot_ports/MEASURED.md) for the full
13-benchmark matrix and 8-card NPU host layout):

- `native` (default): the benchmark's own renderer (MuJoCo EGL/OSMesa, SAPIEN 2/3 Vulkan/lavapipe, PyBullet). This is the setting comparable with official numbers.
- `npu_tex` (T2, NPU rendering acceleration operators): unlit textured clay + metric depth via `steward_npu.renderer_tex` (Ascend C `npu_ascriptor_t2`, vendored in `steward/npu`).
- `tex_lit` (T3, NPU rendering acceleration operators): lit Blinn-Phong + shadows + metric depth via self-contained PyTorch NPU rasterizers (`_sapien2_lit.py`, `sapien3_renderer.py`, `calvin_renderer.py`, and vendored `steward/npu/ascendsim/common/tex_lit` for MuJoCo ports).
- `module.path:factory_fn`: plugin hook for external lit or neural renderers without modifying any port.

Both `npu_tex` and `tex_lit` images differ from native renderers, so results taken with them are reported separately.

"NPU host" means the whole stack runs on an Ascend (aarch64) host; SAM 3 segmentation runs on the NPU there.

Each cell is a connection check (`run_smoke.sh`, brain-free) run on that kind of host; the adapter's `MEASURED.md`
holds the numbers and the evidence paths.

| Component | GPU host, native | CPU host, native | NPU host, `npu_tex` |
|---|---|---|---|
| RoboCasa | pass (EGL) | pass (OSMesa) | pass |
| SimplerEnv | pass (NVIDIA Vulkan) | pass (Mesa lavapipe) | pass |
| SAM 3 segmentation server | runs on the GPU | not supported by the server (`--device-type` accepts `cuda` or `npu` only) | runs on the NPU |

Software rendering on the CPU uses the same renderer code as the GPU path, but images can differ at driver
precision: RoboCasa native GPU vs CPU is PSNR 37-39 dB, SimplerEnv 68.8 dB. `npu_tex` images are unlit and
differ from native ones by design, so scores taken with it are reported separately.

## What stock Steward scores through these adapters

Steward's skills, perception and prompts as they are, driven through the RoboCasa and SimplerEnv adapters on the
benchmarks' official episodes (see [`robot_ports/MEASURED.md`](robot_ports/MEASURED.md) for the 11 ports in
`robot_ports/`). Success is the benchmark's own check, as the adapter reports it. The brain was `deepseek-flash` at low
reasoning effort; no episode was stopped by a model-call or wall-clock limit.

Steward's runtime keeps the simulator running while the model thinks and while it observes: before its first arm
command it stands still for a median of 96 control steps on SimplerEnv, more than the 80 steps an official
episode has. The adapters therefore offer two ways to count steps (`SX_STEP_COUNT`, `RC_STEP_COUNT`): `all`, the
official count, and `motion`, which counts only the steps in which the robot is commanded to move. Results under
`motion` are marked `official_comparable: false` and are not comparable with published numbers.

| Benchmark | Renderer | Step count | Episodes | Official success |
|---|---|---|---:|---:|
| SimplerEnv `coke_h` | native | `all`, 80 steps (official) | 7 | 0/7 |
| SimplerEnv `coke_h` | native | `motion`, 80 steps | 19 | 11/19 |
| SimplerEnv `coke_h` | `npu_tex` | `motion`, 80 steps | 8 | 3/8 |
| RoboCasa target50 | native, 256x256 | `motion`, official horizon | 8 | 0/8 |

Episodes: SimplerEnv's official `coke_h` indices 0-17 and 19 (`motion`, native), 0-7 (`npu_tex`), and 0, 7, 22,
39, 57, 64, 79 (`all`). RoboCasa: `--split target --seed 0`, eight target50 tasks: CloseFridge,
CloseToasterOvenDoor, OpenCabinet, OpenDrawer, PickPlaceCounterToCabinet, PickPlaceSinkToCounter, TurnOnMicrowave,
TurnOnSinkFaucet.

What stopped the RoboCasa episodes, from their logs: Steward's `open` skill accepts drawers only; its navigation
treats the robot as a circle of about 0.5 m radius, and RoboCasa starts the robot closer than that to the counter,
so in OpenCabinet it found no path even to the pose the robot stood at; SAM 3 scores the less common object names low
on these renders ("measuring cup" 0.13 at 128x128, 0.16 at 256x256). No pick succeeded.

### Positive controls (no brain, no Steward skill)

Each adapter has a scripted check that reads the target's true position from the simulator and drives the robot
through the port's own `command` / clock calls, scored by the official check with the official step count. They
show what the adapter can do independently of Steward.

| Benchmark | Script | Episodes | Official success |
|---|---|---:|---:|
| SimplerEnv `coke_h` | `simplerenv/scripted_pick_check.py` | 19 | 8/19 (8/8 on the cans within the script's straight-down reach) |
| RoboCasa `TurnOnMicrowave` | `robocasa/scripted_press_check.py` | 6 (seeds 0-5, 4 layouts) | 6/6 at step 202 of 450 |

## The cameras each adapter serves

Each adapter serves the benchmark's own cameras, unchanged, as RGB and depth. One episode per benchmark,
with the native renderer and with `STEWARD_BENCH_RENDERER=npu_tex` side by side:

| Benchmark | Episode in the figure | Official cameras | Image size |
|---|---|---|---|
| RoboCasa | `PickPlaceCounterToCabinet`, split target, seed 0 | `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` | 128x128 |
| SimplerEnv | pick coke can (`coke_h`), episode 0 | `overhead_camera` | 640x512 |

![RoboCasa official cameras, native and npu_tex](figures/robocasa_official_cameras_native_vs_npu_tex.png)

![SimplerEnv official camera, native and npu_tex](figures/simplerenv_official_cameras_native_vs_npu_tex.png)

Depth is valid on 100 % of pixels for every camera on both renderers, and the per-camera depth ranges agree
between the two to within 1-5 mm. The RoboCasa panels are one realized episode, recorded once and rebuilt for
the second renderer with the port's `--replay`.

All 13 benchmarks on one NPU host, first official camera of the first frame of the connection check (`run_smoke.sh`),
with the native renderer and the two NPU rendering acceleration operators, T2 (`npu_tex`) and T3 (`tex_lit`). The
MetaWorld T2/T3 panels have no sky behind the scene, which the native renderer draws grey.

![13 benchmarks, native, T2 and T3](figures/benchmarks_native_t2_t3.jpg)

## Setup per backend

Common to every host:

1. Install Steward (`steward/`, Python) as described in the top-level Steward documentation.
2. Install the benchmark following its adapter's `README.md` (pinned versions of the benchmark and its assets).
3. Start a SAM 3 segmentation server (below) and point Steward at it.

### SAM 3 segmentation server

Steward's segmenter (`steward/config/segmentation.toml`, `service = "sam3"`) calls the `sam3` entry of
`steward/config/perception-services.toml`. The server code is part of this repository:
`steward/npu/src/steward_npu/perception/sam3_api_srv.py`, documented in [`steward/npu/README.md`](../npu/README.md)
("Start perception"). It needs the pinned official SAM 3 commit with the four-file compatibility patch
(`steward/npu/dependencies/`) and a locally provisioned `sam3.pt` checkpoint (not bundled).

To use a local server, run it and replace the `urls` list of `[services.sam3]` in
`steward/config/perception-services.toml` with its address, for example `urls = ["http://127.0.0.1:18230"]`.
There is no environment variable for this; the file is the only switch.

- GPU host: `python -m steward_npu.perception.sam3_api_srv --device-type cuda --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
- NPU host: set `ASCEND_RT_VISIBLE_DEVICES` to the card to use, then
  `python -m steward_npu.perception.sam3_api_srv --device-type npu --devices 0 --ckpt /path/to/sam3.pt --host 127.0.0.1 --port 18230`
  (optional NPU flags are listed in `steward/npu/README.md`). Requires CANN, `torch` and `torch_npu` matching the host.
- CPU host: the server has no CPU device type. Run the server on a GPU or NPU host reachable over the network, or use
  the remote service already listed in `perception-services.toml`.

### Rendering per host

| Host | RoboCasa (MuJoCo) | SimplerEnv (SAPIEN 2) |
|---|---|---|
| GPU | `MUJOCO_GL=egl` | NVIDIA Vulkan driver |
| CPU | `MUJOCO_GL=osmesa` (software OpenGL) | Mesa lavapipe (software Vulkan) |
| NPU host | as CPU, or `STEWARD_BENCH_RENDERER=npu_tex` on the NPU | as CPU, or `STEWARD_BENCH_RENDERER=npu_tex` on the NPU |

The exact variables each adapter reads are listed in its own README.

## Plugging in a renderer

Each adapter renders its camera images through one switch, `STEWARD_BENCH_RENDERER`:

- unset: the benchmark's native renderer;
- `npu_tex`: the NPU renderer in this repository;
- `module:factory`: any other renderer. The adapter imports `module`, calls `factory(port)` and then asks the returned
  object for `render(camera_name, width, height) -> (rgb, depth)`: RGB `uint8` `H x W x 3` and depth `float` `H x W`
  in metres along the optical axis, first row at the top, same camera names, intrinsics and resolution as the native
  camera. The exact objects each adapter passes are listed in its `RENDERER_INTERFACE.md`.

A plugged-in renderer changes the images Steward sees; report its results separately from native-renderer results.
