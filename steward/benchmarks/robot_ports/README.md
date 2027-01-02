# Steward robot ports

English | [中文](README.zh.md)

Each port starts one official episode of its benchmark and serves Steward's robot-port HTTP API (`/identity`, `/sensors`, `/sensors/kinematics`, `/sensors/rgbd`, `/command`, `/clock/wait`, ...) on top of it. Scene, robot, physics, controller, cameras, tasks and success check are the benchmark's.

| Benchmark | Port | Body (`steward ego --body`) | Episode | Observation (official) | Action (official) |
|---|---|---|---|---|---|
| CALVIN (env D) | `calvin_port.py` | `calvin-panda` | `--jobs jobs.json --job <task>__r<k>` (`task_D_D` validation start states) | `static` 200x200 | absolute TCP pose + gripper (`robot.apply_action`), official per-step limits |
| LIBERO | `libero_port.py` | `libero-mounted-panda` (`libero-mounted-panda-floor` for `libero_object`) | `--suite --task-id --init` (official init states) | `agentview`, `robot0_eye_in_hand` 640x480 | `OSC_POSE` delta + gripper |
| LIBERO-Plus | `libero_plus_port.py` | `libero-mounted-panda` (floor, living room and study use arena-specific mounts) | `--suite --task-id --init` (official perturbation tasks & init states) | `agentview`, `robot0_eye_in_hand` 640x480 (Sensor Noise 128x128) | `OSC_POSE` delta + gripper |
| LIBERO-PRO | `libero_pro_port.py` | `libero-mounted-panda` (floor, living room and study use arena-specific mounts) | `--suite --task-id --init` (`*_lan`, `*_object`, `*_swap`, `*_task`, `libero_pro`) | `agentview`, `robot0_eye_in_hand` 640x480 | `OSC_POSE` delta + gripper |
| VLABench | `vlabench_port.py` | `vlabench-franka` | `--track --task --episode` (evaluation track JSON) | `forward`, `left` 480x480 | grip-site pose through evaluator IK (`get_qpos_from_ee_pos`) to joint targets, finger targets |
| ManiSkill2 0.5 | `maniskill2_port.py` | `maniskill2-panda` | `--env LiftCube-v0\|StackCube-v0 --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + gripper |
| ManiSkill3 | `maniskill3_port.py` | `maniskill3-panda` | `--env PickCube-v1\|... --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + gripper |
| MetaWorld v3 | `metaworld_port.py` | `metaworld-sawyer` | `--task <name>-v3 --variant` | `corner`, `gripperPOV` 480x480 | mocap xyz delta + gripper |
| RoboTwin 2.0 | `robotwin_port.py` | `robotwin-aloha-agilex` | `--task <name> --key <k>` (official accepted seed `k`) | `head_camera`, `left_camera`, `right_camera` 320x240 | 14-DoF dual-arm `take_action(qpos)` (direct joint + gripper, no `planar_bridge.py`) |
| ALOHA (gym-aloha) | `aloha_port.py` | port only (`aloha-vx300s`)* | `--task transfer_cube\|insertion --seed` | `top` 640x480 | 14-DoF dual-arm joint + gripper targets (direct, no `planar_bridge.py`) |
| MolmoSpaces | `molmospaces_port.py` | `molmospaces-franka` | `--bench-dir <dir> --episode <k>` (official JSON benchmark) | official episode cameras (5 cameras, 624x352 in bench-v1) | 7-DoF Franka `joint_position` + gripper ctrl 0..255 (planar bridge via `planar_bridge.py`, or direct `joints`/`tcp`/`gripper`/`action`) |

\* ALOHA serves dual-arm ViperX 300s (`vx300s`) joints directly over the robot-port API. No generated Steward body profile is shipped for it yet because `steward/src/steward/assets/generated.py` and `steward/src/steward/ego/bodies.py` currently support single-arm `grid` bodies and dual-arm AgileX `piper` bodies only.

CALVIN, LIBERO, LIBERO-Plus, LIBERO-PRO, ManiSkill2, ManiSkill3 and RoboTwin 2.0 serve 640x480 images by default; [`setup.md`](setup.md) lists the exceptions and the variable that restores the official size.

Success is the benchmark's own check after every step, written to `$STEWARD_EVAL_FD` (or `<out>/eval.json`), never to the robot port.

## Running

Direct port scripts and `planar_bridge.py` default to `STEWARD_BENCH_RENDERER=auto`. With one `NPU_DEVICE`, LIBERO (including Plus and PRO), RoboCasa, MetaWorld, ALOHA, VLABench and MolmoSpaces prefer T5. RoboTwin keeps T4. A handled rendering failure emits a warning and switches to CPU rendering. Other groups stay native in auto mode. Set `STEWARD_BENCH_RENDERER=t4` to request fused Ascend C PBR on RoboTwin, ManiSkill3 or a port using the MuJoCo factory. CALVIN, ManiSkill2 and SimplerEnv reject T4. The [benchmark and RSI launchers](../../npu/validation/T4-GL8.md), the three eight-card profiles and `launch_npu_8card.sh` share the default. Pin a version to disallow CPU recovery. On RoboTwin, `t3` selects the pre-#93 shader and `tex_lit` keeps legacy shader selection.

The benchmark, RSI and direct ports share the defaults in [render_policy.py](../../src/steward/render_policy.py). T4 and T5 use Ascend C, Gouraud, GL8, `STEWARD_T4_RGB_SSAA=1` and device status checks. Per-camera T5 sampling is independent of this scale. RoboTwin uses the default raster shader with both `RT_CPU_SHADOWS=0` and `SAPIEN3_NPU_SHADOWS=0`.

Use `--renderer t6` with benchmark or RSI, or set `STEWARD_BENCH_RENDERER=t6` for direct ports. T6 requires an assigned `NPU_DEVICE` and disables fallback. The eight MuJoCo benchmarks share the T5 camera policies below. RoboTwin and ManiSkill3 enable SAPIEN 3 materials and rasterization. ManiSkill3 batches sensor capture. Its minimal shader returns black and zero depth for misses and hits at or beyond each sensor’s far plane. RoboCasa reproduces float32 depth readback for sky pixels while preserving geometry hits. Other SAPIEN 3 cameras retain ambient background lighting. SimplerEnv uses fused RGB-D with photo compositing and ManiSkill2 uses separate shading. See the [NPU guide](../../npu/README.md) for operator selection.

`STEWARD_RENDER_PIPELINE=t6` records the selection. Workers still accept `t4` or `tex_lit` as transport modes. Keep the shared workers, camera policies and operators when retiring older CLI choices. The default `auto` selection is unchanged.

Use `STEWARD_BENCH_RENDERER=t5` for strict rendering. The selected pipeline is recorded in `STEWARD_RENDER_PIPELINE`. T5 is limited to the eight MuJoCo benchmarks and uses the T4 Ascend C transport. Use `t4` for the previous MuJoCo sampling policy.

LIBERO (including Plus and PRO) and RoboCasa reuse each T4 camera's RGB and depth at the same simulation step, time and resolution. RoboCasa counts idle simulation steps here. The ports rebuild sensor headers on every request and apply LIBERO-Plus noise to raw sensor rows before converting back to top-row-first RGB. In renderer diagnostics, `captures` counts renders and `cache_hits` counts reused frames.

For these ports, `STEWARD_T4_RGB_SSAA=2` adds a T4 render at twice the width and height on a cache miss. Each 2×2 block averages to one RGB pixel. The original resolution supplies depth, so object edges keep their center-ray distances. The default `1` uses one render per camera. Both modes return the requested dimensions.

For VLABench auto prefers the in-process model even if a LIBERO interpreter is configured. A newer sidecar may reject meshes accepted by the simulator. An explicit `STEWARD_RENDER_SIDECAR` takes precedence. ALOHA and VLABench recover through dm_control. MolmoSpaces recovers through its own camera registry. Check `renderer_runtime` for partial T5 runs.

MuJoCo T4 accepts external camera poses from ALOHA and MolmoSpaces both in process and through the sidecar. MolmoSpaces keeps the default free camera headlight when the port changes the view. T4Run can reuse one worker across sequential LIBERO, LIBERO-Plus, LIBERO-PRO, RoboCasa, MetaWorld, ALOHA, VLABench and MolmoSpaces episodes with matching worker settings. The RSI validation list remains limited to LIBERO, RoboCasa and RoboTwin.

For a single ManiSkill3 CPU simulation with explicit T4, set `MS3_NPU_SENSORS=1` to render all RGB-D sensors together and reuse each observation for port reads. Setup still uses native reset to validate the camera schema. Subsequent steps return CPU tensors with uint8 RGB and int16 depth in millimetres. Hidden markers stay hidden by default in this mode. Use `--robot panda_wristcam` for base and wrist views on compatible tasks. Create a new port after scene reconfiguration. Raw textures, extra channels and GPU simulation are unsupported.

For ManiSkill3 comparisons, pair `STEWARD_BENCH_RENDERER=tex_lit` with `STEWARD_NPU_PBR_BACKEND=torch` to keep the PyTorch reference separate from T4. T4 reads embedded glTF roughness from green and metallic from blue when both texture views contain the same image. Verify `renderer_runtime.ascendc_captures` after capturing frames. The environment still produces native RGB-D on each step, so time control and external camera reads separately.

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

The profiles in `steward/embodiments/generated/` are generated from each benchmark's own robot model files by `steward/tools/embodiment_from_model.py`; `generated.sources` records every file read and its sha256. The cameras are listed at the size their port serves by default (`tools/camera_size.py`). Two profiles are narrowed by measurement:

- `calvin-panda`: CALVIN's own IK holds a lower ceiling than the URDF allows (at reach 0.35 m it holds lift 0.70 m, not 0.85 m). `tools/calvin_reach_probe.py` commands tool-down cells through the CALVIN port and `tools/mask_envelope.py` drops the envelope cells above the highest held lift at each reach (`arms[0].envelope.measured`).
- `metaworld-sawyer`: MetaWorld moves the hand by translation only (mocap). `tools/metaworld_planar_profile.py` gives the planar arm a pivot at the centre of the hand's box, a reach out to the largest circle inside the box, the box's lifts, and wrist angles 0 only; the root body and the cameras on it move with the pivot (the root sits at `-pivot` in the pivot frame).

`MEASURED.md` lists what the smoke checks and episodes with Steward reported.

T5 selects in-process MolmoSpaces rendering with `MS_T4_RGB=adaptive`. Translucent coverage on center rays selects three or four samples. The three-sample path reuses center geometry. The four-sample path uses the `msaa4` foreground pattern. Both retain center depth and shade one opaque background sample behind glass. Sample counts can vary across frames as the scene changes. Update the client and worker together.

T5 Gouraud selects RGB sampling per camera and retains the original depth and geometry ID samples. LIBERO and LIBERO-Pro object suites use two samples for agentview. LIBERO-Plus retains its existing path. VLABench adjusts only forward. Painting uses three samples including the center, mahjong and flower insertion use four rotated samples, and chemistry tube and toy selection use a light four-neighbor filter at native resolution. RoboCasa msaa4 evaluates lighting and texture at pixel centers. Close views of overlapping translucent surfaces use separate back and front composites. Color remains approximate. Update the client and worker together.

MetaWorld and ALOHA limit T5 shadow maps to 2048 pixels per side. Other ports keep the 4096 limit. Cameras without shadow passes submit paired geometry for three or four RGB samples. RoboCasa reuses the first color sample for depth only when the offsets match and no visible surface disables depth writes. Update the client, worker and rasterizer together.

The RoboCasa and MolmoSpaces GL8 paths can reuse transformed vertices in a batch with matching poses and camera extrinsics. Each sample still runs projection and depth testing. MolmoSpaces uses separate shadow and color sample buffers. Deploy the worker and rasterizer together.

MolmoSpaces registry cameras request room shadows with T5 Gouraud. Deploy the port and worker together. Directional shadows start at the light and use both faces. The additive pass counts opaque triangles with matching ordered local vertices, material and current transform across meshes. Triangles without a material stay grouped by geom. Transparent shells approximate two blends per coincident draw and receive light once. Shadow sampling and bias approximate OpenGL. These color adjustments preserve depth and instance IDs.

MetaWorld T5 with GL8 exports a planar texture for wide mesh triangles spanning opposite cube faces when all six faces share an image. This approximates per-pixel cube projection at 1024². Use matching port, sidecar and worker versions. Other ports retain their existing projection.

VLABench first uses standard initialization. Only insert_flower with an isolated mjWARN_BADQACC during initialization retries both resets with RK4. The configured integrator resumes before control. Report these episodes separately using warmup_recovered=true and official_comparable=false, including native runs. Further failures propagate.

For VLABench, select `t5` and `STEWARD_RENDER_SIDECAR=0` to render the live model. With MuJoCo 3.2.2 the in-process T5 exporter keeps the previous opaque 2D binding for cube-textured meshes with explicit UVs. A missing or ambiguous binding leaves the material unchanged. Only the export copy is edited.
