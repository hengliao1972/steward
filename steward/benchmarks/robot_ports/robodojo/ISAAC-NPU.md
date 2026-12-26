# RoboDojo on Ascend

English | [中文](ISAAC-NPU.zh.md)

`--bench-set backend=isaac-npu` runs the dual X5 `stack_blocks` pilot on one Ascend device. The patched Isaac Sim 5.1 SimulationApp manages the OpenUSD stage. Steward supplies the AscendC solver and renderer. This path has no dependency on Kit, CUDA or RTX and produces development results only.

## Build and launch

Run from `steward/` on Linux with an activated Python 3.11 environment containing Steward, NumPy, SciPy, Pillow, OpenCV, `usd-core` 26.11, PyTorch 2.10 and a matching `torch-npu`. Install CANN with its compiler tools and Python build dependencies. Use the [RoboDojo assets](README.md) including the X5 USD, stand, block USDZ files, room, material textures and HDR background. Set `CARD` to a free physical device before importing PyTorch. T2 addresses it as logical `npu:0`.

```bash
port="$PWD/benchmarks/robot_ports/robodojo"
build=$(mktemp -d)
export ROBODOJO_ASSETS=/path/to/Assets
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?set CARD to a free physical NPU index}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
source /usr/local/Ascend/cann/set_env.sh
export STEWARD_ISAAC51_SOURCE="$build/isaac51"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v5.1.0 https://github.com/isaac-sim/IsaacSim.git "$STEWARD_ISAAC51_SOURCE"
git -C "$STEWARD_ISAAC51_SOURCE" apply "$port/isaac51_cpu.patch"
bash "$port/build_dynamics.sh" "$build"
export STEWARD_NPU_DYNAMICS="$build/dynamics.so"
```

Reuse a compatible [T2 vendor](../../../npu/ascendsim/common/npu_ascriptor_t2/README.md) by setting `STEWARD_NPU_TEX_VENDOR` to its absolute directory. To build one from source, use a Linux checkout that preserves executable bits and a fresh output directory.

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --output "$build/t2"
export STEWARD_NPU_TEX_VENDOR="$build/t2/custom_op/vendors/customize"
```

Keep the build and manifest together. The manifest stores absolute paths. Activate the CANN environment, vendor directory and device selection in each new shell.

```bash
test -f "$STEWARD_NPU_TEX_VENDOR/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$STEWARD_NPU_TEX_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
python "$port/install.py" --root "$build/manifest" --assets "$ROBODOJO_ASSETS" \
  --isaac-source "$STEWARD_ISAAC51_SOURCE" --npu-dynamics "$STEWARD_NPU_DYNAMICS"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke --bench-set backend=isaac-npu
```

The expected renderer is `ascend-t2-isaac-npu`. Use `--bench-mode serve` for an interactive port. If the operator library cannot load, check the CANN version, vendor directory and shared library paths. Missing NPU resources fail the run. There is no CPU rendering fallback.

## RGB-D

The host loads assets and prepares static triangles, UV coefficients, textures and the HDR dome. Each changed pose set triggers two T2 depth passes for contact occlusion and directional shadows. The three cameras share these maps. AscendC projects, clips and rasterizes triangles. PyTorch on Ascend evaluates materials, reflections and light visibility. The host reads back RGB bytes and unsigned 16-bit optical-axis depth in millimetres, with zero for a miss. These studio lighting approximations differ from RTX ray tracing.

Each view adds a reflected depth pass across the tabletop. The reflected path length controls the blur of the occlusion. Finger reflections approximate nearby blocks with their mean albedo. Arm housings use interpolated USD normals when available. For flat exports the shader interpolates angle-weighted normals across manifold edges below 25°. Finger pads and sharp edges retain their face normals.

The optional image regression requires the separate CPU reference extensions, CMake, a C++ compiler, Python headers, `pybind11` and `pytest`. Run it in a fresh process. It compares the three 640×480 views at seed 0, layout 0 and the head view after lifting a block 8 cm. It then raises the same block 1 mm per capture, warms up four times and times 20 sets of three synchronous readbacks. Rendering time excludes simulation, stage updates and HTTP.

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 python -m pytest -qs "$port/test_npu_view.py"
```

On an Ascend 910B3 with CANN 9.1.0, PyTorch 2.10.0 and `torch-npu` 2.10.0.post6, the regression read 76 images and ran 52 shadow passes and 76 reflection passes for 980,936 triangles. The median total for three views was 322.3 ms and the 95th percentile was 326.0 ms. The head camera runs first and includes both light passes. Before reflection passes and normal interpolation the median for the same test was 223.4 ms.

| Initial view | Median readback (ms) | RGB MAE vs CPU (0–255) | Mean absolute depth error vs CPU (mm) |
|---|---:|---:|---:|
| Head | 143.8 | 8.01 | 0.00011 |
| Left wrist | 87.3 | 3.99 | 0.00022 |
| Right wrist | 91.4 | 2.83 | 0.00858 |

The image comparison holds the CPU poses fixed. The Ascend shader applies the parquet normal, roughness and occlusion maps across the coplanar floor and underlay. It approximates the finite studio light, wall reflections and light bounced onto the X5 links. The lighting was adjusted using demonstration 0000000. Its replay measures agreement on that same recording.

## Rigid-body dynamics

The host decodes the USD joint frames, mass properties and collider dimensions, submits the 16 joint targets, and copies results back to the stage. The AscendC kernel advances ten 4 ms substeps per 25 Hz action. The first eight use fractions 1/9 through 8/9. Interpolation starts at the measured arm positions and previous commanded gripper opening, as in [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/eval_env.py#L579-L640). The kernel computes articulated mass matrices, implicit drives, contact manifolds, friction impulses and rigid transforms. A device counter must advance by ten before the port accepts a state.

The [RoboDojo controller](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/control_manager.py#L22-L48) limits both fingers to within 10.8 mm of the measured seventh joint at every tick. The next action starts from the last limited command. Each 4 ms tick uses eight 0.5 ms temporal iterations with coupled joint impulses, velocity-dependent inertial forces and patch friction. The [PhysX drive equations](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L74-L89) guide the implementation. The NPU holds the mass matrix and contact Jacobians fixed during a tick.

For table and block contacts the kernel uses oriented boxes, including the links and finger pads. For self and cross-arm collisions it selects 24 convex hull vertices and 44 faces per USD link, excluding direct parent-child pairs. The kernel tests both sets of face normals, local axes and their cross products, with a single contact per link pair. It omits some edge pairs and native convex decomposition. Rebuild `dynamics.so` for the changed model and state buffers. Loading the old library fails before simulation.

The wake timer can expire on a slowly moving block while a gripper keeps it active. The kernel updates the timer from translational and rotational energy and the number of contacts. When a block with an expired timer loses its last contact, it keeps the previous pose, clears velocities and resumes integration on the next tick. This approximates [PhysX sleep](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/src/DySleep.cpp#L168-L235) only for a newly isolated block.

Use `--match-x5` for the standalone CPU diagnostic. It aligns interpolation and finger limits, configures force limits, table friction and solver iterations, and leaves the normal CPU mode unchanged. Rebuild the CPU extension before running the diagnostic. The 434-action test uses known initial positions. Hardware tests include unconstrained finger motion, dropping a block, driving an open hand through the table, both elbow directions and commanding both wrists to the same pose.

Install `pytest` in both environments. Run the tests on Ascend, capture the reference in the CPU environment with both extensions, then replay it on Ascend.

```bash
STEWARD_TEST_ISAAC_NPU=1 python -m pytest -q "$port/test_isaac_npu.py"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_dynamics.py" capture --match-x5 --out "$build/cpu"
python "$port/check_dynamics.py" replay-npu --reference "$build/cpu/reference.npz" --out "$build/npu"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_contacts.py" --out "$build/cpu-contacts"
python "$port/check_contacts.py" --reference "$build/cpu-contacts" --out "$build/npu-contacts"
```

## Validation

On Ascend 910B3 the official demonstration replay reached the development stop condition after 261 of 266 available actions. It recorded 2,610 physics substeps and 786 RGB-D images across 262 states including reset. The final centres were 782.50, 817.50 and 852.50 mm high. The last five actions were excluded. The arm tracking RMS was 0.00439 rad and the flange RMS was 1.74 mm and 0.293°. The maximum flange position error was 5.67 mm. This is one scripted replay, with no policy success rate.

| Matched RGB | Frames | MAE (0–255) | PSNR (dB) |
|---|---:|---:|---:|
| Head | 262 | 12.88 | 22.38 |
| Left wrist | 262 | 13.86 | 22.74 |
| Right wrist | 262 | 12.71 | 23.82 |
| All | 786 | 13.15 | 22.94 |

[Per-frame results](isaac-npu-rgb.csv) include frames used to adjust the lighting. The previous lighting pass on this replay gave MAE 15.54 and PSNR 21.16 dB. Differences remain in reflections, contact shadows, highlights and small texture details.

For the earlier [matched views](isaac-matched.csv) with the single-step drive solver, both renderers used the exact same NPU scene transforms and camera calibration at ten checkpoints. Across 30 pairs the RGB MAE between renderers was 4.37. Depth differed by more than 1 mm at 0.00104% of pixels. Against the demonstration at those checkpoints RGB MAE was 15.39 for CPU and 13.54 for NPU.

| View | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| Head, 145 | ![CPU placement](examples/isaac-cpu-head.png) | ![NPU placement](examples/isaac-npu-head.png) |
| Right wrist, 35 | ![CPU grasp](examples/isaac-cpu-wrist.png) | ![NPU grasp](examples/isaac-npu-wrist.png) |
| Head, 261 | ![CPU stack](examples/isaac-cpu-stack.png) | ![NPU stack](examples/isaac-npu-stack.png) |

On the independent 434-action sequence at seed 0, layout 0, both the standalone CPU SDK with `--match-x5` and Ascend reached a three-block stack. Across 435 states the RMS errors were 0.0000103 rad for arm joints, 0.052 mm for fingers, 0.0041 mm for flanges and 0.134 mm for block centres. Maximum block centre error was 0.313 mm. Against the same reference, the single-step drive solver had flange and block centre RMS errors of 0.209 and 0.237 mm. The NPU replay took 3.10 seconds including stage synchronization and state recording, excluding initialization and rendering.

[Six open-loop probes](isaac-contacts.csv) use seed 0 and 607 actions in total. Standalone PhysX with matched parameters records the 16 drive targets. Both Ascend versions replay the same arrays. Distances are Euclidean errors against CPU, including reset. The previous version used the spheres in PR #109. Negative elbow flexion reduced RMS error but increased the peak error at step 2.

| Probe and position (mm) | Previous RMS | Current RMS | Previous max | Current max |
|---|---:|---:|---:|---:|
| Wrist collision, flanges | 14.610 | 0.700 | 28.714 | 1.866 |
| Negative flexion, flanges | 2.244 | 1.164 | 9.333 | 11.505 |
| Positive flexion, flanges | 0.00091 | 0.00091 | 0.00428 | 0.00428 |
| Table contact, flanges | 0.067 | 0.067 | 0.672 | 0.672 |
| 30 mm block trial, centres | 1.302 | 0.070 | 17.860 | 0.240 |
| 40 mm block trial, centres | 1.155 | 0.057 | 18.537 | 0.207 |

Use `h5py` and the [official X5 demonstration](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5) for the RGB and state checks. Only the exact HDF5 revision below is accepted. Omit `--all-frames` for ten checkpoints. Each output directory must be new.

```bash
demo=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
python "$port/replay_demo.py" --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --demo "$build/data/$demo" --out "$build/replay" --all-frames
```

The recording stores measured states as subsequent action targets, three JPEG streams, camera calibration and flange poses. It has no original evaluation layout, drive substeps, independent finger encoders, object poses, depth or device telemetry. The replay estimates block positions by projecting three annotated top-face centres onto the plane 35 mm above the table. The recorded wrist views at steps 35, 120 and 197 match the projected 35 mm silhouettes. Full-frame RGB metrics compare equal frame indices including camera tracking and layout errors. Replaying measured targets measures tracking error.

## Independent lighting check

[Episode 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5) did not inform lighting changes. Both renderers used the recording's camera matrices and the same [frozen transforms](examples/episode_0000001-poses.npz). The arm transforms come from recorded joints. Block transforms use a replay with the single-step drive solver. We estimated the 35 mm blocks from the head view at reset and the silhouettes in wrist frames 35, 118 and 197. The recording lacks block poses and depth. Excluding those four timestamps leaves 792 views with RGB MAE of 15.92 for CPU and 13.71 for NPU.

| View | CPU MAE | NPU MAE | CPU PSNR (dB) | NPU PSNR (dB) |
|---|---:|---:|---:|---:|
| Head | 18.09 | 12.93 | 19.08 | 22.44 |
| Left wrist | 12.31 | 11.68 | 23.37 | 23.55 |
| Right wrist | 17.34 | 16.49 | 19.98 | 20.05 |
| All | 15.92 | 13.70 | 20.46 | 21.76 |

NPU had lower RGB MAE against the official JPEGs in 785 of [804 views](isaac-views-0000001.csv). CPU and NPU differed by 5.03 RGB levels and 0.00106 mm of depth on average. Use the NPU environment with the CPU raster extension and `h5py`. Add `--frames 0 35 145 267` for a short run. Neither solver runs during the comparison. Compared with PR #109 the NPU MAE fell from 13.97 to 13.70. Both wrist views improved by about 0.40. Head MAE was unchanged to two decimal places and PSNR fell from 22.48 to 22.44 dB.

| Camera and frame | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| Head, 145 | ![CPU](examples/episode1-cpu-head.png) | ![NPU](examples/episode1-npu-head.png) |
| Right wrist, 35 | ![CPU](examples/episode1-cpu-wrist.png) | ![NPU](examples/episode1-npu-wrist.png) |

```bash
demo1=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo1" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/compare_demo_views.py" \
  --assets "$ROBODOJO_ASSETS" --demo "$build/data/$demo1" \
  --poses "$port/examples/episode_0000001-poses.npz" --out "$build/views"
```

## Native comparison

For an exact comparison, capture the same layout and action file separately on Ascend and on a native RTX installation with the [official simulator](README.md). Copy both capture directories to one machine for the final command. The native probe requires GPU physics, three synchronized CUDA render products and a 4 ms timestep. Use the same `--every N` on both capture commands to sample images. All physics states are retained. With Fabric enabled, the probe reads world transforms from the rendered camera in Fabric to avoid stale USD wrist poses. Only a simulated interface test covers this path.

```bash
python "$port/compare_isaac.py" capture --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --actions "$build/cpu/reference.npz" --out "$build/ascend"
python "$port/compare_isaac.py" capture --backend isaac --assets "$ROBODOJO_ASSETS" \
  --source "$ROBODOJO_SOURCE" --actions "$build/cpu/reference.npz" --out "$build/rtx"
python "$port/compare_isaac.py" compare --gpu "$build/rtx" --npu "$build/ascend" --out "$build/comparison.json"
```

The comparator checks RGB, metric depth, camera calibration, joints, block poses and 18 block contact pairs at the last substep. Exit status 0 means exact equality on the samples, 1 indicates differences and 2 indicates an invalid comparison. No paired native RTX capture is available.
