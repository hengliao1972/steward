# Optional Ascend NPU backends

English | [中文](README.zh.md)

This package provides optional Ascend rendering and perception backends. Benchmark launchers select T4 on supported ports with an assigned NPU. Importing `steward_npu` alone does not enable rendering. See the validation directory for the earlier toy assembly measurements. Model weights are distributed separately.

## Components

- `renderer/kernels.py`: analytic box/cylinder intersections, tiled candidate culling,
  RGB shading, depth, object IDs and cubemap sampling.
- `renderer/dynamic_renderer.py`: opt-in MuJoCo adapter and private worker lifecycle.
- `renderer/render_worker.py`: NPU tensor execution in a separate Python process.
- `perception/sam3_api_srv.py`: configurable SAM 3 text-prompt image API, CUDA or NPU.
- `perception/graph_accel.py` and `decoder_meta.py`: optional NPU graph replay and
  host metadata caching. Optimizations are explicitly enabled with flags.

Physics and scene metadata remain on CPU. Pixel intersections, shadows, lighting
and texture sampling run on NPU; CPU OpenGL images are not inputs to that rendering.
SAM inference runs on the selected accelerator.

## Dependencies and installation

The tested accelerator environment is Ascend 910B3 (64 GiB), CANN 8.5.2,
Python 3.11, PyTorch 2.10.0, torch_npu 2.10.0 and MuJoCo 3.17.0. Use a matching CANN/driver/PyTorch/
torch_npu installation supplied for your machine; this package does not install or
upgrade those system components. SAM 3 and a locally provisioned `sam3.pt` checkpoint
are additional requirements for the perception service. No checkpoint is bundled.
Use the pinned official SAM commit and four-file compatibility patch described in
`dependencies/README.md`; an arbitrary unmodified SAM
installation is not equivalent to the tested environment.
The measured SAM installation identifies itself as version 0.1.0; see validation
notes for the exact scope of this environment-based test.

In each Python environment that will import this extension:

```sh
python -m pip install --no-deps -e /path/to/this/directory
```

Use `--no-deps` only after provisioning the dependencies from `pyproject.toml`.
Steward itself must also be installed in the simulation Python environment.
The worker environment needs NumPy, PyTorch and torch_npu; the simulation environment
needs MuJoCo and the original Steward dependencies. The two may be separate.
Load your CANN environment and required shared-library paths in your shell before
starting. No server address, username, checkpoint directory or conda path is embedded
in the Python implementation.

## Enable rendering

```sh
export STEWARD_ASSEMBLY_PROFILE=toy
export NPU_DEVICE=0
# Optional when the simulation and NPU environments are different:
export STEWARD_NPU_PYTHON=/path/to/npu/environment/bin/python
python -m steward_npu --help
# Replace --help with the same arguments used with python -m steward.cli.
```

This wrapper selects `STEWARD_RENDER_BACKEND=npu_dynamic` and defaults
`STEWARD_NPU_MATCH_A800_DEPTH=1`. Ordinary `python -m steward.cli` retains the original
backend. `NPU_DEVICE` selects one physical card before the child imports torch_npu;
the child uses logical device 0. Each simulation process owns one worker, shared by
its camera instances. Calls within a process are serialized; episode concurrency
uses separate processes. Do not share an adapter across a process fork.

Optional worker settings: `STEWARD_NPU_RENDER_TILE=512`,
`STEWARD_NPU_RENDER_THREADS=4`, `STEWARD_NPU_RENDER_MEMORY_FRACTION=0.25`.
The memory fraction is an allocator cap, not measured total device use or a scheduler
reservation. The optional `STEWARD_OPERATOR_RECORD_DIR` retains the existing timing
log convention (a JSONL file in its parent directory).

## Start perception

```sh
export ASCEND_RT_VISIBLE_DEVICES=0
python -m steward_npu.perception.sam3_api_srv \
  --device-type npu --devices 0 --ckpt /path/to/sam3.pt \
  --host 127.0.0.1 --port 18230 --memory-fraction 0.45 \
  --npu-text-cache 16 --npu-empty-box-fastpath --npu-empty-geometry \
  --npu-shared-geometry --npu-batched-postprocess --npu-graphs
```

`--devices` contains logical indices after visibility filtering (`--gpus` remains
an alias). One model replica is created per index. Text cache capacity is 0–32 and
graph capacity is 1–4 (`--npu-graph-cache`); unsupported graph shapes use eager NPU
inference. The current graph path covers 10, 11, 15 and 21 prompts. Without the
optimization flags the service uses its ordinary eager path. CUDA mode accepts
`--device-type cuda` with no NPU flags.

The API provides `GET /api/health` and `POST /api/segment`. POST is multipart with
`file` containing an image and `options` containing JSON, for example:
`{"prompts":[{"text":"screw"}],"threshold":0.4,"overlay":false}`.
Results contain scores, pixel XYXY boxes, normalized XYWH boxes and base64 PNG masks.
Point/box prompts and video sessions are unsupported. Bind to a trusted interface;
this development service has no authentication. `--log` writes optional request
metrics. `--profile-stages` synchronizes stages and changes measured latency.
`--save-dir`/`--save-n` optionally retain a bounded number of diagnostic requests.

## Measured scope and limitations

The renderer supports perspective cameras, opaque boxes/circular cylinders,
directional lights and RGB cubemap textures. Meshes, transparency, general OpenGL
materials, mipmaps and exact multisample RGB are not implemented. Unsupported
geometry fails rather than silently switching to CPU rendering. The A800 depth
sample mode was measured for 0/4 samples, not arbitrary GPU hardware. Supported
scenes are still approximate: edge depth errors can exceed one metre, despite high
object-ID agreement. Do not describe NPU images as pixel-identical to GPU/CPU images.

Earlier matched single-stream measurements (seconds per frame, scene update plus
RGB/depth/ID output copied to host, after warm-up):

| Camera | A800 SXM4 80GB | Kunpeng 920 CPU | Ascend 910B3 |
| --- | ---: | ---: | ---: |
| Head 2560×1920 | 0.2561 | 1.3095 | 0.6702 |
| Wide 480×360 | 0.00535 | 0.1410 | 0.1859 |
| Hand 848×480 | 0.01158 | 0.1600 | 0.2122 |

CPU rendering used OSMesa/llvmpipe with 8 threads on a four-socket Kunpeng 920
(192 cores); the A800 host used two Xeon Platinum 8358P CPUs (64 cores total).
NPU accelerated the large head image versus CPU,
but was slower for small images and slower than A800 in all three cases.

A separate one/two-stream NPU test measured per-client latency of 0.723/0.949 s
(head), 0.198/0.239 s (wide) and 0.237/0.265 s (hand). Aggregate throughput scaled
1.52×/1.58×/1.75×. Corresponding CPU latencies were 1.328/1.301, 0.171/0.155 and
0.191/0.168 s. No matched two-stream GPU result is available. Full CSVs are in
`validation/`; these pure-render tests do not predict end-to-end episode duration.

First batch with the unchanged assembly policy: 8 episodes, four cards, two episodes per card, up to
180 minutes per episode: **1 success under the 20 mm criterion; 0 under 6 mm**.
The successful episode first reached four screws after about 81.7 minutes and ended
after 131.1 minutes; maximum lateral error was 16.55 mm. A 32-episode study is in
progress.

## T4 selection and evaluation

Supported benchmark and RSI launchers prefer T4 with an assigned Ascend card. MuJoCo uses Gouraud shading and GL8 coverage by default. When viewport rounding brings a pixel into a triangle, Gouraud shading normalizes the interpolation weights to keep texture samples on the edge. Rebuild the operators, including `SapienBatchPbrShade`, before use. Set `STEWARD_MUJOCO_COVERAGE=legacy` for the previous projection. See [version history, recovery and measurements](validation/T4-GL8.md).

## T2 texture renderer (`npu_tex`)

`renderer_tex/` is a second, independent rendering backend. It draws live MuJoCo scenes with the AscendSim Ascriptor T2 renderer (Ascend C operators): unlit textured clay, i.e. the material colour or texture texel multiplied by a fixed directional clay factor, with no lights, shadows or specular. Depth (metres, MuJoCo convention) and segmentation (`objid`, `objtype` per pixel) follow `mujoco.Renderer`. It is not limited to the toy profile and draws boxes, cylinders, spheres, capsules, planes and meshes, including mesh UV textures and cube textures (2D texgen textures are exported but have not been compared with native images yet). Back faces are culled as in MuJoCo; `STEWARD_NPU_TEX_CULL=0` draws both sides. `mjGEOM_SDF` geoms, height fields, skyboxes and site textures are not drawn.

`steward/npu/ascendsim/` contains the T2 renderer and scene-export code that `npu_tex` uses, originally from AscendSim (Apache-2.0, see `ascendsim/LICENSE`): `common/npu_ascriptor_t2/` (Python package `proxy2real_render` under `src_tree/src`, the Ascend C operator project and `compile.sh`) for the NPU worker, and `libero/torch_gpu/fast_tex/{mj_dump,mjx_dump,mujoco_export}.py` for the scene export in the simulation process. `STEWARD_ASCENDSIM_DIR` points the backend at another copy.

Build the Ascend C operators once:

```sh
cd steward/npu/ascendsim/common/npu_ascriptor_t2
ASCEND_TOOLKIT_HOME=/path/to/cann ASCENDSIM_NPU_PYTHON=/path/to/python ./compile.sh
```

The default build targets 910B. For A3, set `ASCENDSIM_COMPUTE_UNIT=ascend910_93` and `ASCENDSIM_BUILD_DIR="$PWD/build-a3"` when running `./compile.sh`. Use a fresh output directory and set `STEWARD_NPU_TEX_VENDOR` to `$PWD/build-a3/custom_op/vendors/customize` before starting the worker.

`ASCEND_TOOLKIT_HOME` defaults to `/usr/local/Ascend/cann-8.5.2`. `ASCENDSIM_NPU_PYTHON` is the interpreter with torch_npu; instead of it, `ASCENDSIM_CONDA` can name a conda root whose `ta_sam3` environment is used. The package is written to `common/npu_ascriptor_t2/build/custom_op/vendors/customize`, which is the default of `STEWARD_NPU_TEX_VENDOR`; set that variable only for a package built elsewhere.

```sh
source /path/to/cann/set_env.sh
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
export NPU_DEVICE=0 STEWARD_RENDER_BACKEND=npu_tex
python -m steward_npu.renderer_tex <steward.cli arguments>
```

On the first frame of a model the simulation process exports the compiled `MjModel` (geometry, per-triangle materials, textures) into `STEWARD_NPU_TEX_CACHE` (default: a per-user directory under the system temporary directory), keyed by a hash of the model arrays, the visible geom/site groups, the MuJoCo version and the exporter source. Edits to per-geom colour, group, size or placement trigger a new export. Each frame sends only the world poses of the exported bodies and the camera (taken from the `mjv_updateScene` frustum, so free cameras and per-sensor near planes work). One resident worker process per simulation process owns the card and keeps every uploaded scene; RGB, depth and segmentation of a frame are computed in one pass and returned through shared memory. `STEWARD_NPU_TEX_PYTHON` (or `STEWARD_NPU_PYTHON`) selects the worker interpreter, which needs NumPy, PyTorch, torch_npu and this package. Tests: `tests/test_renderer_tex.py` (CPU only); hardware comparison: `tests/compare_renderer_tex.py`.

MuJoCo T4 uses Gouraud shading by default. It resolves 2D textures and cube faces through the exported image table and selects one cube face per triangle at its centroid. It supports uniform and textured skyboxes and fixed lights on bodies welded to the world. The worker samples nonuniform skyboxes on the host for uncovered pixels only. Bilinear filtering clamps to each cube face, so seams and antialiasing can differ from OpenGL. T4 reconstructs the background depth with the MuJoCo 3.3 perspective projection coefficients. Use the segmentation type of -1 to identify a miss. The returned value can differ from the nominal far plane. Each shadow-casting lamp uses a depth map of at most 4096 × 4096 pixels and an extra lighting pass per color layer. Views with identical body poses reuse the maps. Motion invalidates them. The hard depth test and additive 8-bit passes can differ from native shadow edges and highlights. Opaque mesh depth ties favor later geometry.

T4 Gouraud uses the model's `vis.quality.numslices` for visible cylinder geometry and matching material triangles. For active site groups, T4 Gouraud rasterizes sites with negative alpha in a separate geometry-only Ascend batch. These sites can win the depth and segmentation tests even though they contribute no RGB in MuJoCo 3.3.1. The main pass still determines sky, shadow and reflection visibility. Zero-alpha sites stay hidden. The worker reports `depth_site_pass` in `last_timing["worker"]`. Match the simulation and worker versions when reusing a resident process.

The deferred PBR shader allocates one aligned four-channel texture atlas and writes each mip level directly into it. Texture conversion still needs temporary storage for the current image. Both the process memory limit and the HBM budget apply.

The offline project check (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/ascrip_kernels/README.md`) regenerates the GL8 projection from the pinned Ascriptor header. The CANN build (`ascendsim/common/npu_ascriptor_t2/src_tree/src/proxy2real_render/custom_op/README.md`) verifies all 22 operators including the native PBR shader and records the device object hashes in `build_record.json`.

T4 Gouraud defaults to `STEWARD_MUJOCO_COVERAGE=gl8` with viewport clipping and 1/256-pixel vertex rounding. Rebuild the Ascend C vendor before use. Set `STEWARD_MUJOCO_COVERAGE=legacy` for the old projection. See [renderer selection and paired results](validation/T4-GL8.md). GL8 also uses the model's axial cylinder subdivisions for negative-alpha sites. It has a separate scene cache key. Both main and site passes require a device acknowledgement. An older worker or vendor fails the request. The worker reports `coverage` and a cumulative `projection_retries` count for the resident scene. GL8 limits viewport sides to 16384. Exact pixel-center ties can still differ from OpenGL because the shared triangle coverage test includes both sides of a shared edge.

For MuJoCo T4, standalone worker startup overlaps CPU export. The [RSI comparison](../rsi/README.md) also reuses the worker across sequential tasks. T4 keeps one device scene, releases it before loading a different export and uses `STEWARD_NPU_TEX_CACHE` for disk reuse. It skips offline preview colors, texture statistics and the redundant T2 color atlas. In `TexNpuRenderer.last_timing`, `load_wait_s` measures the wait after export. On scene loads, `worker_load` reports `worker_pid`, `resident_hit` and the original `worker_import_s`. Import time can overlap export or an earlier episode.

The worker limits its card memory to `STEWARD_NPU_TEX_MEMORY_FRACTION` of the card (default 0.4). The batch allocation check uses that quota for MuJoCo scenes, including large RoboCasa kitchens. Other T2 callers default to 7680 MiB. A positive integer `STEWARD_NPU_HBM_BUDGET_MB` sets the budget in MiB, capped by the worker quota for MuJoCo. The renderer reuses buffers for compatible camera batches on its creating NPU stream. Call `close()` to release them when disposing of a renderer. Geoms are drawn by the caller's `MjvOption.geomgroup`, as in `mujoco.Renderer`: collision geoms in group 0 are drawn unless the caller hides that group, as robosuite does. Worker messages carry only plain Python values (pixels go through shared memory), so the simulation and worker interpreters may use different NumPy versions, e.g. NumPy 2 for RoboCasa and NumPy 1.26 for the worker. `install()` (used by `python -m steward_npu.renderer_tex`) starts the worker when `NPU_DEVICE` is set and waits until its torch_npu/CANN import is done, so the import does not delay the first frame (a mission thread waits at most 10 s for a frame); `STEWARD_NPU_TEX_EAGER=0` defers the start to the first render. A forked child process starts its own worker.

## RoboTwin rendering on Ascend

Run the benchmark from `steward/npu` in the Linux SAPIEN 3 environment with RoboTwin 2.0 and its assets. Build the T2 package above with the PBR operator. Set `ASCEND_TOOLKIT_HOME` to the matching CANN installation and `RT_ROBOTWIN_ROOT` to the RoboTwin checkout. The worker requires a Python environment with torch_npu.

```sh
export STEWARD_NPU_PYTHON=/path/to/npu/python
export STEWARD_NPU_TEX_VENDOR="$PWD/ascendsim/common/npu_ascriptor_t2/build/custom_op/vendors/customize"
export NPU_DEVICE=0
export STEWARD_NPU_PBR_BACKEND=ascendc
python benchmarks/robotwin_bench.py --robotwin-root "$RT_ROBOTWIN_ROOT" --renderer tex_lit --tasks place_empty_cup --seed 100000 --camera-type D435 --no-shadows --warmup 5 --steps 30 --physics-steps 50 --action-steps 0 --save-snapshot run/frames --out run/result.json
```

`tex_lit` batches the camera geometry pass and applies deferred PBR shading. Set `STEWARD_NPU_PBR_BACKEND=torch` for the PyTorch reference path. With the variable unset the shader can fall back to PyTorch. For operator benchmarks use `ascendc` to fail if the operator is unavailable. Check the capture counts in `runtime` and the reported `shadows_active` value. The benchmark enables shadows for `tex_lit` unless given `--no-shadows`. Outside the benchmark the renderer defaults to shadows off and accepts `SAPIEN3_NPU_SHADOWS=1`.

The renderer uses shared memory, caches scene exports under `SAPIEN3_NPU_CACHE_DIR` or the render work directory and reuses a worker within the host process. Set `SAPIEN3_NPU_RESIDENT_WORKER=0` to stop the worker on close. `SAPIEN3_NPU_REQUEST_TIMEOUT_S` defaults to 180 seconds.

`total_obs` times the render update and RGB-D capture after each physics step. It excludes scene setup, warmup, physics and actions. For parallel workers use `--concurrency 4 --cards 0,1,2,3`. Wall throughput covers the observation loop including physics. The lockstep estimate uses per-index maxima without a barrier on each frame. Use `benchmarks/compare_reports.py` with `--reports`, `--ref-snapshot` and `--test-snapshots` to compare matching task and seed directories such as `run/frames/place_empty_cup/tex_lit`. The separate `benchmarks/kunpeng_phys_bench.py --urdf /path/to/X5A.urdf` measures a synthetic dual-arm workload.

## Offline rendering of OpenUSD scenes

From `steward/npu`, use a Python environment with NumPy, Pillow and OpenUSD (`usd-core`) for export. The example uses the bundled AgileX robot in metres, adds one distant light and derives three 320×240 pinhole views from the mounted cameras. Use the T2 vendor directory and NPU interpreter configured above for rendering. Only the exported pack needs to move between machines.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python benchmarks/agilex_usd_fixture.py --out-dir run/usd
python -m steward_npu.sim_bridge.usd_export --usd run/usd/agilex.usda --cameras-json run/usd/cameras.json --camera-name head --task agilex --episode pose0 --out-pack-dir run/pack
STEWARD_NPU_PBR_BACKEND=ascendc "$STEWARD_NPU_PYTHON" benchmarks/isaac_npu_eval.py --pack-dir run/pack --npu-device 0 --warmup 5 --steps 30 --out-dir run/npu
python benchmarks/compare_reports.py --reports run/npu/isaac_npu_eval.json
```

For an RTX reference, run `python benchmarks/isaac_bench.py --robodojo-root /path/to/RoboDojo --task-name stack_bowls --resolution 320x240 --save-snapshot run/rtx --out run/rtx.json` in an Isaac Sim 5.1 and Isaac Lab environment with RoboDojo assets. Use a fresh snapshot directory. Export `run/rtx/scene_flat.usdc` with its own `run/rtx/cameras.json` and task name into a separate pack while the referenced assets are accessible. Supply that pack and `--gt-dir run/rtx` to the NPU evaluator. Camera translations and depth use metres.

Each timed sample covers all cameras at one fixed pose, including device synchronization and RGB-D readback. Scene setup, physics and policy inference are excluded. Without reference frames the report contains timings only. With a reference, check `parity_valid` before using RGB PSNR, depth error or silhouette IoU. Missing views, missing channels or no common depth hits invalidate the comparison. Material and lighting conversion approximates RTX shading.

## Validation

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

`tests/compare_renderer.py` accepts an external original adapter directory and scene
snapshot directory, and checks RGB/depth/IDs plus the measured resolved-depth pass.
Hardware validation results and their scope are recorded in `validation/README.md`.
